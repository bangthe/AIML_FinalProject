"""
u2_create_dataset.py  -  키포인트 -> 학습용 데이터셋 (p2의 업그레이드 버전)

입력 : data/hri30_manifest.csv + u1이 만든 npz
출력 : data/dataset_hri30/<tag>.npz          X_train, y_train, clip_train, (val, test 도 같은 이름)
       data/dataset_hri30/<tag>_config.json  만들 때 쓴 옵션
       data/dataset_hri30/labels.json

모든 데이터셋은 manifest 의 split 열(그룹 단위 분할)을 그대로 따른다 -> 실험끼리 공정하게 비교.

--sampling 으로 "모델에 넣는 단위"를 고른다
  window   : 30프레임(1초) 윈도우를 여러 개 자른다 (제공 코드 방식). 영상 예측 = 윈도우 확률 평균
  resample : 영상 전체를 같은 간격으로 30프레임만 뽑는다 -> 영상 하나가 샘플 하나
             (--jitter N : 학습 영상마다 뽑는 위치를 조금씩 바꾼 샘플 N개를 더 만든다 = 증강)

--features 로 입력을 한 단계씩 바꿔 가며 실험한다
  given : 제공된 p2 방식 그대로 (빠진 프레임은 건너뜀, 30프레임/간격 15, 30프레임보다 짧으면 버림)
  raw   : 원본 좌표 99차원은 그대로 두고 "시간 처리"만 고침
          (빠진 프레임 보간, 짧은 영상은 마지막 프레임 반복, 윈도우 간격 조절)
  norm  : raw + 골반 중심·몸통 길이·몸 방향 정규화, 몸 관절 17개만 (51차원)
  full  : norm + 속도·각도·거리·화면상 이동 (117차원)
  compact : 좌표 없이 각도·거리·손목 높이·발 간격·몸통 기울기·화면상 이동만 (20차원)
"""
import argparse
import json
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from u_common import (load_clip, smooth, make_features, mirror_clip,  # noqa: E402
                      L_SHO, R_SHO, L_WRI, R_WRI, L_HIP, R_HIP)
from u0_prepare_hri30 import MAIN_CLASSES                           # noqa: E402

MANIFEST = ROOT / "data" / "hri30_manifest.csv"
HAND_DIR = ROOT / "data" / "hand_prob"          # 손 조각 CNN(u11)이 낸 값
OUT_DIR = ROOT / "data" / "dataset_hri30"


def keypoint_path(row):
    folder = "test_keypoints" if row["split"] == "test" else "raw_keypoints"
    return ROOT / "data" / folder / row["class"] / f"{row['clip']}.npz"


def pad_to(seq, length):
    """윈도우보다 짧은 클립은 마지막 프레임을 반복해서 길이를 맞춘다."""
    if len(seq) >= length:
        return seq
    return np.concatenate([seq, seq[-1:].repeat(length - len(seq), 0)], 0)


def window_starts(n, length, stride):
    """윈도우 시작 위치. 끝부분이 잘려 나가지 않도록 마지막 윈도우는 끝에 맞춘다."""
    starts = list(range(0, n - length + 1, stride))
    if starts[-1] != n - length:
        starts.append(n - length)
    return starts


def resample_index(n, length, rng=None):
    """
    길이 n 인 영상에서 length 개의 프레임 번호를 고른다.
    영상을 length 개의 구간으로 똑같이 나누고 구간마다 한 프레임씩 뽑는다.
      rng 없음 : 구간의 가운데 프레임 (항상 같은 결과 -> val/test 용)
      rng 있음 : 구간 안에서 무작위 (뽑을 때마다 조금씩 다른 샘플 -> 학습 증강용)
    """
    edges = np.linspace(0, n, length + 1)
    if rng is None:
        idx = (edges[:-1] + edges[1:]) / 2
    else:
        idx = rng.uniform(edges[:-1], edges[1:])
    return np.clip(idx.astype(int), 0, n - 1)


def make_samples(world, image, opt, train=False, rng=None, hand=None):
    """
    영상 하나 (T,33,3) -> 모델에 넣을 샘플들 [(L,F), ...]

    학습 데이터를 만들 때(u2)와 새 영상을 예측할 때(u6)가 이 함수를 같이 쓴다.
    두 곳에서 입력을 따로 만들면 조금만 달라져도 예측이 틀어지기 때문이다.

      opt   : 데이터셋을 만들 때 쓴 옵션 (dict). <tag>_config.json 에 저장된 것과 같다
      train : True 면 무작위 위치 샘플(--jitter)도 만든다. 예측할 때는 항상 False
      hand  : extra 에 hand 가 있을 때. 손 조각 CNN(u11)이 낸 '들고 있을 확률' (30, 2) [프레임, 손]
    """
    seq_len = opt["seq"]
    world, image = smooth(world, opt["smooth"]), smooth(image, opt["smooth"])
    world, image = pad_to(world, seq_len), pad_to(image, seq_len)
    if opt.get("sampling", "window") == "window":
        picks = [np.arange(st, st + seq_len)
                 for st in window_starts(len(world), seq_len, opt["stride"])]
    else:
        picks = [resample_index(len(world), seq_len)]
        if train:
            picks += [resample_index(len(world), seq_len, rng) for _ in range(opt.get("jitter", 0))]

    extra = [e for e in opt.get("extra", "").split(",") if e]
    joints = opt.get("joints") or ("all" if opt["features"] == "raw" else "body")
    feats = [make_features(
        world[idx], image[idx], mode=opt["features"],
        use_velocity=not opt.get("no_velocity", False), use_angles=not opt.get("no_angles", False),
        use_root=not opt.get("no_root", False), align_rotation=not opt.get("no_rotation", False),
        scale=not opt.get("no_scale", False), joints=joints, extra=extra) for idx in picks]
    if "handmean" in extra:
        # 위와 같은 값을 영상 전체에서 평균 내어 모든 프레임에 똑같이 붙인다 (프레임마다 흔들리는 값 대신 영상 요약 1개)
        assert hand is not None and len(feats) == 1, "handmean 특징은 --sampling resample (jitter 없음)에서만 쓴다"
        mean = np.full((len(feats[0]), 1), hand.max(axis=1).mean(), dtype=np.float32)
        feats = [np.concatenate([feats[0], mean], axis=1).astype(np.float32)]
    if "hand" in extra:
        # 손에 물체를 들고 있을 확률 1개를 프레임마다 덧붙인다 (두 손 중 큰 쪽. UPGRADE_LOG 파트 11)
        # u10 이 같은 30개 프레임(resample_index)에서 조각을 잘랐으므로 프레임이 그대로 대응된다
        assert hand is not None and len(feats) == 1, "hand 특징은 --sampling resample (jitter 없음)에서만 쓴다"
        feats = [np.concatenate([feats[0], hand.max(axis=1, keepdims=True)], axis=1).astype(np.float32)]
    return feats


def wrist_height(world):
    """클립 전체에서 더 높이 든 쪽 손목이 골반보다 평균 얼마나 높은가 (몸통 길이 단위)."""
    hip = (world[:, L_HIP] + world[:, R_HIP]) / 2
    sho = (world[:, L_SHO] + world[:, R_SHO]) / 2
    torso = np.linalg.norm(sho - hip, axis=1).mean()
    left = ((world[:, L_WRI, 1] - hip[:, 1]) / torso).mean()
    right = ((world[:, R_WRI, 1] - hip[:, 1]) / torso).mean()
    return max(left, right)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="저장 이름")
    ap.add_argument("--features", default="full", choices=["given", "raw", "norm", "full", "compact"])
    ap.add_argument("--classes", default="main", help="main(5개) / all(8개) / 쉼표로 직접 나열")
    ap.add_argument("--seq", type=int, default=30, help="윈도우 길이(프레임 수). 30프레임 = 1초")
    ap.add_argument("--stride", type=int, default=5, help="윈도우를 옮기는 간격")
    ap.add_argument("--smooth", type=int, default=1, help="이동평균 창 크기 (1이면 끔)")
    ap.add_argument("--sampling", default="window", choices=["window", "resample"])
    ap.add_argument("--jitter", type=int, default=0, help="resample 방식: 학습 영상마다 추가할 무작위 샘플 수")
    ap.add_argument("--extra", default="", help="덧붙일 특징. 쉼표로. raw/norm: root,vel,ang / compact: sum")
    ap.add_argument("--hand_dir", default="hand_prob", help="extra 에 hand 가 있을 때: u11 이 저장한 값의 폴더 (data/ 아래)")
    ap.add_argument("--seed", type=int, default=0, help="jitter 무작위 시드")
    ap.add_argument("--val_groups", default="", help="검증에 쓸 그룹을 직접 지정 (예: 5,6). 교차검증용. "
                                                     "test 그룹은 그대로 두고 나머지를 train/val 로 다시 나눈다")
    ap.add_argument("--relabel", default="", choices=["", "carry"],
                    help="carry: 걷는 두 클래스의 라벨을 키포인트에서 다시 만든다. "
                         "손목 높이가 기준 이상이면 '팔을 들고 걷기', 아니면 '팔을 내리고 걷기'")
    ap.add_argument("--carry_thr", type=float, default=0.2, help="--relabel carry 의 손목 높이 기준 (몸통 길이 단위)")
    ap.add_argument("--mirror", type=int, default=0, help="학습 데이터 좌우 반전 증강 (0/1)")
    ap.add_argument("--no_velocity", action="store_true")
    ap.add_argument("--no_angles", action="store_true")
    ap.add_argument("--no_root", action="store_true")
    ap.add_argument("--no_rotation", action="store_true")
    ap.add_argument("--no_scale", action="store_true")
    ap.add_argument("--joints", default="", choices=["", "body", "all"], help="기본: raw 는 all(33개), norm/full 은 body(17개)")
    args = ap.parse_args()

    (OUT_DIR / args.tag).parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MANIFEST)
    if args.classes == "main":
        classes = MAIN_CLASSES
    elif args.classes == "all":
        classes = sorted(df["class"].unique())
    else:
        classes = args.classes.split(",")
    df = df[df["class"].isin(classes)].copy()
    df["use"] = df["split"]                           # 이 데이터셋에서의 역할 (기본: manifest 그대로)
    if args.val_groups:
        val_groups = {int(g) for g in args.val_groups.split(",")}
        not_test = df["split"] != "test"
        df.loc[not_test, "use"] = np.where(df.loc[not_test, "group"].isin(val_groups), "val", "train")
    labels = {c: i for i, c in enumerate(classes)}

    rng = np.random.default_rng(args.seed)
    extra = [e for e in args.extra.split(",") if e]
    p2 = import_module("p2_create_dataset")          # 제공된 p2 의 함수를 그대로 가져다 쓴다
    data = {s: dict(X=[], y=[], clip=[]) for s in ("train", "val", "test")}
    dropped = []                                      # 데이터셋에 못 들어간 영상
    n_relabel = 0                                     # --relabel 로 라벨이 바뀐 영상 수

    for clip_id, row in df.iterrows():                # clip_id = manifest 의 행 번호
        path = keypoint_path(row)
        split, y = row["use"], labels[row["class"]]
        if not path.exists():
            dropped.append((row["clip"], split, "키포인트 파일 없음"))
            continue

        if args.features == "given":
            # ---------- 제공 코드 방식 그대로 ----------
            motion = p2.load_raw_keypoints(path)      # 빠진 프레임은 건너뛴 (T,33,3)
            seqs = p2.create_sequences(motion) if len(motion) else []
            if not seqs:
                dropped.append((row["clip"], split, f"30프레임 미만({len(motion)})"))
            feats = seqs
        else:
            clip = load_clip(path)                    # 빠진 프레임을 보간한 (T,33,3)
            if clip is None or clip["detect_ratio"] < 0.5:
                dropped.append((row["clip"], split, "포즈 검출 50% 미만"))
                continue
            if args.relabel == "carry" and row["class"] in ("Walking", "WalkingWithDrill"):
                # 라벨을 영상 제목이 아니라 뼈대에서 만든다
                raised = wrist_height(clip["world"]) >= args.carry_thr
                new_y = labels["WalkingWithDrill" if raised else "Walking"]
                n_relabel += int(new_y != y)
                y = new_y
            versions = [(clip["world"], clip["image"])]
            if split == "train" and args.mirror:      # 증강은 학습 데이터에만
                versions.append(mirror_clip(clip["world"], clip["image"]))

            hand = np.load(ROOT / "data" / args.hand_dir / f"{row['clip']}.npy") if {"hand", "handmean"} & set(extra) else None   # u11 이 저장한 값
            feats = []
            for world, image in versions:
                feats += make_samples(world, image, vars(args), train=(split == "train"), rng=rng, hand=hand)

        for f in feats:
            data[split]["X"].append(f)
            data[split]["y"].append(y)
            data[split]["clip"].append(clip_id)

    out = {}
    for s in data:
        out[f"X_{s}"] = np.asarray(data[s]["X"], dtype=np.float32)
        out[f"y_{s}"] = np.asarray(data[s]["y"], dtype=np.int64)
        out[f"clip_{s}"] = np.asarray(data[s]["clip"], dtype=np.int64)
    np.savez_compressed(OUT_DIR / f"{args.tag}.npz", **out)

    n_total = df.groupby("use").size().to_dict()
    if args.relabel == "carry":                       # 클래스 이름도 뜻에 맞게 바꾼다
        classes = [{"Walking": "WalkArmsDown", "WalkingWithDrill": "WalkArmRaised"}.get(c, c) for c in classes]
        print(f"  라벨이 바뀐 영상 {n_relabel}개 (기준 손목 높이 {args.carry_thr})")
    config = dict(vars(args), class_names=classes, n_clips_total=n_total,
                  n_dropped={s: sum(1 for d in dropped if d[1] == s) for s in data})
    (OUT_DIR / f"{args.tag}_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")

    print(f"[{args.tag}] features={args.features}+{extra}, sampling={args.sampling}, 클래스 {len(classes)}개")
    for s in data:
        X = out[f"X_{s}"]
        counts = np.bincount(out[f"y_{s}"], minlength=len(classes)).tolist()
        print(f"  {s:5s}: 윈도우 {X.shape}, 영상 {len(set(data[s]['clip']))}/{n_total.get(s, 0)}개, "
              f"클래스별 윈도우 {counts}")
    if dropped:
        reasons = pd.Series([d[2].split("(")[0] for d in dropped]).value_counts().to_dict()
        print(f"  빠진 영상 {len(dropped)}개: {reasons}")


if __name__ == "__main__":
    main()
