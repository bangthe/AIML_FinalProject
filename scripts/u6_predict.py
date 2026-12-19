"""
u6_predict.py  -  학습한 모델로 영상의 동작을 예측 (p4의 업그레이드 버전)

제공된 p4 와 하는 일은 같다: 키포인트 -> 모델 입력 -> 확률 -> 예측 클래스 -> Unity CSV + viser.
p4 는 모델 파일, 라벨 파일, 입력 파일이 코드 안에 고정돼 있어서 모델과 영상을 바꿔 가며 쓸 수 없다.

p4 와 다른 점
  - 모델을 이름으로 고른다 (--run). 체크포인트에 같이 저장해 둔 정보(모델 종류, 입력 크기,
    클래스 이름, 표준화에 쓴 평균·표준편차, 데이터셋 옵션)를 읽어서 학습 때와 똑같은 입력을 만든다
      * 입력은 u2 의 make_samples 를 그대로 부른다 (학습 데이터와 같은 함수)
      * 디폴트 코드 모델(e0_given_mlp)은 p4 의 load_raw_keypoints / create_sequences 를 그대로 부른다
  - 같은 영상을 디폴트 코드 모델로도 예측해서 나란히 보여 준다 (--baseline)
  - 입력을 세 가지로 받는다
      --input 클립이름 또는 npz 경로   이미 뽑아 둔 키포인트
      --video 영상파일                 직접 찍은 영상: 키포인트 추출(u1 과 같은 함수)부터 한다
      --split test                     test 영상 전부 -> 표로 저장 + 학습 때 평가와 같은지 확인
  - 정답을 아는 영상이면 맞았는지도 같이 출력한다

실행 예:
  python scripts/u6_predict.py                                      # 예시 영상 하나 (viser 로 재생)
  python scripts/u6_predict.py --input WalkingWithDrill_g02_c04     # 실패 사례
  python scripts/u6_predict.py --video my_video.mp4 --label UsingTheDrill
  python scripts/u6_predict.py --split test                         # test 140개 전부
"""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from u_common import build_model, load_clip, smooth            # noqa: E402
from u2_create_dataset import keypoint_path, make_samples      # noqa: E402
from u11_hand_cnn import fuse                                  # noqa: E402

DATA_DIR = ROOT / "data" / "dataset_hri30"
CKPT_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"
MANIFEST = ROOT / "data" / "hri30_manifest.csv"

FINAL_RUN = "kc0_compact_sum_lstm_std"       # 최종 모델 (UPGRADE_LOG 파트 8)
DEFAULT_RUN = "e0_given_mlp"                 # 디폴트 코드로 학습한 모델 (파트 0)
EXAMPLE_CLIP = "UsingTheDrill_g02_c01"       # 디폴트 코드는 틀리고 최종 모델은 맞히는 test 영상


# ----------------------------------------------------------------------------
# 모델 불러오기
# ----------------------------------------------------------------------------
def load_model(run, seed):
    """
    u3 이 저장한 체크포인트(검증 정확도가 가장 높았던 에폭)를 읽어 모델을 만든다.
    체크포인트에는 가중치 말고도 "어떤 입력으로 학습했는지"가 같이 들어 있다.
    """
    path = CKPT_DIR / f"{run}_s{seed}_best.pth"
    if not path.exists():
        sys.exit(f"체크포인트가 없습니다: {path}\n먼저 u3_train.py 로 '{run}' 을 학습하세요.")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    # 데이터셋을 만들 때 쓴 옵션. 체크포인트 안에 들어 있고, 예전 체크포인트면 설정 파일에서 읽는다
    opt = ck.get("data_config") or json.loads(
        (DATA_DIR / f"{ck['data_name']}_config.json").read_text(encoding="utf-8"))

    n_classes = len(ck["class_names"])
    if ck["model_name"] == "mlp":                # 제공된 모델 그대로
        ActionMLP = import_module("p3_train_mlp").ActionMLP
        model = ActionMLP(input_size=ck["seq_len"] * ck["n_features"], num_classes=n_classes)
    else:
        model = build_model(ck["model_name"], ck["seq_len"], ck["n_features"], n_classes,
                            dropout=ck["dropout"], hidden=ck.get("hidden", 64))
    model.load_state_dict(ck["model"])
    model.eval()                                 # 평가 모드: Dropout 을 끈다
    return dict(run=run, model=model, opt=opt, classes=ck["class_names"],
                mean=ck["mean"], std=ck["std"], epoch=ck["epoch"],
                shape=f"{ck['seq_len']}x{ck['n_features']}")


# ----------------------------------------------------------------------------
# 손 조각 CNN 의 값 (2단계에서 쓴다. UPGRADE_LOG 파트 11)
# ----------------------------------------------------------------------------
HAND_DIR = ROOT / "data" / "hand_prob"
VIDEO_OF = {}                                    # 키포인트 파일 이름 -> 영상 경로 (--video 로 받은 영상)
_manifest_videos = None


def hand_value(path):
    """
    영상 하나의 '손에 물체를 들고 있을 확률' (프레임마다 두 손 중 큰 쪽, 그것의 영상 평균).  구할 수 없으면 None

    HRI30 의 5개 클래스 영상은 u11 이 미리 구해 둔 값(data/hand_prob)을 읽는다.
    그 밖의 영상(직접 찍은 영상 등)은 영상 파일에서 손 조각을 잘라(u10) 저장해 둔 CNN 5개의 평균을 구한다(u11).
    """
    global _manifest_videos
    stem = Path(path).stem
    cache = HAND_DIR / f"{stem}.npy"
    if not cache.exists():
        if _manifest_videos is None:
            _manifest_videos = pd.read_csv(MANIFEST).set_index("clip")["video_path"].to_dict()
        video = VIDEO_OF.get(stem) or (ROOT / _manifest_videos[stem] if stem in _manifest_videos else None)
        if video is None or not Path(video).exists() or not (CKPT_DIR / "hand_cnn_k0.pth").exists():
            return None
        u11 = import_module("u11_hand_cnn")
        res = import_module("u10_hand_patches").extract(video, path)
        if res is None:
            return None
        HAND_DIR.mkdir(parents=True, exist_ok=True)
        np.save(cache, u11.predict(u11.load_models(), res[0]))
    return float(np.load(cache).max(axis=1).mean())


# ----------------------------------------------------------------------------
# 예측
# ----------------------------------------------------------------------------
@torch.no_grad()
def predict(m, path, hand=True):
    """
    키포인트 파일 하나 -> (클래스별 확률, 입력 샘플 수).  예측할 수 없으면 (None, 이유)

    hand=True 이고 최종 모델이면 2단계까지 한 확률을 돌려준다:
      1단계 뼈대 LSTM 의 답이 걷는 두 클래스 중 하나일 때, 손 조각 CNN 의 값과 평균 내어 둘 중 하나를 정한다 (u11 의 fuse).
    hand=False 면 뼈대 LSTM 만의 확률이다.

    영상 하나에서 샘플이 여러 개 나오면(1초 윈도우 방식) 샘플별 확률을 평균 낸다 (p4 와 같은 방식).
    최종 모델은 영상 전체를 30프레임으로 뽑으므로 샘플이 하나다.
    """
    if m["opt"]["features"] == "given":
        # ---------- 제공된 p4 방식 그대로: 빠진 프레임은 건너뜀, 30프레임 윈도우, 간격 15 ----------
        p4 = import_module("p4_predict")
        try:
            samples = p4.create_sequences(p4.load_raw_keypoints(Path(path)))
        except ValueError as e:                  # 포즈가 잡힌 프레임이 30개 미만
            return None, str(e)
    else:
        clip = load_clip(path)                   # 빠진 프레임을 보간한 (T,33,3)
        if clip is None:
            return None, "포즈가 한 번도 잡히지 않음"
        samples = make_samples(clip["world"], clip["image"], m["opt"])   # 학습 때와 같은 함수

    X = torch.tensor(np.asarray(samples), dtype=torch.float32)          # (샘플 수, 30, 특징 수)
    if m["mean"] is not None:                    # 표준화: 학습 데이터에서 구한 평균·표준편차를 그대로 쓴다
        X = (X - m["mean"]) / m["std"]
    prob = torch.softmax(m["model"](X), dim=1).mean(dim=0).numpy()    # 샘플별 확률의 평균 (클래스 수,)
    if hand and m["run"] == FINAL_RUN:
        prob = fuse(prob, m["classes"], hand_value(path))            # 값을 구할 수 없으면(None) 그대로 돌려준다
    return prob, len(samples)


def find_input(name, mf):
    """--input 값(클립 이름 또는 npz 경로) -> (키포인트 파일 경로, manifest 의 행 또는 None)"""
    p = Path(name)
    stem = p.stem if p.suffix == ".npz" else name
    row = mf[mf["clip"] == stem]
    info = row.iloc[0] if len(row) else None
    if p.suffix == ".npz" and p.exists():
        return p, info
    if info is not None:
        return keypoint_path(info), info
    sys.exit(f"'{name}' 을 찾을 수 없습니다. npz 경로나 data/hri30_manifest.csv 의 clip 이름을 주세요.")


def extract_video(video, complexity, redo):
    """직접 찍은 영상 -> data/my_keypoints/<이름>.npz.  학습 데이터와 같은 함수(u1)로 뽑는다."""
    video = Path(video)
    if not video.exists():
        sys.exit(f"영상이 없습니다: {video}")
    out = ROOT / "data" / "my_keypoints" / f"{video.stem}.npz"
    VIDEO_OF[video.stem] = video                 # 손 조각을 자를 때 쓴다
    if redo or not out.exists():
        print(f"키포인트 추출 중: {video.name} (MediaPipe, CPU) ...", flush=True)
        _, n_frames, n_det = import_module("u1_extract_keypoints").extract_one(
            (str(video), str(out), complexity))
        print(f"  영상 {n_frames}프레임 중 포즈 검출 {n_det}프레임 -> {out}")
    return out


# ----------------------------------------------------------------------------
# Unity 용 부가 정보
# ----------------------------------------------------------------------------
def root_trajectory(clip, win=15):
    """
    사람이 실제로 움직인 경로를 화면 좌표에서 대략 추정한다. 반환 (T,2): 가로(x), 깊이(z) [m], 클립 평균이 0.

    MediaPipe 3D 좌표는 골반이 항상 원점이라 "걸어서 이동했다"가 들어 있지 않다. Unity 에서 캐릭터가
    제자리걸음만 하지 않도록, 화면에서의 골반 위치와 몸통 크기로 추정한다.
      화면에서 몸통이 s 픽셀 = 3D 에서 몸통 길이 m 미터  ->  1미터 = s/m 픽셀
      가로 = (골반의 화면 x - 화면 가운데) / (s/m),  깊이 = 초점거리 / (s/m)   (초점거리는 화면 너비와 같다고 가정)
    대략적인 추정이라 보여 주는 용도로만 쓴다 (모델 입력에는 쓰지 않는다).
    """
    world, image = clip["world"], clip["image"]
    w, h = float(clip.get("width", 720)), float(clip.get("height", 480))
    hip = (image[:, 23, :2] + image[:, 24, :2]) / 2 * [w, h]
    sho = (image[:, 11, :2] + image[:, 12, :2]) / 2 * [w, h]
    body_px = np.linalg.norm(sho - hip, axis=1)
    body_m = np.linalg.norm((world[:, 11] + world[:, 12]) / 2 - (world[:, 23] + world[:, 24]) / 2, axis=1)
    px_per_m = np.maximum(body_px / np.maximum(body_m, 1e-6), 1e-6)
    xz = np.stack([(hip[:, 0] - w / 2) / px_per_m, w / px_per_m], axis=1)
    xz = smooth(xz, win)                         # 프레임마다 튀므로 0.5초 이동평균
    return xz - xz.mean(axis=0)


def camera_tilt(clip, win=15):
    """
    카메라가 사람을 내려다보는 각도 때문에 생긴 기울기를 추정한다. 반환 (T,2): 프레임마다 "진짜 위쪽 방향"의 (x, z) 성분 (y 는 1).

    MediaPipe 3D 좌표의 축은 카메라 기준이다. HRI30 은 카메라가 위에서 비스듬히 내려다보며 찍어서,
    똑바로 선 사람도 3D 좌표에서는 카메라 쪽으로 20도쯤 기울어 있다 (발목 -> 어깨 방향으로 확인).
    그대로 캐릭터에 입히면 캐릭터가 기울어 서 있게 되므로, Unity 에서 이 방향이 위(y)가 되도록 돌려 준다.
      내려다보는 각도 = 클립 전체에서 '발목 가운데 -> 어깨 가운데' 가 깊이(z) 쪽으로 기운 각도의 중앙값
      사람이 화면 가장자리에 있으면 기울기가 옆(x)으로도 나타난다 (세로선이 가장자리에서 벌어져 보이는 것과 같다)
    모델 입력에는 쓰지 않는다 (각도·거리 특징은 좌표축을 돌려도 값이 같다).
    """
    world, image = clip["world"], clip["image"]
    axis = (world[:, 11] + world[:, 12]) / 2 - (world[:, 27] + world[:, 28]) / 2
    pitch = np.median(np.arctan2(-axis[:, 2], axis[:, 1]))          # 카메라가 내려다보는 각도 [rad]
    hip_x = smooth((image[:, 23, 0] + image[:, 24, 0]) / 2, win)
    side = np.arctan(hip_x - 0.5)                                  # 화면 가운데에서 벗어난 각도 (초점거리 = 화면 너비로 가정)
    return np.stack([np.tan(pitch) * np.sin(side), -np.tan(pitch) * np.cos(side)], axis=1)


def export_unity_meta(json_path, name, clip, true_label, outputs, classes, prob, stage1=None):
    """
    Unity 가 CSV 와 같이 읽는 정보 (같은 이름의 .json).
    CSV 는 제공된 p4 형식 그대로 두고(제공된 Unity 코드로도 읽힘), 예측 결과와 이동 경로는 여기에 따로 적는다.
    """
    run, pred, conf = outputs[0]
    base = outputs[1] if len(outputs) > 1 else ("", "", 0.0)
    root = root_trajectory(clip)
    up = camera_tilt(clip)
    meta = dict(clip=name, fps=float(clip["fps"]), n_frames=int(len(clip["world"])),
                true_label=true_label or "", predicted=pred, confidence=round(conf, 4), model=run,
                baseline_model=base[0], baseline_predicted=base[1], baseline_confidence=round(float(base[2]), 4),
                class_names=list(classes), probabilities=[round(float(p), 4) for p in prob],
                # 2단계 예측의 내용: 1단계(뼈대 LSTM)의 답과 손 조각 CNN 의 값. 값이 없으면 -1
                skeleton_predicted=stage1[0] if stage1 else "", skeleton_confidence=round(stage1[1], 4) if stage1 else 0.0,
                hand_value=round(stage1[2], 4) if stage1 and stage1[2] is not None else -1.0,
                root_x=[round(float(v), 4) for v in root[:, 0]], root_z=[round(float(v), 4) for v in root[:, 1]],
                up_x=[round(float(v), 4) for v in up[:, 0]], up_z=[round(float(v), 4) for v in up[:, 1]])
    json_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"Unity meta saved: {json_path}")


# ----------------------------------------------------------------------------
# 영상 하나
# ----------------------------------------------------------------------------
def predict_one(models, path, true_label, split, use_viser):
    z = np.load(path, allow_pickle=True)
    n_frames = int(z["n_frames"]) if "n_frames" in z else len(z["data"]) // 33
    print(f"\nInput: {path.name}")
    print(f"Frames: {n_frames} (포즈 검출 {len(z['data']) // 33})")
    if true_label:
        print(f"정답: {true_label}" + (f"  [{split}]" if split else ""))
    if split in ("train", "val"):
        print("  ※ 학습/검증에 쓴 영상입니다. 성능 확인은 test 영상이나 새로 찍은 영상으로 하세요.")

    outputs = []                                 # (모델 이름, 예측 클래스, 확신도)
    stage1 = None                                # 최종 모델의 1단계 결과 (예측, 확신도, 손 조각 값)
    for m in models:
        prob, n = predict(m, path)
        tag = " (디폴트 코드)" if m["run"] == DEFAULT_RUN else ""
        print(f"\n[{m['run']}]{tag}")
        if prob is None:
            print(f"  예측 불가: {n}")
            continue
        print(f"Sequences: {n}  (입력 {m['shape']})")
        if m["run"] == FINAL_RUN:                # 2단계에서 무엇이 바뀌었는지 보여 준다
            first, _ = predict(m, path, hand=False)
            hand = hand_value(path)
            stage1 = (m["classes"][int(first.argmax())], float(first.max()), hand)
            print(f"1단계 (뼈대 LSTM): {stage1[0]} ({stage1[1]:.4f})")
            print("2단계 (손 조각 CNN): " + ("값을 구할 수 없어 1단계 그대로" if hand is None else
                                          f"손에 물체를 들고 있을 확률 {hand:.2f}"))
        print("Prediction probabilities:")
        for name, p in zip(m["classes"], prob):
            print(f"  {name}: {p:.4f}")
        pred = m["classes"][int(prob.argmax())]
        mark = ""
        if true_label:
            mark = "  -> 정답" if pred == true_label else f"  -> 오답 (정답: {true_label})"
        print(f"Predicted action: {pred}{mark}")
        outputs.append((m["run"], pred, float(prob.max())))
        if len(outputs) == 1:
            main_classes, main_prob = m["classes"], prob
    if not outputs:
        return

    # ---- Unity 용 CSV (제공된 p4 의 함수를 그대로 사용) + viser ----
    clip = load_clip(path)
    world = clip["world"]                        # (T,33,3), 빠진 프레임 보간
    clip["width"] = int(z["width"]) if "width" in z else 720      # 화면 크기 (이동 경로 추정에 쓴다)
    clip["height"] = int(z["height"]) if "height" in z else 480
    p4 = import_module("p4_predict")
    run, pred, conf = outputs[0]
    csv_path = ROOT / "data" / "output" / f"{path.stem}_{pred}.csv"
    p4.export_unity_csv(world, csv_path)
    export_unity_meta(csv_path.with_suffix(".json"), path.stem, clip, true_label, outputs, main_classes, main_prob, stage1)

    if use_viser:
        from utils.viser_test import PoseViser
        vis = PoseViser(fps=int(round(clip["fps"])))
        vis.server.scene.set_up_direction("+y")  # p1/u1 이 y 를 위쪽으로 저장하므로
        gui = vis.server.gui
        gui.add_text("Predicted Action", initial_value=pred, disabled=True)
        gui.add_number("Confidence", initial_value=round(conf, 4), disabled=True)
        if true_label:
            gui.add_text("True Label", initial_value=true_label, disabled=True)
        for other_run, other_pred, other_conf in outputs[1:]:
            gui.add_text(f"{other_run}", initial_value=f"{other_pred} ({other_conf:.2f})", disabled=True)
        try:
            print(f"실제 주소 -> http://localhost:{vis.server.get_port()}  (끝내기: Ctrl+C)")
        except AttributeError:
            pass
        floor = world[:, [29, 30, 31, 32], 1].min()          # 발이 바닥(y=0)에 닿도록 올린다
        vis.play_sequence(world - np.array([0, floor, 0]))


# ----------------------------------------------------------------------------
# 여러 영상 (split 전체)
# ----------------------------------------------------------------------------
def predict_split(models, mf, split, classes, seed):
    main, base = models[0], (models[1] if len(models) > 1 else None)
    classes = classes or main["classes"]
    rows = []
    for _, r in mf[(mf["split"] == split) & (mf["class"].isin(classes))].iterrows():
        row = dict(clip=r["clip"], group=int(r["group"]), true=r["class"])
        for prefix, m in (("", main), ("base_", base)):
            if m is None:
                continue
            prob, _ = predict(m, keypoint_path(r))
            if prob is None:
                row[f"{prefix}pred"], row[f"{prefix}confidence"] = "", np.nan
            else:
                row[f"{prefix}pred"] = m["classes"][int(prob.argmax())]
                row[f"{prefix}confidence"] = round(float(prob.max()), 3)
            row[f"{prefix}correct"] = row[f"{prefix}pred"] == r["class"]
            if m["run"] == FINAL_RUN:            # 1단계(뼈대 LSTM)만의 결과와 손 조각 값도 같이 적는다
                first, _ = predict(m, keypoint_path(r), hand=False)
                hand = hand_value(keypoint_path(r))
                row["lstm_pred"] = m["classes"][int(first.argmax())]
                row["lstm_confidence"] = round(float(first.max()), 3)
                row["lstm_correct"] = row["lstm_pred"] == r["class"]
                row["hand"] = np.nan if hand is None else round(hand, 3)
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("해당하는 영상이 없습니다.")

    out_dir = RESULT_DIR / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    known = all(c in main["classes"] for c in classes)        # 모델이 배운 클래스만 있는가
    name = f"{main['run']}_s{seed}_{split}" + ("" if known else "_unseen")
    df.to_csv(out_dir / f"{name}.csv", index=False)

    print(f"\n[{split}] 영상 {len(df)}개, 모델 {main['run']} (시드 {seed})")
    if not known:
        # 모델이 배운 적 없는 동작을 넣으면 어떻게 되는가
        print("모델이 배우지 않은 클래스가 들어 있습니다 -> 정확도 대신 무엇으로 예측했는지 봅니다.")
        print(pd.crosstab(df["true"], df["pred"]).to_string())
        print(f"평균 확신도 {df['confidence'].mean():.3f}, 확신도 0.9 이상 {int((df['confidence'] >= 0.9).sum())}개")
        print(f"저장: {out_dir / (name + '.csv')}")
        return

    two_stage = "lstm_pred" in df
    if two_stage:
        print(f"영상 정확도 (2단계: 뼈대 LSTM + 손 조각 CNN): {df['correct'].mean():.3f} ({int(df['correct'].sum())}/{len(df)})")
        changed = df[df["pred"] != df["lstm_pred"]]
        print(f"  2단계에서 답이 바뀐 영상 {len(changed)}개: 맞게 바뀜 {int(changed['correct'].sum())}, "
              f"틀리게 바뀜 {int(changed['lstm_correct'].sum())}")
        for _, r in changed.iterrows():
            print(f"    {r['clip']}: {r['lstm_pred']} -> {r['pred']} (손 조각 값 {r['hand']:.2f}, 정답 {r['true']})")
    acc = df["lstm_correct"].mean() if two_stage else df["correct"].mean()      # 아래 확인은 1단계(LSTM)만의 값으로 한다
    print(f"영상 정확도{' (1단계 뼈대 LSTM 만)' if two_stage else ''}: {acc:.3f}")
    print(f"  맞힌 영상의 평균 확신도 {df.loc[df['correct'], 'confidence'].mean():.3f}, "
          f"틀린 영상의 평균 확신도 {df.loc[~df['correct'], 'confidence'].mean():.3f}")

    # 학습 때(u3) 구한 test 정확도와 같아야 한다 = 예측 코드가 학습 때와 같은 입력을 만든다는 확인
    summary = RESULT_DIR / main["run"] / "summary.json"
    if split == "test" and summary.exists():
        per_seed = {r["seed"]: r for r in json.loads(summary.read_text(encoding="utf-8"))["per_seed"]}
        if seed in per_seed:
            trained = per_seed[seed]["test"]["clip_acc"]
            same = "일치" if abs(trained - acc) < 1e-9 else "불일치 !!"
            print(f"  학습 때 평가한 값 {trained:.3f} -> {same}")

    print("\n정답(행) x 예측(열)")
    print(pd.crosstab(df["true"], df["pred"]).reindex(index=main["classes"], columns=main["classes"],
                                                      fill_value=0).to_string())

    if base is not None:
        print(f"\n디폴트 코드({base['run']}) 영상 정확도: {df['base_correct'].mean():.3f} "
              f"({int(df['base_correct'].sum())}/{len(df)})")
        both = int((df["correct"] & df["base_correct"]).sum())
        only_main = df[df["correct"] & ~df["base_correct"]]
        only_base = df[~df["correct"] & df["base_correct"]]
        neither = df[~df["correct"] & ~df["base_correct"]]
        print(f"  둘 다 맞힘 {both} | 최종만 맞힘 {len(only_main)} | 디폴트만 맞힘 {len(only_base)} | 둘 다 틀림 {len(neither)}")
        for title, part in (("최종만 맞힘", only_main), ("디폴트만 맞힘", only_base), ("둘 다 틀림", neither)):
            for _, r in part.iterrows():
                print(f"    [{title}] {r['clip']}: 최종 {r['pred']} ({r['confidence']:.2f}), "
                      f"디폴트 {r['base_pred']} ({r['base_confidence']:.2f})")
    print(f"\n저장: {out_dir / (name + '.csv')}")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="", help="클립 이름(manifest 의 clip) 또는 키포인트 npz 경로")
    ap.add_argument("--video", default="", help="영상 파일. 키포인트 추출부터 한다")
    ap.add_argument("--label", default="", help="--video / npz 경로를 줄 때 정답을 알면 적는다 (맞았는지 표시용)")
    ap.add_argument("--split", default="", choices=["", "train", "val", "test"], help="이 split 의 영상을 전부 예측")
    ap.add_argument("--classes", default="", help="--split 과 함께: 예측할 클래스를 쉼표로 (기본: 모델이 배운 클래스)")
    ap.add_argument("--run", default=FINAL_RUN, help="예측에 쓸 모델 (u3 의 run 이름)")
    ap.add_argument("--baseline", default=DEFAULT_RUN, help="같이 비교할 모델. none 이면 비교 안 함")
    ap.add_argument("--seed", type=int, default=42, help="어느 시드로 학습한 모델을 쓸지")
    ap.add_argument("--complexity", type=int, default=2, help="--video: MediaPipe 모델 크기 (학습 데이터는 2)")
    ap.add_argument("--redo", action="store_true", help="--video: 이미 뽑은 키포인트가 있어도 다시 뽑는다")
    ap.add_argument("--no_viser", action="store_true", help="viser 재생 없이 결과만 출력")
    args = ap.parse_args()

    models = [load_model(args.run, args.seed)]
    if args.baseline.lower() != "none" and args.baseline != args.run:
        models.append(load_model(args.baseline, args.seed))
    mf = pd.read_csv(MANIFEST)

    if args.split:
        classes = [c for c in args.classes.split(",") if c]
        predict_split(models, mf, args.split, classes, args.seed)
        return

    if args.video:
        path, info = extract_video(args.video, args.complexity, args.redo), None
    else:
        path, info = find_input(args.input or EXAMPLE_CLIP, mf)
    true_label = args.label or (info["class"] if info is not None else "")
    split = info["split"] if info is not None else ""
    predict_one(models, path, true_label, split, use_viser=not args.no_viser)


if __name__ == "__main__":
    main()
