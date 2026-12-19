"""
u5_diagnose.py  -  "왜 틀리는가"를 숫자와 그림으로 확인 (실패 분석용)

  1) 클립마다 자세 통계 계산          -> data/clip_pose_stats.csv
     (손목 높이, 팔꿈치 각도, 발목 사이 거리의 변화, 화면에서 골반이 움직인 거리)
  2) 값 하나만으로 두 클래스가 얼마나 갈리는지 (train 에서 기준값을 정해 test 에 적용)
     -> train 에서는 잘 갈리는데 test 에서 안 갈리는 값 = 학습 그룹에만 통하는 "지름길"
  3) 학습한 모델의 오답을 테스트 그룹별로 세기
  4) 윈도우가 클립의 앞/중간/뒤 중 어디인지에 따른 정확도
  5) 그림                              -> results/diagnosis/*.png
  6) 입력 바꿔 넣기: 검증 영상에서 관절 묶음의 "움직임"을 없애거나(첫 프레임 값으로 고정) 손가락을 접어 넣고
     정확도가 얼마나 떨어지는지 -> 모델이 무엇을 보고 판단하는지
     (교차검증으로 학습한 모델 5개 평균, 원본 좌표 입력만 가능)

실행 예:
  python scripts/u5_diagnose.py --run e1_raw_mlp
  python scripts/u5_diagnose.py --occlusion e1_raw_mlp m_raw_lstm      (먼저 u4 --cv 로 학습해 둔 실험)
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
sys.path.insert(0, str(ROOT / "scripts"))

from u_common import (load_clip, joint_angle, build_model,                   # noqa: E402
                      L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI, L_HIP, R_HIP, L_ANK, R_ANK)
from u0_prepare_hri30 import MAIN_CLASSES                                    # noqa: E402

MANIFEST = ROOT / "data" / "hri30_manifest.csv"
OUT_DIR = ROOT / "results" / "diagnosis"


# ----------------------------------------------------------------------------
# 1) 클립별 자세 통계
# ----------------------------------------------------------------------------
def clip_stats(df):
    rows = []
    for _, r in df.iterrows():
        folder = "test_keypoints" if r["split"] == "test" else "raw_keypoints"
        c = load_clip(ROOT / "data" / folder / r["class"] / f"{r['clip']}.npz")
        if c is None:
            continue
        w, im = c["world"], c["image"]
        hip = (w[:, L_HIP] + w[:, R_HIP]) / 2
        sho = (w[:, L_SHO] + w[:, R_SHO]) / 2
        torso = np.linalg.norm(sho - hip, axis=1).mean()              # 몸통 길이 (단위로 사용)

        elbow_l = np.degrees(joint_angle(w[:, L_SHO], w[:, L_ELB], w[:, L_WRI])).mean()
        elbow_r = np.degrees(joint_angle(w[:, R_SHO], w[:, R_ELB], w[:, R_WRI])).mean()
        wrist_l = ((w[:, L_WRI, 1] - hip[:, 1]) / torso).mean()       # 손목이 골반보다 얼마나 높은가
        wrist_r = ((w[:, R_WRI, 1] - hip[:, 1]) / torso).mean()

        wrist_t = (np.maximum(w[:, L_WRI, 1], w[:, R_WRI, 1]) - hip[:, 1]) / torso
        wrist_start = wrist_t[:10].mean()                             # 처음 10프레임의 손목 높이

        step = np.linalg.norm(w[:, L_ANK] - w[:, R_ANK], axis=1) / torso   # 발목 사이 거리

        hip_img = (im[:, L_HIP, :2] + im[:, R_HIP, :2]) / 2
        sho_img = (im[:, L_SHO, :2] + im[:, R_SHO, :2]) / 2
        body_px = np.linalg.norm(sho_img - hip_img, axis=1).mean()
        k = max(len(w) // 3, 1)

        def moved(a, b):                                              # 화면에서 골반이 움직인 거리
            return np.linalg.norm(hip_img[b - 1] - hip_img[a]) / body_px

        rows.append(dict(
            clip=r["clip"], cls=r["class"], group=r["group"], split=r["split"], n_frames=len(w),
            elbow_bent=min(elbow_l, elbow_r), wrist_high=max(wrist_l, wrist_r), wrist_start=wrist_start,
            step_std=step.std(), move_all=moved(0, len(w)),
            move_first=moved(0, k), move_mid=moved(k, 2 * k), move_last=moved(2 * k, len(w))))
    return pd.DataFrame(rows)


def one_feature_accuracy(d, feat, positive, negative):
    """값 하나에 기준선을 그어 두 클래스를 가른다. 기준선은 train 에서만 정한다."""
    d = d[d["cls"].isin([positive, negative])]
    tr, te = d[d["split"] == "train"], d[d["split"] == "test"]
    best_acc, best_t, best_sign = 0, 0, 1
    for sign in (1, -1):
        for t in np.linspace(tr[feat].min(), tr[feat].max(), 200):
            acc = ((sign * tr[feat] > sign * t) == (tr["cls"] == positive)).mean()
            if acc > best_acc:
                best_acc, best_t, best_sign = acc, t, sign
    test_acc = ((best_sign * te[feat] > best_sign * best_t) == (te["cls"] == positive)).mean()
    return best_t, best_acc, test_acc


# ----------------------------------------------------------------------------
# 3, 4) 학습한 모델의 오답
# ----------------------------------------------------------------------------
def load_model(run, seed, subdir=""):
    ck = torch.load(ROOT / "checkpoints" / subdir / f"{run}_s{seed}_best.pth", map_location="cpu",
                    weights_only=False)
    n_cls = len(ck["class_names"])
    if ck["model_name"] == "mlp":
        model = import_module("p3_train_mlp").ActionMLP(ck["seq_len"] * ck["n_features"], n_cls)
    else:
        model = build_model(ck["model_name"], ck["seq_len"], ck["n_features"], n_cls, ck["dropout"], ck.get("hidden", 64))
    model.load_state_dict(ck["model"])
    return model.eval(), ck


def window_position_accuracy(run, seed):
    """테스트 윈도우를 클립 안의 위치(앞/중간/뒤)로 나눠 정확도를 본다."""
    model, ck = load_model(run, seed)
    d = np.load(ROOT / "data" / "dataset_hri30" / f"{ck['data_name']}.npz")
    X = torch.tensor(d["X_test"])
    if ck["mean"] is not None:
        X = (X - ck["mean"]) / ck["std"]
    with torch.no_grad():
        pred = model(X).argmax(1).numpy()
    y, clip = d["y_test"], d["clip_test"]

    pos = np.zeros(len(y))                                            # 0(맨 앞) ~ 1(맨 뒤)
    for c in np.unique(clip):
        idx = np.where(clip == c)[0]
        pos[idx] = np.linspace(0, 1, len(idx)) if len(idx) > 1 else 0.5
    part = np.digitize(pos, [1 / 3, 2 / 3])                           # 0 앞, 1 중간, 2 뒤
    table = pd.DataFrame(
        [[(pred[(y == k) & (part == p)] == k).mean() for p in range(3)] for k in range(len(ck["class_names"]))],
        index=ck["class_names"], columns=["앞", "중간", "뒤"])
    return table


def errors_by_group(run):
    p = pd.read_csv(ROOT / "results" / run / "test_predictions.csv")
    mf = pd.read_csv(MANIFEST)[["clip", "group"]]
    p = p.merge(mf, on="clip")
    wrong = p[~p["correct"]]
    return wrong.groupby(["true", "pred", "group"]).size().unstack(fill_value=0)


# ----------------------------------------------------------------------------
# 6) 모델이 무엇을 보고 판단하는가: 검증 입력을 일부러 바꿔 넣고 정확도 변화를 본다
# ----------------------------------------------------------------------------
PAIRS = {"전체": None, "Walking / WalkingWithDrill": ["Walking", "WalkingWithDrill"],
         "Using / MoveForward": ["UsingTheDrill", "MoveForwardWhileDrilling"]}
FINGERS = [(17, 15), (19, 15), (21, 15), (18, 16), (20, 16), (22, 16)]      # (손가락, 같은 쪽 손목)


def edit_input(J, how, train_mean):
    """J: (N, 30, 33, 3) 원본 좌표.  how 에 따라 일부를 바꾼 복사본을 돌려준다."""
    out = J.copy()
    if how == "얼굴 움직임 제거":            # 그 관절들을 윈도우 첫 프레임 값으로 고정 -> 자세는 남고 움직임만 사라진다
        out[:, :, 0:11] = J[:, :1, 0:11]
    elif how == "팔·손 움직임 제거":
        out[:, :, 11:23] = J[:, :1, 11:23]
    elif how == "다리·발 움직임 제거":
        out[:, :, 25:33] = J[:, :1, 25:33]
    elif how == "손가락을 손목 위치로":       # 손가락 3개를 손목에 겹침 -> 손 방향 정보만 사라진다
        for f, w in FINGERS:
            out[:, :, f] = J[:, :, w]
    elif how == "손가락을 학습 평균값으로":    # (처음 시도한 방식) 손가락이 손목과 동떨어진 곳에 놓인다
        out[:, :, 17:23] = train_mean[17:23]
    elif how == "다리·발을 학습 평균값으로":
        out[:, :, 25:33] = train_mean[25:33]
    return out


def video_accuracy(model, X, y, clip, keep):
    """영상 단위 정확도 (keep 에 있는 정답 클래스의 영상만)."""
    with torch.no_grad():
        prob = torch.softmax(model(torch.tensor(X)), dim=1).numpy()
    ok = [prob[clip == c].mean(0).argmax() == y[clip == c][0]
          for c in np.unique(clip) if y[clip == c][0] in keep]
    return float(np.mean(ok))


def occlusion_cv(run, n_folds=5):
    edits = ["(그대로)", "얼굴 움직임 제거", "팔·손 움직임 제거", "다리·발 움직임 제거",
             "손가락을 손목 위치로", "손가락을 학습 평균값으로", "다리·발을 학습 평균값으로"]
    rows = {}
    for k in range(n_folds):
        model, ck = load_model(f"{run}_k{k}", 42, "cv")
        d = np.load(ROOT / "data" / "dataset_hri30" / f"{ck['data_name']}.npz")
        assert d["X_val"].shape[2] == 99, "원본 좌표(33관절 x 3) 입력에서만 쓸 수 있다"
        X, y, clip = d["X_val"], d["y_val"], d["clip_val"]
        J = X.reshape(len(X), X.shape[1], 33, 3)
        train_mean = d["X_train"].mean((0, 1)).reshape(33, 3)     # 관절 좌표의 학습 평균
        names = ck["class_names"]
        for how in edits:
            X2 = edit_input(J, how, train_mean).reshape(X.shape).astype(np.float32)
            for p_name, classes in PAIRS.items():
                keep = range(len(names)) if classes is None else [names.index(c) for c in classes]
                rows.setdefault(how, {}).setdefault(p_name, []).append(video_accuracy(model, X2, y, clip, keep))
    return pd.DataFrame({g: {p: np.mean(v) for p, v in cols.items()} for g, cols in rows.items()}).T


# ----------------------------------------------------------------------------
# 5) 그림
# ----------------------------------------------------------------------------
def figures(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    color = {"train": "tab:gray", "val": "tab:gray", "test": "tab:red"}

    # (a) Walking vs WalkingWithDrill : 그룹별 손목 높이
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for a, cls in zip(ax, ["WalkingWithDrill", "Walking"]):
        sub = d[d["cls"] == cls]
        a.scatter(sub["group"], sub["wrist_high"], c=sub["split"].map(color), s=22)
        a.axhline(d[d["cls"] == "Walking"]["wrist_high"].mean(), ls="--", c="k", lw=0.8)
        a.set_title(cls); a.set_xlabel("group (red = test groups)"); a.set_xticks(range(1, 15))
    ax[0].set_ylabel("wrist height above hip (torso lengths)")
    fig.suptitle("How the drill is carried differs by group (dashed: Walking mean)")
    fig.tight_layout(); fig.savefig(OUT_DIR / "wrist_height_by_group.png", dpi=130); plt.close(fig)

    # (b) UsingTheDrill vs MoveForward : 걸음을 뗐는가
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for cls, c in [("UsingTheDrill", "tab:blue"), ("MoveForwardWhileDrilling", "tab:orange")]:
        sub = d[d["cls"] == cls]
        ax[0].hist(sub["step_std"], bins=20, alpha=0.6, color=c, label=cls)
        ax[1].plot(["first 1/3", "middle 1/3", "last 1/3"],
                   sub[["move_first", "move_mid", "move_last"]].mean().values, "o-", color=c, label=cls)
    ax[0].set_xlabel("std of ankle-to-ankle distance over the clip"); ax[0].set_ylabel("clips"); ax[0].legend()
    ax[1].set_ylabel("hip movement on screen (torso lengths)"); ax[1].legend()
    ax[0].set_title("Does the person take a step?"); ax[1].set_title("When does the person move?")
    fig.tight_layout(); fig.savefig(OUT_DIR / "using_vs_moveforward.png", dpi=130); plt.close(fig)

    # (c) 클립 길이
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.boxplot([d[d["cls"] == c]["n_frames"] for c in MAIN_CLASSES])
    ax.set_xticklabels([c[:14] for c in MAIN_CLASSES])
    ax.axhline(30, ls="--", c="k", lw=0.8); ax.set_ylabel("frames per clip (dashed: 30-frame window)")
    fig.tight_layout(); fig.savefig(OUT_DIR / "clip_length.png", dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="", help="오답을 볼 실험 이름 (results/<run>)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--occlusion", nargs="*", default=[], help="관절 묶음 가리기를 할 교차검증 실험 이름들")
    args = ap.parse_args()
    pd.set_option("display.width", 250); pd.set_option("display.float_format", "{:.2f}".format)

    if args.occlusion:
        for run in args.occlusion:
            print(f"\n== [{run}] 입력을 바꿔 넣었을 때 검증 영상 정확도 (교차검증 5묶음 평균) ==")
            print(occlusion_cv(run).to_string(float_format="{:.3f}".format))
        return

    df = pd.read_csv(MANIFEST)
    d = clip_stats(df[df["class"].isin(MAIN_CLASSES)])
    d.to_csv(ROOT / "data" / "clip_pose_stats.csv", index=False)

    print("== 클래스별 평균 ==")
    print(d.groupby("cls")[["n_frames", "elbow_bent", "wrist_high", "step_std", "move_all",
                            "move_first", "move_mid", "move_last"]].mean())
    print("\n== WalkingWithDrill 그룹별 팔 자세 (Walking 평균: 손목 높이 "
          f"{d[d.cls == 'Walking'].wrist_high.mean():.2f}, 팔꿈치 {d[d.cls == 'Walking'].elbow_bent.mean():.0f}도) ==")
    print(d[d.cls == "WalkingWithDrill"].groupby("group")[["wrist_high", "elbow_bent"]].mean().T.to_string())

    print("\n== 값 하나로 두 클래스 가르기 (기준값은 train 에서 정함) ==")
    for feat, pos, neg in [("step_std", "MoveForwardWhileDrilling", "UsingTheDrill"),
                           ("move_all", "MoveForwardWhileDrilling", "UsingTheDrill"),
                           ("wrist_start", "MoveForwardWhileDrilling", "UsingTheDrill"),
                           ("wrist_high", "WalkingWithDrill", "Walking"),
                           ("elbow_bent", "WalkingWithDrill", "Walking")]:
        t, tr, te = one_feature_accuracy(d, feat, pos, neg)
        print(f"  {feat:11s} {pos[:16]:16s} vs {neg[:14]:14s}: 기준 {t:6.2f} | train {tr:.3f} | test {te:.3f}")

    print("\n== UsingTheDrill: 팔을 내린 채 시작하는 클립 수 (처음 10프레임 손목 높이 < 0.2), 그룹당 7개 중 ==")
    using = d[d.cls == "UsingTheDrill"]
    print((using["wrist_start"] < 0.2).groupby(using["group"]).sum().to_frame("클립 수").T.to_string())

    figures(d)
    print(f"\n그림 저장: {OUT_DIR}")

    if args.run:
        print(f"\n== [{args.run}] 오답을 테스트 그룹별로 (시드 {args.seed}) ==")
        print(errors_by_group(args.run).to_string())
        print(f"\n== [{args.run}] 윈도우 위치별 정확도 ==")
        print(window_position_accuracy(args.run, args.seed).to_string())


if __name__ == "__main__":
    main()
