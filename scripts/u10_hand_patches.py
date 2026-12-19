"""
u10_hand_patches.py  -  손 주변의 영상 조각을 잘라 저장한다 (UPGRADE_LOG 파트 11)

왜 필요한가
  키포인트(뼈대)에는 드릴이 없다. 그래서 드릴을 팔을 내린 채 들고 걷는 영상은 그냥 걷는 영상과 뼈대가 같고,
  최종 모델의 오답 대부분이 여기서 나온다 (WalkingWithDrill -> Walking).
  드릴은 영상에는 찍혀 있으므로, "손에 무엇을 들고 있는가"를 영상에서 직접 본다.
  손의 위치는 MediaPipe 가 이미 알려 주므로(손목·검지·새끼 관절) 그 주변만 작게 잘라 쓴다.

무엇을 저장하는가
  영상마다, 최종 모델이 쓰는 것과 같은 30개 프레임(u2 의 resample_index)에서
  왼손·오른손 주변을 정사각형으로 잘라 32x32 로 줄인 조각.  -> data/hand_patches/<clip>.npz
    patches (30, 2, 32, 32, 3) uint8, RGB   [프레임, 손(0 왼쪽 / 1 오른쪽)]
    frames  (30,)  영상에서의 프레임 번호

  조각의 한 변 = 화면에서의 몸통 길이(어깨 가운데 ~ 골반 가운데) x SIZE.
  사람이 카메라에서 멀든 가깝든 손과 드릴이 조각 안에서 비슷한 크기로 보이게 하려는 것이다.

실행:  python scripts/u10_hand_patches.py            (5개 클래스 490개 영상, CPU 로 몇 분)
       python scripts/u10_hand_patches.py --sheet     (확인용 그림 results/hand/patch_sheet.png 만 다시 그림)
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from u_common import load_clip                                           # noqa: E402
from u2_create_dataset import MAIN_CLASSES, keypoint_path, resample_index  # noqa: E402

MANIFEST = ROOT / "data" / "hri30_manifest.csv"
PATCH_DIR = ROOT / "data" / "hand_patches"
SEQ, PATCH, SIZE = 30, 32, 1.0
L_SHO, R_SHO, L_HIP, R_HIP = 11, 12, 23, 24
HANDS = ((15, 17, 19), (16, 18, 20))             # (손목, 새끼, 검지) 왼쪽 / 오른쪽


def hand_boxes(image, w, h):
    """
    화면 좌표 (T,33,3; 0~1) -> 프레임마다 두 손의 정사각형 (T, 2, 3) = (가운데 x, 가운데 y, 한 변) [픽셀]
    가운데는 손목·새끼·검지 관절의 평균(손바닥 근처)이다.
    """
    px = image[:, :, :2] * [w, h]
    torso = np.linalg.norm((px[:, L_SHO] + px[:, R_SHO]) / 2 - (px[:, L_HIP] + px[:, R_HIP]) / 2, axis=1)
    side = np.full(len(px), np.median(torso) * SIZE)          # 영상 하나 안에서는 크기를 고정 (프레임마다 흔들리지 않게)
    return np.stack([np.concatenate([px[:, list(j)].mean(axis=1), side[:, None]], axis=1) for j in HANDS], axis=1)


def crop(frame, cx, cy, side):
    """정사각형을 잘라 PATCH x PATCH 로 줄인다. 화면 밖으로 나간 부분은 가장자리 색으로 채운다."""
    half = side / 2
    x0, y0, x1, y1 = (int(round(v)) for v in (cx - half, cy - half, cx + half, cy + half))
    pad = max(0, -x0, -y0, x1 - frame.shape[1], y1 - frame.shape[0])
    if pad:
        frame = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    return cv2.resize(frame[y0:y1, x0:x1], (PATCH, PATCH), interpolation=cv2.INTER_AREA)


def extract(video_path, keypoint_file):
    """영상 하나 -> (patches (30,2,32,32,3) RGB, frames (30,)).  실패하면 None"""
    clip = load_clip(keypoint_file)
    if clip is None:
        return None
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    n = min(len(frames), len(clip["image"]))
    if n == 0:
        return None
    idx = np.minimum(resample_index(max(n, SEQ), SEQ), n - 1)   # 30프레임보다 짧으면 마지막 프레임을 반복 (u2 의 pad_to 와 같다)
    boxes = hand_boxes(clip["image"][:n], frames[0].shape[1], frames[0].shape[0])
    out = np.zeros((SEQ, 2, PATCH, PATCH, 3), np.uint8)
    for k, t in enumerate(idx):
        for hand in range(2):
            out[k, hand] = cv2.cvtColor(crop(frames[t], *boxes[t, hand]), cv2.COLOR_BGR2RGB)
    return out, idx


def sheet(df, out_path, per_class=4):
    """확인용: 클래스마다 영상 몇 개의 조각(프레임 6개 x 두 손)을 한 장에 붙인다."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    rows = []
    for c in MAIN_CLASSES:
        d = df[(df["class"] == c) & (df["split"] == "test")]
        rows += [d[d["group"] == g].iloc[0] for g in sorted(d["group"].unique())[:per_class]]
    fig, axes = plt.subplots(len(rows), 1, figsize=(12, 1.25 * len(rows)))
    for ax, r in zip(axes, rows):
        z = np.load(PATCH_DIR / f"{r['clip']}.npz")
        p = z["patches"][::5]                                    # 프레임 6개
        strip = np.hstack([np.hstack(list(p[:, hand])) for hand in range(2)])
        ax.imshow(strip, interpolation="nearest")
        ax.set_title(f"{r['clip']}   (왼쪽 6칸: 왼손, 오른쪽 6칸: 오른손)", fontsize=8, loc="left", pad=2)
        ax.axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    print("saved", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", action="store_true", help="확인용 그림만 다시 그린다")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(MANIFEST)
    df = df[df["class"].isin(MAIN_CLASSES)]
    PATCH_DIR.mkdir(parents=True, exist_ok=True)
    if not args.sheet:
        failed = []
        for i, (_, r) in enumerate(df.iterrows()):
            out = PATCH_DIR / f"{r['clip']}.npz"
            if out.exists() and not args.redo:
                continue
            res = extract(ROOT / r["video_path"], keypoint_path(r))
            if res is None:
                failed.append(r["clip"])
                continue
            np.savez_compressed(out, patches=res[0], frames=res[1])
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(df)}", flush=True)
        print(f"완료: {len(df) - len(failed)}개 저장, 실패 {len(failed)}개 {failed[:5]}")
    sheet(df, ROOT / "results" / "hand" / "patch_sheet.png")


if __name__ == "__main__":
    main()
