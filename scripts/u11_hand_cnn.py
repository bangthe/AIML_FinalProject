"""
u11_hand_cnn.py  -  손 주변 조각을 보고 "손에 물체(드릴)를 들고 있는가"를 판단하는 작은 CNN (UPGRADE_LOG 파트 11)

입력  : u10 이 저장한 손 주변 조각 (32x32, RGB)
출력  : 조각마다 값 하나 (들고 있을수록 큼).  프레임의 값 = 두 손 중 큰 쪽 (어느 손에 들었는지는 영상마다 다르므로)
라벨  : 따로 붙이지 않고 영상의 클래스에서 얻는다
          Walking -> 0 (안 들고 있음),  WalkingWithDrill -> 1 (들고 있음)
          나머지 클래스는 학습에 쓰지 않고 값만 구한다.
          (처음에는 UsingTheDrill, MoveForwardWhileDrilling 도 1 로 넣었는데, 그러면 CNN 이 드릴이 아니라
           "팔을 앞으로 뻗은 모습"을 배워서 걷는 두 클래스를 못 갈랐다. --train_classes all 로 다시 해 볼 수 있다)

모델  : Conv 3층짜리 CNN (약 2만 4천 개 파라미터).  (Conv-BatchNorm-ReLU-MaxPool) x3 -> 평균 -> Linear

누가 어느 영상의 값을 내는가 (중요)
  CNN 이 학습 때 본 영상에 대해 내는 값은 실제보다 잘 맞는다. 그 값을 LSTM 의 학습 데이터로 쓰면
  LSTM 은 "이 값은 항상 맞다"고 배우고, 처음 보는 test 영상에서는 그만큼 맞지 않아 어긋난다.
  그래서 교차검증과 같은 5묶음으로 CNN 을 5개 학습하고,
    - 학습/검증 그룹(g05~g14)의 영상 : 그 영상의 그룹을 보지 않은 CNN 이 값을 낸다
    - test 그룹(g01~g04)의 영상      : 5개 CNN 의 평균 (어느 CNN 도 test 그룹을 보지 않았다)
  이렇게 하면 모든 영상의 값이 "처음 보는 영상에 대한 값"이 된다.

실행:  python scripts/u11_hand_cnn.py          (CPU 로 몇 분)
출력:  checkpoints/hand_cnn_k0~4.pth, data/hand_prob/<clip>.npy (30, 2), results/hand/hand_cnn.md, hand_prob.png
       (--train_classes all 은 비교용: checkpoints/hand_all/, data/hand_prob_all/, results/hand/all/ 에 따로 저장)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from u2_create_dataset import MAIN_CLASSES                    # noqa: E402

MANIFEST = ROOT / "data" / "hri30_manifest.csv"
PATCH_DIR = ROOT / "data" / "hand_patches"
PROB_DIR = ROOT / "data" / "hand_prob"
CKPT_DIR = ROOT / "checkpoints"
OUT_DIR = ROOT / "results" / "hand"
CV_FOLDS = [(5, 6), (7, 8), (9, 10), (11, 12), (13, 14)]      # u4 의 교차검증과 같은 묶음
HOLD = {"Walking": 0, "WalkingWithDrill": 1, "UsingTheDrill": 1, "MoveForwardWhileDrilling": 1}


class HandCNN(nn.Module):
    """손 조각 (3,32,32) -> 값 하나 (logit). sigmoid 를 씌우면 '들고 있을 확률'."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),      # 32 -> 16
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),     # 16 -> 8
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),     # 8 -> 4
        )
        self.dropout = nn.Dropout(0.3)
        self.out = nn.Linear(64, 1)

    def forward(self, x):                        # x: (N, 3, 32, 32), 값 0~1
        h = self.features(x).mean(dim=(2, 3))    # 위치에 관계없이 평균 (N, 64)
        return self.out(self.dropout(h)).squeeze(1)


def to_tensor(patches):
    """(..., 32, 32, 3) uint8 -> (..., 3, 32, 32) float 0~1"""
    return torch.tensor(patches, dtype=torch.float32).movedim(-1, -3) / 255.0


def frame_logits(model, x):
    """x (B, 2, 3, 32, 32): 프레임마다 두 손 -> 손별 값 (B, 2)"""
    return model(x.flatten(0, 1)).view(-1, 2)


def augment(x, rng):
    """
    학습용 증강: 좌우 반전, 밝기, 색, 몇 픽셀 이동.
    학습 그룹이 8개(사람·옷이 8가지)뿐이라, 드릴 대신 옷 색을 외우지 않게 색을 흔들고 30% 는 흑백으로 바꾼다.
    """
    if rng.random() < 0.5:
        x = x.flip(-1)
    x = x * (0.8 + 0.4 * torch.rand(x.shape[0], 1, 1, 1, 1))              # 밝기
    x = x * (0.85 + 0.3 * torch.rand(x.shape[0], 1, 3, 1, 1))             # 색 (R, G, B 를 따로)
    gray = (torch.rand(x.shape[0], 1, 1, 1, 1) < 0.3).float()             # 30% 는 흑백
    x = gray * x.mean(dim=2, keepdim=True) + (1 - gray) * x
    dx, dy = rng.integers(-3, 4, size=2)
    return torch.roll(x, (int(dy), int(dx)), dims=(-2, -1)).clamp(0, 1)


def train_cnn(X, y, seed, epochs, log=None):
    """X (N, 2, 32, 32, 3) uint8 프레임 단위, y (N,) 0/1"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = HandCNN()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    Xt, yt = to_tensor(X), torch.tensor(y, dtype=torch.float32)
    for ep in range(epochs):
        model.train()
        order = torch.tensor(rng.permutation(len(Xt)))
        total = 0.0
        for i in range(0, len(order), 64):
            b = order[i:i + 64]
            logit = frame_logits(model, augment(Xt[b], rng)).max(dim=1).values   # 두 손 중 큰 쪽이 프레임의 값
            loss = loss_fn(logit, yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        if log is not None:
            log.append(total / len(order))
    return model.eval()


@torch.no_grad()
def predict(models, patches):
    """patches (30, 2, 32, 32, 3) -> 손별 '들고 있을 확률' (30, 2). 모델이 여러 개면 평균."""
    x = to_tensor(patches)
    return torch.stack([torch.sigmoid(frame_logits(m, x)) for m in models]).mean(dim=0).numpy()


def fuse(prob, classes, hand):
    """
    2단계 결합 (UPGRADE_LOG 파트 11).  prob: 뼈대 LSTM 의 클래스별 확률,  hand: 손 조각 CNN 의 '들고 있을 확률' 영상 평균

    LSTM 의 답이 걷는 두 클래스(Walking, WalkingWithDrill) 중 하나일 때만,
    두 클래스가 나눠 가진 확률을 "LSTM 의 판단과 CNN 의 판단의 평균"으로 다시 나눈다. 다른 클래스의 확률은 그대로다.
      a = P(WalkingWithDrill) / (P(Walking) + P(WalkingWithDrill))     <- LSTM (뼈대)
      b = hand                                                         <- CNN (손 주변 영상)
      드릴을 들고 걷는 쪽의 몫 = (a + b) / 2
    """
    prob = np.array(prob, dtype=np.float64)
    if hand is None or classes[int(prob.argmax())] not in ("Walking", "WalkingWithDrill"):
        return prob
    i, j = classes.index("Walking"), classes.index("WalkingWithDrill")
    total = prob[i] + prob[j]
    share = (prob[j] / total + hand) / 2
    prob[i], prob[j] = total * (1 - share), total * share
    return prob


def load_models():
    """저장해 둔 CNN 5개 (새 영상을 예측할 때 쓴다)."""
    models = []
    for k in range(len(CV_FOLDS)):
        m = HandCNN()
        m.load_state_dict(torch.load(CKPT_DIR / f"hand_cnn_k{k}.pth", map_location="cpu"))
        models.append(m.eval())
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_classes", default="walk", choices=["all", "walk"],
                    help="all: 들고 있음/아님 4개 클래스로 학습,  walk: 걷는 두 클래스(Walking, WalkingWithDrill)만으로 학습")
    ap.add_argument("--folds", default="0,1,2,3,4", help="학습할 묶음 번호 (오래 걸리면 나눠서 실행)")
    args = ap.parse_args()

    # 채택한 것은 walk (기본 경로에 저장). 비교용인 all 은 따로 저장해서 서로 덮어쓰지 않게 한다
    global PROB_DIR, CKPT_DIR, OUT_DIR
    if args.train_classes == "all":
        PROB_DIR, CKPT_DIR, OUT_DIR = ROOT / "data" / "hand_prob_all", CKPT_DIR / "hand_all", OUT_DIR / "all"
        CKPT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(MANIFEST)
    df = df[df["class"].isin(MAIN_CLASSES)].reset_index(drop=True)
    if not all((PATCH_DIR / f"{c}.npz").exists() for c in df["clip"]):
        sys.exit("손 조각이 없습니다 (저장소에는 올리지 않음). 원본 영상을 data/raw_videos/ 에 두고 먼저 실행하세요:\n"
                 "  python scripts/u10_hand_patches.py\n"
                 "(예측과 평가만 할 때는 이 학습이 필요 없습니다. 학습해 둔 CNN 과 영상별 값이 저장소에 들어 있습니다.)")
    patches = {r["clip"]: np.load(PATCH_DIR / f"{r['clip']}.npz")["patches"] for _, r in df.iterrows()}
    PROB_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    use = ["Walking", "WalkingWithDrill"] if args.train_classes == "walk" else list(HOLD)

    def frames_of(rows):
        rows = rows[rows["class"].isin(use)]
        X = np.concatenate([patches[c] for c in rows["clip"]])
        y = np.concatenate([[HOLD[c]] * 30 for c in rows["class"]])
        return X, y

    not_test = df[df["split"] != "test"]
    models, curves = [], []
    for k, groups in enumerate(CV_FOLDS):
        if str(k) not in args.folds.split(","):
            continue
        held = not_test["group"].isin(groups)
        X, y = frames_of(not_test[~held])
        log = []
        model = train_cnn(X, y, args.seed + k, args.epochs, log)
        torch.save(model.state_dict(), CKPT_DIR / f"hand_cnn_k{k}.pth")
        models.append(model)
        curves.append(log)
        for c in not_test[held]["clip"]:                     # 이 CNN 이 보지 않은 그룹의 영상
            np.save(PROB_DIR / f"{c}.npy", predict([model], patches[c]))
        print(f"CNN {k}: 그룹 {groups} 를 빼고 학습 (프레임 {len(y)}개), 손실 {log[0]:.3f} -> {log[-1]:.3f}", flush=True)
    if not all((CKPT_DIR / f"hand_cnn_k{k}.pth").exists() for k in range(len(CV_FOLDS))) or \
            not all((PROB_DIR / f"{c}.npy").exists() for c in not_test["clip"]):
        print("아직 학습하지 않은 묶음이 있습니다. 나머지 --folds 를 실행하세요.")
        return
    models = load_models()
    for c in df[df["split"] == "test"]["clip"]:              # test: 5개의 평균
        np.save(PROB_DIR / f"{c}.npy", predict(models, patches[c]))

    # ---------------- 얼마나 맞는가 (모두 '처음 보는 영상'에 대한 값) ----------------
    df["hold"] = [np.load(PROB_DIR / f"{c}.npy").max(axis=1).mean() for c in df["clip"]]     # 영상 평균
    df["part"] = np.where(df["split"] == "test", "test (g01~g04)", "학습·검증 그룹 (g05~g14)")
    lines = ["손 조각 CNN 이 낸 '들고 있을 확률' (프레임마다 두 손 중 큰 쪽, 영상 평균). 모든 값은 그 영상의 그룹을 보지 않은 CNN 이 낸 것.", "",
             "| 구분 | 클래스 | 영상 수 | 평균 | 최소 | 최대 | 0.5 이상인 영상 |", "|---|---|---|---|---|---|---|"]
    for part, d in df.groupby("part", sort=False):
        for c in MAIN_CLASSES:
            v = d[d["class"] == c]["hold"]
            lines.append(f"| {part} | {c} | {len(v)} | {v.mean():.2f} | {v.min():.2f} | {v.max():.2f} | {(v >= 0.5).sum()} |")
    lines.append("")
    for part, d in df.groupby("part", sort=False):
        w = d[d["class"].isin(["Walking", "WalkingWithDrill"])]
        acc = ((w["hold"] >= 0.5) == (w["class"] == "WalkingWithDrill")).mean()
        h = d[d["class"].isin(HOLD)]
        acc_all = ((h["hold"] >= 0.5) == h["class"].map(HOLD).astype(bool)).mean()
        lines.append(f"- {part}: 이 값 하나(기준 0.5)로 Walking / WalkingWithDrill 을 가르면 {acc:.3f} ({len(w)}개), "
                     f"들고 있음/아님 4개 클래스 전체로는 {acc_all:.3f} ({len(h)}개)")
    wrong = df[df["class"].isin(HOLD) & ((df["hold"] >= 0.5) != df["class"].map(HOLD).fillna(0).astype(bool))]
    lines += ["", "기준 0.5 로 틀리는 영상:"] + [f"- {r['clip']} ({r['split']}): {r['hold']:.2f}" for _, r in wrong.iterrows()]
    (OUT_DIR / "hand_cnn.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    df[["clip", "class", "group", "split", "hold"]].to_csv(OUT_DIR / "hand_prob_by_clip.csv", index=False)
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, (part, d) in zip(axes, df.groupby("part", sort=False)):
        rng = np.random.default_rng(0)
        for i, c in enumerate(MAIN_CLASSES):
            v = d[d["class"] == c]["hold"].values
            ax.scatter(i + rng.uniform(-0.25, 0.25, len(v)), v, s=10, alpha=0.6)
        ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
        ax.set_xticks(range(len(MAIN_CLASSES)))
        ax.set_xticklabels([c.replace("MoveForwardWhileDrilling", "MoveForward").replace("WalkingWithDrill", "WalkWithDrill")
                            for c in MAIN_CLASSES], fontsize=8)
        ax.set_title(part, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("들고 있을 확률 (영상 평균)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "hand_prob.png", dpi=150)


if __name__ == "__main__":
    main()
