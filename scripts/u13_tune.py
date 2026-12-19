"""
u13_tune.py  -  뼈대 모델(LSTM)의 하이퍼파라미터를 그룹 교차검증으로 고른다 (UPGRADE_LOG 파트 13)

파트 9 에서는 값 세 개를 한 번씩만 바꿔 봤고(시드 하나), 묶음 간 편차에 묻혀 차이를 볼 수 없었다.
여기서는 같은 일을 더 엄밀하게 다시 한다.

  - test 는 보지 않는다. test 를 뺀 그룹 10개의 5묶음 교차검증만 쓴다 (u4 --cv 와 같은 묶음, 같은 데이터 파일).
  - 한 설정을 시드 3개 x 5묶음 = 15번 학습한다. 시드마다 검증 영상 350개의 정확도가 하나씩 나온다 -> 평균 ± 시드 간 표준편차.
  - 비교하는 값은 "끝까지 학습한 모델"의 검증 정확도다. 검증 정확도가 가장 높았던 에폭을 고른 값은
    그 검증 묶음을 보고 고른 것이라 실제보다 높게 나온다 (파트 9). 에폭 수도 이렇게 해야 비교할 수 있다.
  - 한 번에 하나씩 바꾼다: 학습률(과 에폭) -> 은닉 크기 -> dropout -> weight decay -> 배치.
    앞 단계에서 고른 값을 다음 단계의 기준으로 쓴다.
  - 고르는 규칙(실행 전에 정함): 기준 설정보다 평균이 높고, 그 차이가 두 설정의 시드 간 표준편차보다 클 때만 바꾼다.
    그렇지 않으면 기준 값을 그대로 둔다.

학습 과정은 u3_train.py 와 같다 (표준화, CrossEntropyLoss, 배치 섞기, 시드 고정). 옵티마이저는 AdamW.

실행:
  python scripts/u13_tune.py --stage lr                      # 학습률 x 에폭
  python scripts/u13_tune.py --stage hidden --base "lr=0.003,epochs=30"
  ...
출력: results/tune/tune.json (설정별 결과가 쌓인다), results/tune/tune.md
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from u_common import build_model  # noqa: E402

DATA_DIR = ROOT / "data" / "dataset_hri30"
OUT_DIR = ROOT / "results" / "tune"
SEEDS = [42, 43, 44]
CV_FOLDS = [(5, 6), (7, 8), (9, 10), (11, 12), (13, 14)]      # u4 --cv 와 같은 묶음
N_FOLDS = len(CV_FOLDS)
EPOCH_MARKS = [30, 60, 100]          # 한 번 100 에폭까지 학습하면서 30, 60, 100 에폭 시점의 값을 같이 적는다
DEFAULT = dict(opt="adamw", lr=0.001, hidden=64, dropout=0.3, wd=0.0, batch=16, data="kc0_compact_sum")
STAGES = {                           # 단계마다 바꿔 보는 값
    "lr": ("lr", [0.0003, 0.001, 0.003, 0.01]),
    "hidden": ("hidden", [32, 64, 128]),
    "dropout": ("dropout", [0.0, 0.3, 0.5]),
    "wd": ("wd", [0.0, 0.01, 0.1]),
    "batch": ("batch", [8, 16, 32]),
    "opt": ("opt", ["adam", "adamw"]),
    "data": ("data", ["kc0_compact_sum_L15", "kc0_compact_sum", "kc0_compact_sum_L60"]),      # 입력 길이 15 / 30 / 60
}


def key_of(cfg):
    return ",".join(f"{k}={cfg[k]}" for k in sorted(cfg))


def dataset(name, fold):
    """교차검증용 데이터 파일. 없으면 u2 로 만든다 (이름 끝의 _L60 은 입력 길이 60)."""
    path = DATA_DIR / "cv" / f"{name}_k{fold}.npz"
    if not path.exists():
        seq = name.rsplit("_L", 1)[1] if "_L" in name else "30"
        subprocess.run([sys.executable, str(ROOT / "scripts" / "u2_create_dataset.py"), "--tag", f"cv/{name}_k{fold}",
                        "--val_groups", ",".join(map(str, CV_FOLDS[fold])), "--features", "compact", "--extra", "sum",
                        "--sampling", "resample", "--seq", seq], check=True, stdout=subprocess.DEVNULL)
    return np.load(path)


def train_fold(cfg, fold, seed, max_epochs):
    """묶음 하나를 검증으로 빼고 학습. 반환: 에폭별 (검증 영상 정확도, 검증 손실, 학습 정확도)"""
    d = dataset(cfg["data"], fold)
    torch.manual_seed(seed)
    np.random.seed(seed)
    X = {s: torch.tensor(d[f"X_{s}"], dtype=torch.float32) for s in ("train", "val")}
    y = {s: torch.tensor(d[f"y_{s}"], dtype=torch.long) for s in ("train", "val")}
    mean = X["train"].mean((0, 1), keepdim=True)
    std = X["train"].std((0, 1), keepdim=True) + 1e-6
    X = {s: (X[s] - mean) / std for s in X}
    model = build_model("lstm", X["train"].shape[1], X["train"].shape[2], int(y["train"].max()) + 1,
                        dropout=cfg["dropout"], hidden=cfg["hidden"])
    criterion = nn.CrossEntropyLoss()
    opt_class = torch.optim.AdamW if cfg["opt"] == "adamw" else torch.optim.Adam
    optimizer = opt_class(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    loader = DataLoader(TensorDataset(X["train"], y["train"]), batch_size=cfg["batch"], shuffle=True)
    val_acc, val_loss, train_acc = [], [], []
    for _ in range(max_epochs):
        model.train()
        correct = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            correct += (logits.argmax(1) == yb).sum().item()
        model.eval()
        with torch.no_grad():
            logits = model(X["val"])
        val_acc.append((logits.argmax(1) == y["val"]).float().mean().item())      # 영상 하나 = 샘플 하나
        val_loss.append(criterion(logits, y["val"]).item())
        train_acc.append(correct / len(y["train"]))
    return val_acc, val_loss, train_acc


def run_config(cfg, max_epochs):
    """설정 하나: 시드 3개 x 5묶음.  에폭 시점마다 시드별 교차검증 정확도(5묶음 평균)를 구한다."""
    acc = np.zeros((len(SEEDS), N_FOLDS, max_epochs))
    loss = np.zeros_like(acc)
    tr = np.zeros_like(acc)
    for i, seed in enumerate(SEEDS):
        for k in range(N_FOLDS):
            acc[i, k], loss[i, k], tr[i, k] = train_fold(cfg, k, seed, max_epochs)
    out = {}
    for e in [m for m in EPOCH_MARKS if m <= max_epochs]:
        per_seed = acc[:, :, e - 1].mean(axis=1)                 # 묶음의 영상 수가 같아서(70개) 평균 = 350개의 정확도
        out[str(e)] = dict(last=float(per_seed.mean()), last_std=float(per_seed.std()), per_seed=per_seed.tolist(),
                           folds=acc[:, :, e - 1].mean(axis=0).tolist(),
                           best_epoch_picked=float(acc[:, :, :e].max(axis=2).mean()),      # 참고: 가장 좋은 에폭을 골랐을 때
                           val_loss=float(loss[:, :, e - 1].mean()), val_loss_min=float(loss[:, :, :e].min(axis=2).mean()),
                           train_acc=float(tr[:, :, e - 1].mean()))
    return out


def parse_base(text):
    cfg = dict(DEFAULT)
    for part in filter(None, text.split(",")):
        k, v = part.split("=")
        cfg[k] = type(DEFAULT[k])(v) if k in DEFAULT else v
    return cfg


def write_table(store):
    lines = ["뼈대 모델(LSTM) 하이퍼파라미터 탐색. 그룹 교차검증 5묶음 x 시드 3개, 끝까지 학습한 모델의 검증 영상 정확도(350개).", "",
             "| 단계 | 옵티마이저 | 학습률 | 은닉 | dropout | weight decay | 배치 | 입력 | 에폭 | 교차검증 (평균 ± 시드 간 표준편차) | 가장 좋은 에폭을 골랐다면 | 검증 손실 (마지막) | train |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for item in store.values():
        c = item["cfg"]
        for e, r in item["result"].items():
            if item["stage"] != "lr" and int(e) != item.get("epochs", 30):
                continue
            lines.append(f"| {item['stage']} | {c['opt']} | {c['lr']} | {c['hidden']} | {c['dropout']} | {c['wd']} | {c['batch']} | "
                         f"{c['data']} | {e} | {r['last']:.3f} ± {r['last_std']:.3f} | {r['best_epoch_picked']:.3f} | "
                         f"{r['val_loss']:.2f} | {r['train_acc']:.3f} |")
    (OUT_DIR / "tune.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_plot(store)


def write_plot(store):
    """단계마다 한 칸: 바꾼 값에 따른 교차검증 정확도 (막대 = 시드 간 표준편차). 점선은 디폴트 설정."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    titles = dict(lr="learning rate", hidden="hidden size", dropout="dropout", wd="weight decay (AdamW)",
                  batch="batch size", data="input length (frames)")
    base_key = f"{key_of(DEFAULT)}|{max(EPOCH_MARKS)}"
    ref = store[base_key]["result"]["30"]["last"] if base_key in store else None
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharey=True)
    for ax, (stage, title) in zip(axes.ravel(), titles.items()):
        own = [v for v in store.values() if v["stage"] == stage]
        if not own:
            continue
        # 이 단계의 값만 다른 설정을 모두 모은다 (기준 설정은 다른 단계에서 이미 계산돼 있을 수 있다)
        rest = {k: v for k, v in own[0]["cfg"].items() if k != stage}
        label = lambda v: str(v["cfg"][stage]).replace("kc0_compact_sum_L", "").replace("kc0_compact_sum", "30")
        marks = [str(e) for e in EPOCH_MARKS] if stage == "lr" else [str(own[0].get("epochs", 30))]
        found = {}
        for v in store.values():
            if {k: x for k, x in v["cfg"].items() if k != stage} == rest and all(e in v["result"] for e in marks):
                found.setdefault(label(v), v)
        items = sorted(found.values(), key=lambda v: float(label(v)))
        for e in marks:
            xs = [label(v) for v in items]
            ys = [v["result"][e]["last"] for v in items]
            err = [v["result"][e]["last_std"] for v in items]
            ax.errorbar(range(len(xs)), ys, yerr=err, marker="o", capsize=4, label=f"{e} epochs")
            ax.set_xticks(range(len(xs)))
            ax.set_xticklabels(xs)
        if ref is not None:
            ax.axhline(ref, color="gray", linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        if stage == "lr":
            ax.legend(fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("CV accuracy (5 folds x 3 seeds)")
    fig.suptitle("LSTM hyperparameter search: one value changed at a time (dashed = default setting)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "tune.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list(STAGES))
    ap.add_argument("--base", default="", help='앞 단계에서 고른 값. 예: "lr=0.003,hidden=64"')
    ap.add_argument("--epochs", type=int, default=30, help="이 단계에서 비교할 에폭 수 (lr 단계는 30/60/100 을 모두 본다)")
    ap.add_argument("--values", default="", help="이 단계에서 볼 값을 직접 지정 (쉼표)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "tune.json"
    store = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    name, values = STAGES[args.stage]
    if args.values:
        values = [type(DEFAULT[name])(v) for v in args.values.split(",")]
    base = parse_base(args.base)
    max_epochs = max(EPOCH_MARKS) if args.stage == "lr" else args.epochs
    for v in values:
        cfg = dict(base, **{name: v})
        key = f"{key_of(cfg)}|{max_epochs}"
        if key not in store:
            t0 = time.time()
            store[key] = dict(stage=args.stage, cfg=cfg, epochs=args.epochs, result=run_config(cfg, max_epochs),
                              sec=round(time.time() - t0, 1))
            path.write_text(json.dumps(store, indent=2), encoding="utf-8")
        for e, r in store[key]["result"].items():
            if args.stage != "lr" and int(e) != args.epochs:
                continue
            print(f"{name}={v!s:<8} 에폭 {e:>3}: 교차검증 {r['last']:.3f} ± {r['last_std']:.3f} "
                  f"(시드별 {' '.join(f'{a:.3f}' for a in r['per_seed'])}) | 에폭을 골랐다면 {r['best_epoch_picked']:.3f} | "
                  f"검증 손실 {r['val_loss']:.2f} (최저 {r['val_loss_min']:.2f}) | train {r['train_acc']:.3f}", flush=True)
    write_table(store)


if __name__ == "__main__":
    main()
