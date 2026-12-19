"""
u3_train.py  -  학습 + 평가 (p3의 업그레이드 버전)

  --model mlp   : 제공된 ActionMLP (p3_train_mlp.py 에서 그대로 불러옴)
  --model cnn   : 1D-CNN
  --model rnn / lstm / gru : 순환 모델

기본 설정은 제공된 p3와 같다 (Adam, lr 0.001, batch 16, 30 에폭).
실험할 때 한 번에 하나만 바꾸려고 옵션으로 빼 두었다.

p3와 다른 점
  - 클래스 수를 데이터에서 읽는다 (p3는 3으로 고정)
  - 매 에폭 체크포인트 저장, 다시 실행하면 이어서 학습
  - 검증 정확도가 가장 높은 에폭의 모델로, 학습에 쓰지 않은 테스트 영상을 평가
  - 윈도우 단위 / 영상 단위 정확도, 혼동행렬, precision·recall·F1 (sklearn, 14주차 수업 내용)
  - 시드를 여러 개 돌려 평균과 표준편차로 비교 (--seeds 42 43 44)
  - 틀린 테스트 영상 목록(errors.csv)을 남겨 실패 분석에 쓴다

실행 예:
  python scripts/u3_train.py --data e0_given --model mlp
  python scripts/u3_train.py --data e3_full --model lstm --standardize 1 --seeds 42 43 44
"""
import argparse
import json
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from u_common import build_model  # noqa: E402

DATA_DIR = ROOT / "data" / "dataset_hri30"
CKPT_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"


# ----------------------------------------------------------------------------
# 평가
# ----------------------------------------------------------------------------
@torch.no_grad()
def predict_proba(model, X, device, batch=256):
    model.eval()
    out = [torch.softmax(model(X[i:i + batch].to(device)), dim=1).cpu()
           for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()


def evaluate(model, X, y, clip, class_names, device):
    """
    윈도우 단위 정확도와 영상 단위 정확도.
    영상 단위 = 한 영상에서 나온 윈도우들의 확률을 평균 내서 가장 높은 클래스 (제공된 p4와 같은 방식)
    """
    prob = predict_proba(model, X, device)
    y = y.numpy()
    window_acc = float((prob.argmax(1) == y).mean())

    clip_ids = np.unique(clip)
    c_true = np.array([y[clip == c][0] for c in clip_ids])
    c_prob = np.array([prob[clip == c].mean(0) for c in clip_ids])
    c_pred = c_prob.argmax(1)

    idx = list(range(len(class_names)))
    report = classification_report(c_true, c_pred, labels=idx, target_names=class_names,
                                   output_dict=True, zero_division=0)
    return dict(
        window_acc=window_acc,
        clip_acc=float((c_pred == c_true).mean()),
        macro_f1=float(report["macro avg"]["f1-score"]),
        n_clips=int(len(clip_ids)),
        confusion=confusion_matrix(c_true, c_pred, labels=idx).tolist(),   # 행: 정답, 열: 예측
        per_class={c: {k: round(float(v), 4) for k, v in report[c].items()} for c in class_names},
    ), dict(clip_ids=clip_ids, true=c_true, pred=c_pred, conf=c_prob.max(1))


# ----------------------------------------------------------------------------
# 그림
# ----------------------------------------------------------------------------
def save_figures(history, test, class_names, out_dir, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    ep = range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, key in zip(ax, ("loss", "acc")):
        a.plot(ep, history[f"train_{key}"], label="train")
        a.plot(ep, history[f"val_{key}"], label="val")
        a.set_xlabel("epoch"); a.set_ylabel(key); a.legend(); a.set_title(f"{title} - {key}")
    fig.tight_layout(); fig.savefig(out_dir / "curves.png", dpi=130); plt.close(fig)

    n = len(class_names)
    fig, ax = plt.subplots(figsize=(1.2 * n + 3, 1.0 * n + 2.5))
    ConfusionMatrixDisplay(np.array(test["confusion"]), display_labels=class_names).plot(
        ax=ax, cmap="Blues", colorbar=False, xticks_rotation=35)
    ax.set_title(f"{title} - test videos (acc {test['clip_acc']:.3f})")
    fig.tight_layout(); fig.savefig(out_dir / "confusion_test.png", dpi=130); plt.close(fig)


def write_comparison():
    """results/*/summary.json 을 모아 비교표(results/comparison.md)를 다시 쓴다."""
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in RESULT_DIR.glob("*/summary.json")]
    rows.sort(key=lambda m: m["run"])
    lines = ["| run | data | model | input | params | seeds | train acc | val acc | "
             "test window acc | test video acc | test macro F1 | test videos |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def ms(m, key):
        s = m[key]
        return f"{s['mean']:.3f} ± {s['std']:.3f}" if m["n_seeds"] > 1 else f"{s['mean']:.3f}"

    for m in rows:
        lines.append(f"| {m['run']} | {m['data']} | {m['model']} | {m['input_shape']} | {m['n_params']:,} | "
                     f"{m['n_seeds']} | {ms(m, 'train_acc')} | {ms(m, 'val_acc')} | {ms(m, 'test_window_acc')} | "
                     f"{ms(m, 'test_clip_acc')} | {ms(m, 'test_macro_f1')} | {m['test_coverage']} |")
    (RESULT_DIR / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------
# 시드 하나 학습
# ----------------------------------------------------------------------------
def train_one_seed(args, seed, run, d, class_names, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_classes = len(class_names)

    X = {s: torch.tensor(d[f"X_{s}"], dtype=torch.float32) for s in ("train", "val", "test")}
    y = {s: torch.tensor(d[f"y_{s}"], dtype=torch.long) for s in ("train", "val", "test")}
    clip = {s: d[f"clip_{s}"] for s in ("train", "val", "test")}
    seq_len, n_feat = X["train"].shape[1], X["train"].shape[2]

    mean = std = None
    if args.standardize:
        # 표준화: 특징마다 크기가 달라서(좌표, 각도, 속도) 학습 데이터 기준 평균 0, 표준편차 1로 맞춘다.
        # 평균/표준편차는 학습 데이터에서만 구한다 (val/test 정보를 미리 보면 안 되므로).
        mean = X["train"].mean((0, 1), keepdim=True)
        std = X["train"].std((0, 1), keepdim=True) + 1e-6
        X = {s: (X[s] - mean) / std for s in X}

    if args.model == "mlp":
        ActionMLP = import_module("p3_train_mlp").ActionMLP      # 제공된 모델 그대로
        model = ActionMLP(input_size=seq_len * n_feat, num_classes=n_classes)
    else:
        model = build_model(args.model, seq_len, n_feat, n_classes, dropout=args.dropout, hidden=args.hidden)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())

    criterion = nn.CrossEntropyLoss()
    # adam: 디폴트 코드와 같음.  adamw: weight decay 를 기울기에 섞지 않고 가중치에 직접 적용 (UPGRADE_LOG 파트 13)
    opt_class = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
    optimizer = opt_class(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loader = DataLoader(TensorDataset(X["train"], y["train"]), batch_size=args.batch, shuffle=True)

    ckpt_dir = CKPT_DIR / args.subdir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path = ckpt_dir / f"{run}_s{seed}_last.pth"
    best_path = ckpt_dir / f"{run}_s{seed}_best.pth"
    history = dict(train_loss=[], train_acc=[], val_loss=[], val_acc=[])
    best_val, start_epoch = -1.0, 0

    # ---- 이어하기: 마지막 체크포인트가 있으면 거기서부터 ----
    if last_path.exists() and not args.fresh:
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        history, best_val, start_epoch = ck["history"], ck["best_val"], ck["epoch"]
        print(f"  체크포인트에서 이어서 시작 ({start_epoch} 에폭까지 완료)")

    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_loss, correct = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)                 # 순전파
            loss = criterion(logits, yb)       # 손실
            loss.backward()                    # 역전파
            optimizer.step()                   # 가중치 갱신
            total_loss += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()

        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(X["val"][i:i + 256].to(device)).cpu()
                                for i in range(0, len(X["val"]), 256)])
            val_loss = criterion(logits, y["val"]).item()
            val_acc = (logits.argmax(1) == y["val"]).float().mean().item()

        history["train_loss"].append(total_loss / len(y["train"]))
        history["train_acc"].append(correct / len(y["train"]))
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch + 1 == args.epochs:
            print(f"  Epoch {epoch + 1:02d}/{args.epochs} | Train Loss: {history['train_loss'][-1]:.4f} | "
                  f"Train Acc: {history['train_acc'][-1]:.3f} | Val Loss: {val_loss:.4f} | "
                  f"Val Acc: {val_acc:.3f}", flush=True)

        meta = dict(model_name=args.model, seq_len=seq_len, n_features=n_feat, class_names=class_names,
                    mean=mean, std=std, data_name=args.data, dropout=args.dropout, hidden=args.hidden,
                    data_config=args.data_config)      # 예측할 때 같은 입력을 만들려면 데이터셋 옵션이 필요하다
        if val_acc > best_val:
            best_val = val_acc
            torch.save(dict(model=model.state_dict(), epoch=epoch + 1, **meta), best_path)
        # 매 에폭 저장 -> 중간에 끊겨도 여기서부터 다시
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), history=history,
                        best_val=best_val, epoch=epoch + 1, **meta), last_path)
    train_time = time.time() - t0

    # 마지막 에폭 모델의 검증 성능도 남긴다 (과적합이 심하면 최고 에폭과 차이가 크다)
    val_last, _ = evaluate(model, X["val"], y["val"], clip["val"], class_names, device)

    # ---- 검증 정확도가 가장 좋았던 모델로 테스트 ----
    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    val, _ = evaluate(model, X["val"], y["val"], clip["val"], class_names, device)
    test, detail = evaluate(model, X["test"], y["test"], clip["test"], class_names, device)

    return dict(seed=seed, n_params=n_params, input_shape=f"{seq_len}x{n_feat}",
                best_epoch=best["epoch"], best_val_acc=best_val,
                train_acc_at_best=history["train_acc"][best["epoch"] - 1],
                final_train_acc=history["train_acc"][-1],
                train_time_sec=round(train_time, 1), val=val, val_last_clip_acc=val_last["clip_acc"],
                test=test, history=history), detail


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["mlp", "cnn", "rnn", "lstm", "gru"])
    ap.add_argument("--data", required=True, help="u2 로 만든 데이터셋 이름(tag)")
    ap.add_argument("--run", default="", help="결과 폴더 이름 (기본: <data>_<model>)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--optimizer", default="adam", choices=["adam", "adamw"])
    ap.add_argument("--hidden", type=int, default=64, help="순환 모델의 은닉 크기")
    ap.add_argument("--standardize", type=int, default=0, help="입력 표준화 (0/1)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--subdir", default="", help="결과를 results/<subdir>/ 아래에 둔다 (교차검증용, 비교표에는 안 넣음)")
    ap.add_argument("--fresh", action="store_true", help="저장된 체크포인트를 무시하고 처음부터")
    args = ap.parse_args()

    run = args.run or f"{args.data}_{args.model}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = np.load(DATA_DIR / f"{args.data}.npz")
    config = json.loads((DATA_DIR / f"{args.data}_config.json").read_text(encoding="utf-8"))
    class_names = config["class_names"]
    args.data_config = config                      # 체크포인트에 같이 저장한다
    out_dir = RESULT_DIR / args.subdir / run
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{run}] device={device}, 학습 윈도우 {d['X_train'].shape}, 클래스 {len(class_names)}개")

    results = []
    for i, seed in enumerate(args.seeds):
        print(f" seed {seed}")
        r, detail = train_one_seed(args, seed, run, d, class_names, device)
        results.append(r)
        print(f"  -> 최고 val {r['best_val_acc']:.3f} (에폭 {r['best_epoch']}), "
              f"test 윈도우 {r['test']['window_acc']:.3f}, test 영상 {r['test']['clip_acc']:.3f}")
        if i == 0:                             # 그림과 오답 목록은 첫 번째 시드 기준
            save_figures(r["history"], r["test"], class_names, out_dir, run)
            mf = pd.read_csv(ROOT / "data" / "hri30_manifest.csv")
            err = pd.DataFrame(dict(
                clip=mf.loc[detail["clip_ids"], "clip"].values,
                true=[class_names[k] for k in detail["true"]],
                pred=[class_names[k] for k in detail["pred"]],
                confidence=np.round(detail["conf"], 3)))
            err["correct"] = err["true"] == err["pred"]
            err.to_csv(out_dir / "test_predictions.csv", index=False)
            err[~err["correct"]].to_csv(out_dir / "errors.csv", index=False)

    def stat(values):
        return dict(mean=float(np.mean(values)), std=float(np.std(values)), values=[float(v) for v in values])

    n_test_total = config["n_clips_total"].get("test", 0)
    summary = dict(
        run=run, data=args.data, model=args.model, features=config["features"],
        input_shape=results[0]["input_shape"], n_params=results[0]["n_params"],
        n_seeds=len(results), seeds=args.seeds,
        hyper=dict(epochs=args.epochs, batch=args.batch, lr=args.lr, dropout=args.dropout, hidden=args.hidden, optimizer=args.optimizer,
                   weight_decay=args.weight_decay, standardize=args.standardize),
        train_acc=stat([r["train_acc_at_best"] for r in results]),
        val_acc=stat([r["best_val_acc"] for r in results]),
        test_window_acc=stat([r["test"]["window_acc"] for r in results]),
        test_clip_acc=stat([r["test"]["clip_acc"] for r in results]),
        test_macro_f1=stat([r["test"]["macro_f1"] for r in results]),
        test_coverage=f"{results[0]['test']['n_clips']}/{n_test_total}",
        class_names=class_names,
        confusion_sum=np.sum([r["test"]["confusion"] for r in results], axis=0).tolist(),
        per_seed=results,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not args.subdir:
        write_comparison()
    s = summary
    print(f"[{run}] train {s['train_acc']['mean']:.3f} | val {s['val_acc']['mean']:.3f} | "
          f"test 윈도우 {s['test_window_acc']['mean']:.3f} | test 영상 {s['test_clip_acc']['mean']:.3f} "
          f"± {s['test_clip_acc']['std']:.3f} | F1 {s['test_macro_f1']['mean']:.3f} | 영상 {s['test_coverage']}")


if __name__ == "__main__":
    main()
