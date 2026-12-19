"""
u9_speed_test.py  -  영상 속도가 달라지면 예측이 어떻게 되는가 (훈련은 하지 않고, 학습해 둔 모델로 예측만 한다)

질문: "같은 동작을 2배속으로 찍은(또는 재생한) 영상이 들어오면?"

  영상을 2배속으로 만든다는 것은, 같은 fps 에서 프레임을 하나 걸러 하나만 남기는 것과 같다.
  -> 한 프레임 사이에 흐르는 실제 시간이 2배가 되고, 전체 프레임 수는 절반이 된다.

  두 모델은 시간축을 다르게 다룬다.
    디폴트 코드 : 프레임 30개를 그대로 잘라 넣는다 (30프레임 = 학습 때는 1초).
                  2배속이면 30프레임 안에 2초 분량의 움직임이 들어간다. 학습 때 본 적 없는 빠르기다.
                  프레임이 30개보다 적어지면 아예 예측을 못 한다.
    최종 모델   : 영상 전체를 30구간으로 나눠 구간마다 한 프레임씩 뽑는다.
                  "몇 번째 프레임인가"가 아니라 "영상의 몇 % 지점인가"로 뽑으므로 속도가 달라져도 거의 같은 30장이 뽑힌다.

test 영상의 키포인트를 시간축에서 다시 뽑아 속도를 바꾼다 (영상을 다시 만들지는 않는다).

실행:  python scripts/u9_speed_test.py
출력:  results/speed_test.md, results/report/speed_test.png
"""
import sys
from importlib import import_module
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from u_common import load_clip                                              # noqa: E402
from u2_create_dataset import keypoint_path, make_samples                   # noqa: E402
from u6_predict import DEFAULT_RUN, FINAL_RUN, MANIFEST, load_model         # noqa: E402

SPEEDS = [0.5, 1.0, 1.5, 2.0, 3.0]
SEEDS = [42, 43, 44]
plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def change_speed(seq, speed):
    """
    (T, ...) 시퀀스를 speed 배속으로 바꾼다. fps 는 그대로라고 본다.
      새 영상의 k 번째 프레임 = 원래 영상의 (k * speed) 번째 시점
      2.0 -> 프레임을 하나 걸러 하나만 남김 (T/2 프레임),  0.5 -> 프레임 사이를 선형 보간으로 채움 (2T 프레임)
    """
    t = np.arange(0, len(seq) - 1 + 1e-9, speed)
    lo = np.floor(t).astype(int)
    hi = np.minimum(lo + 1, len(seq) - 1)
    w = (t - lo).reshape(-1, *([1] * (seq.ndim - 1)))
    return seq[lo] * (1 - w) + seq[hi] * w


@torch.no_grad()
def predict(m, path, speed):
    """속도를 바꾼 키포인트로 예측. 반환: 예측 클래스 이름, 예측할 수 없으면 None"""
    if m["opt"]["features"] == "given":           # 제공된 p4 방식: 30프레임 윈도우, 간격 15
        p4 = import_module("p4_predict")
        motion = change_speed(p4.load_raw_keypoints(Path(path)), speed)
        try:
            samples = p4.create_sequences(motion)
        except ValueError:                        # 프레임이 30개보다 적다
            return None
    else:                                         # 최종 모델: 학습 때와 같은 함수
        clip = load_clip(path)
        samples = make_samples(change_speed(clip["world"], speed), change_speed(clip["image"], speed), m["opt"])
    X = torch.tensor(np.asarray(samples), dtype=torch.float32)
    if m["mean"] is not None:
        X = (X - m["mean"]) / m["std"]
    prob = torch.softmax(m["model"](X), dim=1).mean(dim=0)
    return m["classes"][int(prob.argmax())]


def main():
    mf = pd.read_csv(MANIFEST)
    test = mf[mf["split"] == "test"]
    rows = []
    for run in (DEFAULT_RUN, FINAL_RUN):
        for seed in SEEDS:
            m = load_model(run, seed)
            test_run = test[test["class"].isin(m["classes"])]
            for speed in SPEEDS:
                for _, r in test_run.iterrows():
                    pred = predict(m, keypoint_path(r), speed)
                    rows.append(dict(run=run, seed=seed, speed=speed, clip=r["clip"], true=r["class"],
                                     pred=pred or "(예측 불가)", ok=pred == r["class"], fail=pred is None))
    df = pd.DataFrame(rows)

    names = {DEFAULT_RUN: "디폴트 코드 (30프레임 윈도우)", FINAL_RUN: "최종 모델 (영상 전체를 30구간으로)"}
    classes = load_model(FINAL_RUN, SEEDS[0])["classes"]
    short = [c.replace("MoveForwardWhileDrilling", "MoveForward").replace("WalkingWithDrill", "WalkWithDrill")
             .replace("UsingTheDrill", "UsingDrill") for c in classes]
    lines = ["영상 속도를 바꿨을 때의 test 정확도 (test 영상 140개 × 시드 3개, 키포인트를 시간축에서 다시 뽑음).",
             "예측 불가 = 프레임이 30개보다 적어 디폴트 코드가 윈도우를 하나도 못 만드는 영상 (오답으로 셈).", "",
             "| 모델 | 속도 | 정확도 (평균 ± 표준편차) | 예측 불가 (140개 중) | 예측한 영상만의 정확도 | recall (" + " / ".join(short) + ") |",
             "|---|---|---|---|---|---|"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for run in (DEFAULT_RUN, FINAL_RUN):
        means, stds = [], []
        for speed in SPEEDS:
            d = df[(df.run == run) & (df.speed == speed)]
            acc = d.groupby("seed")["ok"].mean()
            rec = " / ".join(f"{d[d.true == c]['ok'].mean():.2f}" for c in classes)
            lines.append(f"| {names[run]} | {speed:g}배 | {acc.mean():.3f} ± {acc.std(ddof=0):.3f} | "
                         f"{d['fail'].sum() / len(SEEDS):.0f} | {d[~d.fail]['ok'].mean():.3f} | {rec} |")
            means.append(acc.mean()); stds.append(acc.std(ddof=0))
        ax.errorbar(SPEEDS, means, yerr=stds, marker="o", capsize=3, label=names[run])
    ax.axvline(1.0, color="gray", linestyle=":", linewidth=1)
    ax.set_xticks(SPEEDS); ax.set_xticklabels([f"{s:g}배" for s in SPEEDS])
    ax.set_xlabel("영상 속도 (1배 = 학습 때와 같은 속도)"); ax.set_ylabel("test 영상 정확도"); ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout()
    (ROOT / "results" / "report").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "results" / "report" / "speed_test.png", dpi=150)

    # 2배속에서 디폴트 코드가 무엇으로 틀리는가
    d = df[(df.run == DEFAULT_RUN) & (df.speed == 2.0) & (~df.ok)]
    lines += ["", "디폴트 코드, 2배속에서의 오답 (정답 -> 예측, 시드 3개 합):", ""]
    lines += [f"- {t} -> {p}: {n}" for (t, p), n in d.groupby(["true", "pred"]).size().sort_values(ascending=False).items()]
    (ROOT / "results" / "speed_test.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
