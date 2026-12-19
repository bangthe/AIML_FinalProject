"""
u12_two_stage.py  -  뼈대 모델(LSTM)과 손 조각 CNN 을 2단계로 합친 예측을 평가한다 (UPGRADE_LOG 파트 11)

  1단계: 지금의 최종 모델(키포인트 -> LSTM)이 5개 동작 중 하나를 고른다.              <- 다시 학습하지 않는다
  2단계: 1단계의 답이 "걷는 두 클래스(Walking, WalkingWithDrill) 중 하나"일 때만 두 판단을 평균 낸다.
           a = LSTM 이 본 "드릴을 들고 걷는 쪽일 확률"  = P(WalkingWithDrill) / (P(Walking) + P(WalkingWithDrill))
           b = 손 조각 CNN 이 낸 "들고 있을 확률"의 영상 평균
           (a + b) / 2 가 0.5 이상이면 WalkingWithDrill, 아니면 Walking
         LSTM 이 확신하는 영상(드릴을 들어 올려 든 경우, a 가 1 에 가까움)은 그대로 두고, 애매한 영상에서 CNN 이 정하게 된다.
         (비교용으로 b 만 보고 정하는 방식 "replace" 도 같이 계산한다. 교차검증에서 평균 방식이 더 좋았다)

왜 이렇게 나누는가
  - 걷는지, 집는지, 드릴질을 하는지는 뼈대로 잘 구분된다.          -> 뼈대 모델에게 맡긴다
  - 걸을 때 드릴을 들었는지는 뼈대에 없고 영상에만 있다.            -> 손 조각 CNN 에게 맡긴다
  - CNN 의 값을 LSTM 입력에 섞어 넣으면(early fusion) CNN 이 배우지 않은 클래스에서 낸 값 때문에
    다른 클래스가 새로 틀렸다. 2단계에서는 걷는 두 클래스 말고는 건드리지 않는다.

평가는 다른 실험과 같은 방식: test 영상 140개 x 시드 3개, 그룹 교차검증 5묶음(검증 영상 350개).
CNN 의 값은 항상 그 영상의 그룹을 보지 않은 CNN 이 낸 것이다 (u11).

실행:  python scripts/u12_two_stage.py
출력:  results/hand/two_stage.md, results/hand/two_stage.json, results/report/cm_11_two_stage.png
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from u2_create_dataset import keypoint_path                           # noqa: E402
from u6_predict import CKPT_DIR, FINAL_RUN, MANIFEST, load_model, predict   # noqa: E402
from u11_hand_cnn import CV_FOLDS, fuse                               # noqa: E402

SEEDS = [42, 43, 44]
WALK, CARRY = "Walking", "WalkingWithDrill"
THRESHOLD = 0.5
OUT_DIR = ROOT / "results" / "hand"


def hand_value(clip, hand_dir):
    """영상 하나의 '들고 있을 확률': 프레임마다 두 손 중 큰 쪽, 그것의 영상 평균."""
    return float(np.load(ROOT / "data" / hand_dir / f"{clip}.npy").max(axis=1).mean())


def second_stage(prob, classes, clip, hand_dir, mode="avg"):
    """
    2단계. prob: 1단계 LSTM 의 클래스별 확률.  반환: 최종 예측 클래스 이름
    1단계의 답이 걷는 두 클래스일 때만 손 조각 값과 합쳐 다시 정한다. 다른 클래스는 건드리지 않는다.
    """
    pred = classes[int(np.argmax(prob))]
    if pred not in (WALK, CARRY):
        return pred
    b = hand_value(clip, hand_dir)               # CNN 의 판단 (손 주변 영상)
    if mode == "avg":                            # LSTM 의 판단과 평균 (u6 의 예측과 같은 함수)
        return classes[int(np.argmax(fuse(prob, classes, b)))]
    return CARRY if b >= THRESHOLD else WALK     # 비교용: CNN 값만으로 결정


def first_stage(run, seed, rows):
    """
    저장해 둔 LSTM 으로 rows(manifest 의 행들)의 영상을 예측한다. 반환: [(clip, 정답, 클래스별 확률), ...]
    입력은 u6 의 predict 가 키포인트에서 바로 만든다(학습 때와 같은 함수). 만들어 둔 데이터셋 파일이 없어도 된다.
    """
    m = load_model(run, seed)
    return [(r["clip"], r["class"], predict(m, keypoint_path(r), hand=False)[0]) for _, r in rows.iterrows()], m["classes"]


def confusion(rows, classes, col):
    idx = {c: i for i, c in enumerate(classes)}
    conf = np.zeros((len(classes), len(classes)), int)
    for r in rows:
        conf[idx[r["true"]], idx[r[col]]] += 1
    return conf


def main():
    mf = pd.read_csv(MANIFEST)
    mf = mf[mf["class"].isin(load_model(FINAL_RUN, SEEDS[0])["classes"])]
    missing = [k for k in range(len(CV_FOLDS)) if not (CKPT_DIR / "cv" / f"{FINAL_RUN}_k{k}_s42_best.pth").exists()]
    if missing:
        sys.exit("교차검증으로 학습한 뼈대 모델이 없습니다 (저장소에는 올리지 않음). 먼저 실행하세요:\n"
                 f"  python scripts/u4_run_experiments.py --only {FINAL_RUN} --cv --redo")
    methods = {"lstm": "뼈대 LSTM 만 (지금까지의 최종 모델)",
               "two_walk": "2단계, 평균: + 손 조각 CNN (걷는 두 클래스로 학습) ← 채택",
               "rep_walk": "2단계, CNN 값만으로 결정: 같은 CNN",
               "two_all": "2단계, 평균: + 손 조각 CNN (4개 클래스로 학습)",
               "rep_all": "2단계, CNN 값만으로 결정: 4개 클래스로 학습한 CNN"}
    hand_dirs = {"two_walk": ("hand_prob", "avg"), "rep_walk": ("hand_prob", "replace"),
                 "two_all": ("hand_prob_all", "avg"), "rep_all": ("hand_prob_all", "replace")}
    hand_dirs = {k: v for k, v in hand_dirs.items() if (ROOT / "data" / v[0]).exists()}

    # test: 시드 3개의 모델 x test 영상.  교차검증: 묶음 k 를 빼고 학습한 모델 x 그 묶음의 영상
    parts = {"test": [(FINAL_RUN, s, mf[mf["split"] == "test"]) for s in SEEDS],
             "cv": [(f"cv/{FINAL_RUN}_k{k}", 42, mf[(mf["split"] != "test") & mf["group"].isin(g)])
                    for k, g in enumerate(CV_FOLDS)]}
    result, rows_all = {}, {}
    for part, runs in parts.items():
        accs = {m: [] for m in ["lstm"] + list(hand_dirs)}
        rows = []
        for run, seed, rows_in in runs:
            preds, classes = first_stage(run, seed, rows_in)
            one = [dict(part=part, run=run, seed=seed, clip=c, true=t, lstm=classes[int(np.argmax(p))],
                        **{m: second_stage(p, classes, c, hd, mode) for m, (hd, mode) in hand_dirs.items()})
                   for c, t, p in preds]
            for m in accs:
                accs[m].append(float(np.mean([r[m] == r["true"] for r in one])))
            rows += one
        rows_all[part] = rows
        result[part] = {m: dict(mean=float(np.mean(a)), std=float(np.std(a)), each=a,
                                confusion=confusion(rows, classes, m).tolist()) for m, a in accs.items()}
    result["class_names"] = classes

    short = [c.replace("MoveForwardWhileDrilling", "MoveForward").replace("WalkingWithDrill", "WalkWithDrill")
             .replace("UsingTheDrill", "UsingDrill") for c in classes]
    lines = ["뼈대 LSTM 과 손 조각 CNN 을 2단계로 합친 예측. test = 영상 140개 x 시드 3개, 교차검증 = 5묶음(검증 영상 350개).", "",
             "| 방법 | test 정확도 | 교차검증 | test 오답 수 (3시드 합) | WalkWithDrill→Walking (test / 교차검증) | Walking→WalkWithDrill (test / 교차검증) | test recall (" + " / ".join(short) + ") |",
             "|---|---|---|---|---|---|---|"]
    i, j = classes.index(WALK), classes.index(CARRY)
    for m in result["test"]:
        t, c = result["test"][m], result["cv"][m]
        ct, cc = np.array(t["confusion"]), np.array(c["confusion"])
        lines.append(f"| {methods[m]} | {t['mean']:.3f} ± {t['std']:.3f} | {c['mean']:.3f} ± {c['std']:.3f} | "
                     f"{ct.sum() - ct.trace()} | {ct[j, i]} / {cc[j, i]} | {ct[i, j]} / {cc[i, j]} | "
                     + " / ".join(f"{v:.2f}" for v in ct.diagonal() / ct.sum(axis=1)) + " |")
    lines += ["", "시드별 test: " + ", ".join(f"{m} {[round(a, 3) for a in result['test'][m]['each']]}" for m in ("lstm", "two_walk") if m in result["test"]),
              "묶음별 교차검증: " + ", ".join(f"{m} {[round(a, 2) for a in result['cv'][m]['each']]}" for m in ("lstm", "two_walk") if m in result["cv"])]
    if "two_walk" in hand_dirs:
        df = pd.DataFrame(rows_all["test"] + rows_all["cv"])
        left = df[(df["two_walk"] != df["true"])].groupby(["part", "true", "two_walk", "clip"]).size().reset_index(name="n")
        lines += ["", "채택한 2단계 방식에서 남은 오답 (n = 틀린 횟수. test 는 시드 3개 중):", ""]
        lines += [f"- [{r['part']}] {r['clip']}: {r['true']} -> {r['two_walk']} ({r['n']})" for _, r in left.iterrows()]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "two_stage.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT_DIR / "two_stage.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n".join(lines))

    # ---------------- 그림: 2단계 전후의 혼동행렬 (test 3시드 합, 교차검증) ----------------
    if "two_walk" not in hand_dirs:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for r, part in enumerate(("test", "cv")):
        for c, m in enumerate(("lstm", "two_walk")):
            ax, conf = axes[r, c], np.array(result[part][m]["confusion"])
            ax.imshow(conf, cmap="Blues")
            for a in range(len(classes)):
                for b in range(len(classes)):
                    ax.text(b, a, conf[a, b], ha="center", va="center", fontsize=10,
                            color="white" if conf[a, b] > conf.max() / 2 else "black")
            ax.set_xticks(range(len(classes)))
            ax.set_xticklabels(short, rotation=30, ha="right", fontsize=8)
            ax.set_yticks(range(len(classes)))
            ax.set_yticklabels(short, fontsize=8)
            where = "test (시드 3개 합)" if part == "test" else "교차검증 (검증 영상 350개)"
            ax.set_title(f"{'뼈대 LSTM 만' if m == 'lstm' else '2단계: LSTM + 손 조각 CNN'}\n{where}  정확도 {result[part][m]['mean']:.3f}", fontsize=10)
            ax.set_ylabel("정답")
            ax.set_xlabel("예측")
    fig.tight_layout()
    (ROOT / "results" / "report").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "results" / "report" / "cm_11_two_stage.png", dpi=150)


if __name__ == "__main__":
    main()
