"""
u7_report_figures.py  -  보고서용 표와 그림 (훈련은 하지 않고, 저장된 결과만 읽는다)

"문제 -> 하나만 바꾸기 -> 전후 비교" 를 그림과 표로 만든다. 바꾸기 전후에 어느 클래스가 좋아지고 나빠졌는지를 같이 본다.

  STEPS : 한 번에 하나씩 바꾼 것들. 번호는 UPGRADE_LOG 의 파트 번호와 같다.

출력 (results/report/)
  cm_<번호>_<run>.png   전(base) / 후(run) 혼동행렬을 나란히. 주목한 칸은 빨간 테두리, 값이 달라진 칸은 증감 표시
  steps.md              표: test 정확도, macro F1, 교차검증 정확도, test 오답 수, 클래스별 recall 과 그 변화
  steps.png             test / 교차검증 정확도 그래프
  curves_<run>.png      학습 곡선 전후 (과적합이 어떻게 달라졌는지)

실행:  python scripts/u7_report_figures.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "results"
OUT_DIR = RESULT_DIR / "report"

plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]     # 한글 표시 (Windows 기본 글꼴)
plt.rcParams["axes.unicode_minus"] = False

SHORT = {"Walking": "Walking", "WalkingWithDrill": "WalkWithDrill", "PickUpDrill": "PickUpDrill",
         "UsingTheDrill": "UsingDrill", "MoveForwardWhileDrilling": "MoveForward",
         "WalkArmsDown": "WalkArmsDown", "WalkArmRaised": "WalkArmRaised"}
U, M, W, WD = "UsingTheDrill", "MoveForwardWhileDrilling", "Walking", "WalkingWithDrill"

# 파트(문제)마다 "무엇에서(base) 무엇으로(run) 바꿨는가". 번호는 UPGRADE_LOG 의 파트 번호와 같다.
# (번호, run, base, 바꾼 것 하나, 그림에서 빨간 테두리로 표시할 (정답, 예측) 칸)
STEPS = [
    ("0", "e0_given_mlp", None, "디폴트 코드", [(WD, W), (U, M)]),
    # 파트 1. 시간 처리
    ("1a", "e1a_raw_s15_mlp", "e0_given_mlp", "빠진 프레임 보간", []),
    ("1b", "e1_raw_mlp", "e1a_raw_s15_mlp", "윈도우 간격 15 → 5", []),
    # 파트 2. 전처리
    ("2a", "e2_norm_mlp", "e1_raw_mlp", "정규화 + 관절 17개로 줄이기", [(U, M)]),
    ("2b", "a_norm_all_mlp", "e1_raw_mlp", "정규화만", []),
    ("2c", "a_raw_body_mlp", "e1_raw_mlp", "관절 17개로 줄이기만", [(U, M)]),
    # 파트 4. 좌표에 특징 덧붙이기
    ("4", "f_raw_root_mlp", "e1_raw_mlp", "좌표에 화면 이동 2개 덧붙임", [(U, M)]),
    # 파트 5. 모델 구조
    ("5", "m_raw_lstm", "e1_raw_mlp", "MLP → LSTM", [(U, M)]),
    # 파트 7. 입력 특징
    ("7a", "k_compact_lstm", "m_raw_lstm", "좌표 99개 → 각도·거리 20개", []),
    ("7b", "k_compact_lstm_std", "k_compact_lstm", "표준화 추가", [(U, M)]),
    # 파트 8. 입력 단위
    ("8a", "kc0_compact_lstm_std", "k_compact_lstm_std", "1초 윈도우 → 영상 전체", [(U, M)]),
    ("8b", "kc0_compact_sum_lstm_std", "kc0_compact_lstm_std", "걸음·이동 요약값 2개 추가", [(WD, M), (WD, W)]),
    # 파트 10. 가장 헷갈리는 클래스 쌍
    ("10a", "kc0_compact_sum_swing_lstm_std", "kc0_compact_sum_lstm_std", "팔 흔들림 요약값 2개 추가", [(WD, W)]),
    ("10b", "L_kc0_compact_sum_lstm_std", "kc0_compact_sum_lstm_std", "걷는 두 클래스의 라벨 규칙 변경",
     [("WalkArmRaised", "WalkArmsDown")]),
]
FINAL_RUN = "kc0_compact_sum_lstm_std"


def load(run):
    """(test 결과, 교차검증 결과). 없으면 None."""
    t, c = RESULT_DIR / run / "summary.json", RESULT_DIR / "cv" / f"{run}.json"
    return (json.loads(t.read_text(encoding="utf-8")) if t.exists() else None,
            json.loads(c.read_text(encoding="utf-8")) if c.exists() else None)


def recall(conf):
    conf = np.asarray(conf, dtype=float)
    return conf.diagonal() / np.maximum(conf.sum(1), 1)


# ----------------------------------------------------------------------------
# 혼동행렬 전후
# ----------------------------------------------------------------------------
def draw_cm(ax, conf, names, title, targets=(), before=None):
    conf = np.asarray(conf)
    n = len(names)
    ax.imshow(conf, cmap="Blues", vmin=0, vmax=conf.sum(1).max())
    for i in range(n):
        for j in range(n):
            v = int(conf[i, j])
            text = str(v)
            if before is not None and before[i][j] != v:           # 전과 달라진 칸: 증감을 같이 적는다
                text += f"\n({v - int(before[i][j]):+d})"
            ax.text(j, i, text, ha="center", va="center", fontsize=10,
                    color="white" if v > conf.sum(1).max() * 0.55 else "black")
    for true, pred in targets:                                     # 노린 칸: 빨간 테두리
        if true in names and pred in names:
            i, j = names.index(true), names.index(pred)
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="red", linewidth=2.5))
    labels = [SHORT.get(c, c) for c in names]
    ax.set_xticks(range(n)); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("예측"); ax.set_ylabel("정답")
    ax.set_title(title, fontsize=10)


def cm_pair(no, run, base, change, targets, source="test"):
    key = 0 if source == "test" else 1
    a, b = load(base)[key], load(run)[key]
    if a is None or b is None:
        return None

    def acc(s):
        st = s["test_clip_acc"] if source == "test" else s["cv_val_clip_acc"]
        return f"{st['mean']:.3f} ± {st['std']:.3f}"

    same_labels = a["class_names"] == b["class_names"]
    where = "test 영상 140개 × 시드 3개" if source == "test" else "교차검증 검증 영상 350개"
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.9))
    draw_cm(ax[0], a["confusion_sum"], a["class_names"], f"전: {base}\n정확도 {acc(a)}",
            targets if same_labels else [(WD, W)])
    draw_cm(ax[1], b["confusion_sum"], b["class_names"], f"후: {run}\n정확도 {acc(b)}",
            targets, before=a["confusion_sum"] if same_labels else None)
    head = change if no == "전체" else f"{no}. {change}"
    note = ", 빨간 칸 = 주목한 칸" if targets else ""
    fig.suptitle(f"{head}   ({where}{note})", fontsize=11)
    fig.tight_layout()
    tag = "all" if no == "전체" else no                       # 파일 이름은 영문·숫자만
    path = OUT_DIR / f"cm_{tag}_{run}{'' if source == 'test' else '_cv'}.png"
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


def cm_single(run, title, targets, name):
    s = load(run)[0]
    fig, ax = plt.subplots(figsize=(5.6, 4.9))
    st = s["test_clip_acc"]
    draw_cm(ax, s["confusion_sum"], s["class_names"],
            f"{title}\n정확도 {st['mean']:.3f} ± {st['std']:.3f} (test 140개 × 시드 3개)", targets)
    fig.tight_layout(); fig.savefig(OUT_DIR / name, dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------
# 단계별 표와 그래프
# ----------------------------------------------------------------------------
def steps_table():
    lines = ["바꾼 것별 결과. test = 학습에 쓰지 않은 영상 140개 × 시드 3개, 교차검증 = test 를 뺀 그룹 10개를 5묶음으로.",
             "오답 수는 시드 3개 합 (420개 중). recall 의 괄호는 바꾸기 전(base) 대비 변화.", "",
             "| 번호 | 바꾼 것 하나 | 실행 이름 | 전(base) | test 정확도 | macro F1 | 교차검증 정확도 | test 오답 수 | "
             "클래스별 recall (Walking / WalkWithDrill / PickUp / Using / MoveForward) |",
             "|---|---|---|---|---|---|---|---|---|"]
    points = []
    for no, run, base, change, _ in STEPS:
        t, c = load(run)
        if t is None:
            lines.append(f"| {no} | {change} | `{run}` | - | (아직 없음) | | | | |")
            continue
        r = recall(t["confusion_sum"])
        bt = load(base)[0] if base else None
        if bt is not None and bt["class_names"] == t["class_names"]:
            rb = recall(bt["confusion_sum"])
            rec = " / ".join(f"{x:.2f} ({x - y:+.2f})" for x, y in zip(r, rb))
        else:
            rec = " / ".join(f"{x:.2f}" for x in r)
        ta = t["test_clip_acc"]
        cv = f"{c['cv_val_clip_acc']['mean']:.3f} ± {c['cv_val_clip_acc']['std']:.3f}" if c else "-"
        conf = np.asarray(t["confusion_sum"])
        wrong = int(conf.sum() - conf.trace())
        lines.append(f"| {no} | {change} | `{run}` | {('`' + base + '`') if base else '-'} | "
                     f"{ta['mean']:.3f} ± {ta['std']:.3f} | {t['test_macro_f1']['mean']:.3f} | {cv} | {wrong} | {rec} |")
        points.append((no, ta["mean"], ta["std"], c["cv_val_clip_acc"]["mean"] if c else np.nan,
                       c["cv_val_clip_acc"]["std"] if c else np.nan))
    (OUT_DIR / "steps.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    x = np.arange(len(points))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.errorbar(x - 0.06, [p[1] for p in points], yerr=[p[2] for p in points], marker="o", capsize=3,
                label="test 영상 정확도 (시드 3개)")
    ax.errorbar(x + 0.06, [p[3] for p in points], yerr=[p[4] for p in points], marker="s", capsize=3,
                label="교차검증 영상 정확도 (5묶음)")
    ax.axhline(points[0][1], color="gray", linestyle=":", linewidth=1)
    ax.set_xticks(x); ax.set_xticklabels([p[0] for p in points])
    ax.set_xlabel("바꾼 것의 번호 (0 = 디폴트 코드, UPGRADE_LOG 의 파트 번호)"); ax.set_ylabel("정확도"); ax.set_ylim(0.75, 1.0)
    ax.legend(loc="lower right", fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT_DIR / "steps.png", dpi=150); plt.close(fig)
    return lines


def curves_pair(run_a, run_b, name):
    """시드 42 의 학습 곡선(손실)을 나란히: train 은 내려가는데 val 이 다시 올라가면 과적합."""
    a, b = load(run_a)[0], load(run_b)[0]
    if a is None or b is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for x, s, run in zip(ax, (a, b), (run_a, run_b)):
        h = s["per_seed"][0]["history"]
        ep = range(1, len(h["train_loss"]) + 1)
        x.plot(ep, h["train_loss"], label="train 손실")
        x.plot(ep, h["val_loss"], label="val 손실")
        best = s["per_seed"][0]["best_epoch"]
        x.axvline(best, color="gray", linestyle=":", linewidth=1)
        x.set_title(f"{run}  (저장한 에폭 {best})", fontsize=10)
        x.set_xlabel("epoch"); x.legend(fontsize=9); x.grid(alpha=0.3)
    ax[0].set_ylabel("손실")
    fig.tight_layout(); fig.savefig(OUT_DIR / name, dpi=150); plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    made = []
    for no, run, base, change, targets in STEPS:
        if base is None:
            if load(run)[0] is not None:
                cm_single(run, "0. 디폴트 코드 (빨간 칸 = 오답이 몰린 두 칸)", targets, f"cm_{no}_{run}.png")
                made.append(f"cm_{no}_{run}.png")
            continue
        for source in ("test", "cv"):
            p = cm_pair(no, run, base, change, targets, source)
            if p:
                made.append(p.name)
    # 처음과 끝을 한 장으로
    for source in ("test", "cv"):
        p = cm_pair("전체", FINAL_RUN, "e0_given_mlp", "디폴트 코드 → 최종 모델", [(U, M), (WD, W)], source)
        if p:
            made.append(p.name)
    lines = steps_table()
    curves_pair("e0_given_mlp", FINAL_RUN, "curves_default_vs_final.png")
    curves_pair(FINAL_RUN, "L_kc0_compact_sum_lstm_std", "curves_final_vs_relabel.png")
    print("\n".join(lines[3:]))
    print(f"\n그림 {len(made)}개 + steps.md, steps.png, curves_*.png -> {OUT_DIR}")


if __name__ == "__main__":
    main()
