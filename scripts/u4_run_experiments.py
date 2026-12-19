"""
u4_run_experiments.py  -  실험 목록을 한곳에 적어 두고 순서대로 실행한다 (재현용)

실험 하나 = (데이터셋 만드는 옵션, 학습 옵션).
이미 끝난 실험은 건너뛴다 -> 중간에 끊겨도 다시 실행하면 이어서.

두 가지 방식으로 돌릴 수 있다
  기본   : manifest 의 분할(train g05~12 / val g13~14 / test g01~04)로 시드 3개 학습하고 test 를 본다
           -> results/<run>/summary.json, results/comparison.md
  --cv   : 그룹 교차검증. test 를 뺀 그룹 10개를 2개씩 5묶음으로 나누고,
           한 묶음씩 번갈아 검증에 쓰면서 5번 학습해 검증 영상 정확도의 평균을 낸다 (test 는 보지 않는다)
           -> results/cv/<run>.json, results/cv_comparison.md
           무엇을 고를지(입력, 모델, 설정)는 이 점수로 정한다.

실행 예:
  python scripts/u4_run_experiments.py --list
  python scripts/u4_run_experiments.py --only "m_*" --cv
  python scripts/u4_run_experiments.py --only "m_raw_gru"
"""
import argparse
import fnmatch
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset_hri30"
RESULT_DIR = ROOT / "results"
SEEDS = ["42", "43", "44"]
CV_FOLDS = [(5, 6), (7, 8), (9, 10), (11, 12), (13, 14)]      # 검증에 쓸 그룹 묶음
CV_SEED = "42"

# 데이터셋 이름 -> u2 옵션
CLIP = "--sampling resample --jitter 9"          # 영상 전체를 30프레임으로 + 뽑는 위치 지터 9개
DATA = {
    "e0_given": "--features given",
    "e1_raw": "--features raw",
    "e2_norm": "--features norm",
    "e3_full": "--features full",
    "a_raw_body": "--features raw --joints body",
    "a_norm_all": "--features norm --joints all",
    "s1_raw_clip": "--features raw --sampling resample",
    "s2_raw_clip_j9": f"--features raw {CLIP}",
    "f_raw_root": "--features raw --extra root",
    "f_raw_ang": "--features raw --extra ang",
    "f_raw_vel": "--features raw --extra vel",
    "fc_raw_root": f"--features raw --extra root {CLIP}",
    "fc_raw_ang": f"--features raw --extra ang {CLIP}",
    "fc_raw_vel": f"--features raw --extra vel {CLIP}",
    "k_compact": "--features compact",
    "k_compact_mir": "--features compact --mirror 1",
    "e1_raw_mir": "--features raw --mirror 1",
    "kc_compact": f"--features compact {CLIP}",
    "k_compact_noroot": "--features compact --no_root",
    "k_compact_sum": "--features compact --extra sum",
    "kc_compact_sum": f"--features compact --extra sum {CLIP}",
    "kc0_compact_sum": "--features compact --extra sum --sampling resample",
    "L_kc_compact_sum": f"--features compact --extra sum {CLIP} --relabel carry",
    "L_e1_raw": "--features raw --relabel carry",
    "c8_raw": "--features raw --classes all",
    "c8_kc_compact_sum": f"--features compact --extra sum {CLIP} --classes all",
    # ---- 한 번에 하나씩 바꾸는 줄기를 만들려고 추가한 것 (위치 증강 없는 영상 전체 입력) ----
    "e1a_raw_s15": "--features raw --stride 15",                      # 빠진 프레임 보간만 (간격은 디폴트 15)
    "kc0_compact": "--features compact --sampling resample",
    "L_kc0_compact_sum": "--features compact --extra sum --sampling resample --relabel carry",
    "kc0_compact_sum_swing": "--features compact --extra sum,swing --sampling resample",   # + 팔 흔들림 2개
    # + 손에 물체를 들었는가 1개 (손 조각 CNN, 파트 11).  w: 걷는 두 클래스만으로 학습한 CNN, 4: 들고 있음/아님 4개 클래스로 학습한 CNN
    "kc0_compact_sum_hand": "--features compact --extra sum,hand --sampling resample --hand_dir hand_prob",
    "kc0_compact_sum_hand4": "--features compact --extra sum,hand --sampling resample --hand_dir hand_prob_all",
    "kc0_compact_sum_handm": "--features compact --extra sum,handmean --sampling resample --hand_dir hand_prob",   # 영상 평균 1개
    "kc0_compact_sum_hand4m": "--features compact --extra sum,handmean --sampling resample --hand_dir hand_prob_all",
}

# (run 이름, 데이터셋 이름, u3 옵션)
EXPERIMENTS = [
    # ---- 0. 제공 코드 그대로 / 시간 처리만 고침 ----
    ("e0_given_mlp", "e0_given", "--model mlp"),
    ("e1_raw_mlp", "e1_raw", "--model mlp"),

    # ---- 처음 시도: 전처리를 한꺼번에 / 무엇이 원인인지 분리 ----
    ("e2_norm_mlp", "e2_norm", "--model mlp"),
    ("e3_full_mlp", "e3_full", "--model mlp"),
    ("a_raw_body_mlp", "a_raw_body", "--model mlp"),
    ("a_norm_all_mlp", "a_norm_all", "--model mlp"),

    # ---- 1. 모델에 넣는 단위: 1초 윈도우 vs 영상 전체 ----
    ("s1_raw_clip_mlp", "s1_raw_clip", "--model mlp"),
    ("s2_raw_clip_j9_mlp", "s2_raw_clip_j9", "--model mlp"),

    # ---- 2. 원본 좌표에 특징을 하나씩 더해 보기 (윈도우 f_ / 영상 전체 fc_) ----
    ("e1_raw_mlp_std", "e1_raw", "--model mlp --standardize 1"),
    ("s2_raw_clip_j9_mlp_std", "s2_raw_clip_j9", "--model mlp --standardize 1"),
    ("f_raw_root_mlp", "f_raw_root", "--model mlp"),
    ("fc_raw_root_mlp", "fc_raw_root", "--model mlp"),
    ("f_raw_ang_mlp", "f_raw_ang", "--model mlp"),
    ("fc_raw_ang_mlp", "fc_raw_ang", "--model mlp"),
    ("f_raw_vel_mlp", "f_raw_vel", "--model mlp"),
    ("fc_raw_vel_mlp", "fc_raw_vel", "--model mlp"),

    # ---- 3. 같은 입력(원본 좌표, 1초 윈도우)에서 모델만 바꾸기 ----
    ("m_raw_cnn", "e1_raw", "--model cnn"),
    ("m_raw_rnn", "e1_raw", "--model rnn"),
    ("m_raw_lstm", "e1_raw", "--model lstm"),
    ("m_raw_gru", "e1_raw", "--model gru"),

    # ---- 4. 좌표 대신 몸의 모양·움직임만 요약한 특징 20개 ----
    ("k_compact_mlp", "k_compact", "--model mlp"),
    ("k_compact_mlp_std", "k_compact", "--model mlp --standardize 1"),
    ("k_compact_lstm", "k_compact", "--model lstm"),
    ("k_compact_lstm_std", "k_compact", "--model lstm --standardize 1"),
    ("k_compact_cnn_std", "k_compact", "--model cnn --standardize 1"),

    # ---- 5. 좌우 반전 증강 ----
    ("e1_raw_mir_mlp", "e1_raw_mir", "--model mlp"),
    ("e1_raw_mir_lstm", "e1_raw_mir", "--model lstm"),
    ("k_compact_mir_lstm_std", "k_compact_mir", "--model lstm --standardize 1"),

    # ---- 6. 과적합 줄이기 (간결 특징 + 표준화 + LSTM 기준으로 하나씩) ----
    ("k_compact_gru_std", "k_compact", "--model gru --standardize 1"),
    ("k_compact_lstm_std_do5", "k_compact", "--model lstm --standardize 1 --dropout 0.5"),
    ("k_compact_lstm_std_wd", "k_compact", "--model lstm --standardize 1 --weight_decay 0.001"),
    ("k_compact_lstm_std_lr", "k_compact", "--model lstm --standardize 1 --lr 0.0003"),
    ("k_compact_cnn_std_wd", "k_compact", "--model cnn --standardize 1 --weight_decay 0.001"),

    # ---- 7. 간결 특징에서 다시 보는 "영상 전체" 입력 ----
    ("kc_compact_mlp_std", "kc_compact", "--model mlp --standardize 1"),
    ("kc_compact_lstm_std", "kc_compact", "--model lstm --standardize 1"),

    # ---- 8. 화면상 이동(2개)을 뺀 간결 특징 18개: 점수가 어디서 나오는지 확인 ----
    ("k_compact_noroot_mlp_std", "k_compact_noroot", "--model mlp --standardize 1"),
    ("k_compact_noroot_lstm_std", "k_compact_noroot", "--model lstm --standardize 1"),
    ("k_compact_noroot_cnn_std", "k_compact_noroot", "--model cnn --standardize 1"),

    # ---- 9. 구간 요약값(걸음, 이동) 2개를 덧붙임: 1초 윈도우 k_ / 영상 전체 kc_ ----
    ("k_compact_sum_mlp_std", "k_compact_sum", "--model mlp --standardize 1"),
    ("k_compact_sum_lstm_std", "k_compact_sum", "--model lstm --standardize 1"),
    ("k_compact_sum_cnn_std", "k_compact_sum", "--model cnn --standardize 1"),
    ("kc_compact_sum_mlp_std", "kc_compact_sum", "--model mlp --standardize 1"),
    ("kc_compact_sum_lstm_std", "kc_compact_sum", "--model lstm --standardize 1"),
    ("kc_compact_sum_cnn_std", "kc_compact_sum", "--model cnn --standardize 1"),
    ("kc_compact_sum_gru_std", "kc_compact_sum", "--model gru --standardize 1"),
    ("kc_compact_sum_rnn_std", "kc_compact_sum", "--model rnn --standardize 1"),

    # ---- 10. 최종 설정에서 하나씩 빼 보기 ----
    # 최종 뼈대 모델. 파트 13 의 탐색 뒤 옵티마이저를 AdamW 로 바꿨다. weight decay 는 탐색에서 0 이 가장 좋았고,
    # weight decay 0 의 AdamW 는 Adam 과 계산이 같아서 파트 8 ~ 11 의 결과와 값이 똑같다 (다시 학습해서 확인)
    ("kc0_compact_sum_lstm_std", "kc0_compact_sum", "--model lstm --standardize 1 --optimizer adamw"),
    # 파트 13 비교용: AdamW 에 weight decay 0.01 (PyTorch 의 AdamW 기본값). 좋아지지 않아서 쓰지 않는다
    ("kc0_compact_sum_lstm_std_aw", "kc0_compact_sum", "--model lstm --standardize 1 --optimizer adamw --weight_decay 0.01"),
    ("kc_compact_sum_lstm", "kc_compact_sum", "--model lstm"),                            # 표준화 없음

    # ---- 11. 라벨을 뼈대에서 다시 만들기 (걷는 두 클래스: 팔을 들고 / 내리고) ----
    ("L_e1_raw_mlp", "L_e1_raw", "--model mlp"),
    ("L_kc_compact_sum_lstm_std", "L_kc_compact_sum", "--model lstm --standardize 1"),

    # ---- 12. 8클래스로 확장 ----
    ("c8_raw_mlp", "c8_raw", "--model mlp"),
    ("c8_kc_compact_sum_lstm_std", "c8_kc_compact_sum", "--model lstm --standardize 1"),

    # ---- 13. 한 번에 하나씩 바꾸는 줄기의 빈 칸 ----
    ("e1a_raw_s15_mlp", "e1a_raw_s15", "--model mlp"),                                    # 보간만
    ("kc0_compact_lstm_std", "kc0_compact", "--model lstm --standardize 1"),              # 영상 전체 입력만
    ("L_kc0_compact_sum_lstm_std", "L_kc0_compact_sum", "--model lstm --standardize 1"),  # 최종 + 라벨 규칙

    # ---- 15. 가장 헷갈리는 쌍(WalkingWithDrill -> Walking)을 겨냥: 팔 흔들림 요약값 2개 ----
    ("kc0_compact_sum_swing_lstm_std", "kc0_compact_sum_swing", "--model lstm --standardize 1"),
    ("kc0_compact_sum_hand_lstm_std", "kc0_compact_sum_hand", "--model lstm --standardize 1"),   # 파트 11
    ("kc0_compact_sum_hand4_lstm_std", "kc0_compact_sum_hand4", "--model lstm --standardize 1"),
    ("kc0_compact_sum_handm_lstm_std", "kc0_compact_sum_handm", "--model lstm --standardize 1"),
    ("kc0_compact_sum_hand4m_lstm_std", "kc0_compact_sum_hand4m", "--model lstm --standardize 1"),

    # ---- 14. 최종 입력에서 학습 설정 값 바꿔 보기 (교차검증으로 고른다) ----
    ("kc0_compact_sum_lstm_std_do5", "kc0_compact_sum", "--model lstm --standardize 1 --dropout 0.5"),
    ("kc0_compact_sum_lstm_std_lr", "kc0_compact_sum", "--model lstm --standardize 1 --lr 0.0003"),
    ("kc0_compact_sum_lstm_std_wd", "kc0_compact_sum", "--model lstm --standardize 1 --weight_decay 0.001"),
    ("kc0_compact_sum_lstm_std_ep60", "kc0_compact_sum", "--model lstm --standardize 1 --epochs 60"),
    ("kc0_compact_sum_lstm_std_ep100", "kc0_compact_sum", "--model lstm --standardize 1 --epochs 100"),
    ("L_kc0_compact_sum_lstm_std_ep100", "L_kc0_compact_sum", "--model lstm --standardize 1 --epochs 100"),
]


def run(cmd):
    print(">", " ".join(cmd[1:]), flush=True)
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if out.returncode != 0:
        print(out.stdout[-2000:], out.stderr[-2000:])
        raise SystemExit(f"실패: {' '.join(cmd)}")
    return out.stdout


def top_pairs(conf, names, k=5):
    """혼동행렬에서 가장 많이 틀린 (정답 -> 예측) 쌍."""
    off = [(conf[i][j], names[i], names[j]) for i in range(len(names)) for j in range(len(names))
           if i != j and conf[i][j] > 0]
    off.sort(reverse=True)
    return ", ".join(f"{a}->{b} {v}" for v, a, b in off[:k])


# ----------------------------------------------------------------------------
# 기본: 정해 둔 분할로 시드 3개, test 평가
# ----------------------------------------------------------------------------
def run_standard(py, name, tag, t_opt, redo):
    done = RESULT_DIR / name / "summary.json"
    if done.exists() and not redo:
        print(f"[건너뜀] {name}")
        return
    if not (DATA_DIR / f"{tag}.npz").exists():
        run([py, "scripts/u2_create_dataset.py", "--tag", tag] + DATA[tag].split())
    out = run([py, "scripts/u3_train.py", "--data", tag, "--run", name, "--fresh", "--seeds"] + SEEDS
              + t_opt.split())
    print(out.strip().splitlines()[-1])
    s = json.loads(done.read_text(encoding="utf-8"))
    print("   test 오답:", top_pairs(s["confusion_sum"], s["class_names"]), flush=True)


# ----------------------------------------------------------------------------
# --cv: 그룹 교차검증 (test 는 보지 않는다)
# ----------------------------------------------------------------------------
def run_cv(py, name, tag, t_opt, redo):
    out_path = RESULT_DIR / "cv" / f"{name}.json"
    if out_path.exists() and not redo:
        print(f"[건너뜀] {name}")
        return
    folds = []
    for k, groups in enumerate(CV_FOLDS):
        fold_tag, fold_run = f"cv/{tag}_k{k}", f"{name}_k{k}"
        fold_summary = RESULT_DIR / "cv" / fold_run / "summary.json"
        if not fold_summary.exists() or redo:                 # 끝난 묶음은 건너뜀
            if not (DATA_DIR / f"{fold_tag}.npz").exists():
                run([py, "scripts/u2_create_dataset.py", "--tag", fold_tag,
                     "--val_groups", ",".join(map(str, groups))] + DATA[tag].split())
            run([py, "scripts/u3_train.py", "--data", fold_tag, "--run", fold_run, "--subdir", "cv",
                 "--fresh", "--seeds", CV_SEED] + t_opt.split())
        s = json.loads(fold_summary.read_text(encoding="utf-8"))
        r = s["per_seed"][0]
        folds.append(dict(val_groups=groups, val_clip_acc=r["val"]["clip_acc"], val_window_acc=r["best_val_acc"],
                          train_acc=r["train_acc_at_best"], best_epoch=r["best_epoch"],
                          final_train_acc=r["final_train_acc"], val_last_clip_acc=r.get("val_last_clip_acc"),
                          val_loss_min=min(r["history"]["val_loss"]), val_loss_last=r["history"]["val_loss"][-1],
                          confusion=r["val"]["confusion"]))
        names = s["class_names"]
    acc = [f["val_clip_acc"] for f in folds]
    conf = np.sum([f["confusion"] for f in folds], axis=0).tolist()
    result = dict(run=name, data=tag, data_options=DATA[tag], train_options=t_opt, class_names=names,
                  cv_val_clip_acc=dict(mean=float(np.mean(acc)), std=float(np.std(acc)), folds=acc),
                  cv_train_acc=float(np.mean([f["train_acc"] for f in folds])),
                  cv_final_train_acc=float(np.mean([f["final_train_acc"] for f in folds])),
                  cv_val_last_clip_acc=(float(np.mean([f["val_last_clip_acc"] for f in folds]))
                                        if folds[0]["val_last_clip_acc"] is not None else None),
                  cv_val_loss=dict(min=float(np.mean([f["val_loss_min"] for f in folds])),
                                   last=float(np.mean([f["val_loss_last"] for f in folds]))),
                  confusion_sum=conf, folds=folds)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[CV {name}] 검증 영상 정확도 {np.mean(acc):.3f} ± {np.std(acc):.3f}  "
          f"(묶음별 {' '.join(f'{a:.2f}' for a in acc)})")
    last = result["cv_val_last_clip_acc"]
    print(f"   마지막 에폭: train {result['cv_final_train_acc']:.3f}, 검증 영상 "
          f"{'-' if last is None else format(last, '.3f')}, 검증 손실 최저 {result['cv_val_loss']['min']:.2f} "
          f"-> 마지막 {result['cv_val_loss']['last']:.2f}")
    print("   검증 오답:", top_pairs(conf, names), flush=True)
    write_cv_table()


def write_cv_table():
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in (RESULT_DIR / "cv").glob("*.json")]
    order = {e[0]: i for i, e in enumerate(EXPERIMENTS)}
    rows.sort(key=lambda r: order.get(r["run"], 999))
    lines = ["그룹 교차검증 (test 를 뺀 그룹 10개, 2개씩 5묶음). 검증 영상 350개가 한 번씩 평가된다.", "",
             "'마지막'은 30 에폭을 다 돈 모델, 'CV 검증 영상 acc'는 검증 윈도우 정확도가 가장 높았던 에폭의 모델.", "",
             "| run | data 옵션 | train 옵션 | 마지막 train acc | 검증 손실 (최저→마지막) | 마지막 검증 영상 acc | "
             "**CV 검증 영상 acc** | 묶음별 | 주요 오답 (5묶음 합) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        a = r["cv_val_clip_acc"]
        last = r.get("cv_val_last_clip_acc")
        loss = r.get("cv_val_loss")
        lines.append(f"| {r['run']} | {r['data_options']} | {r['train_options']} | "
                     f"{r.get('cv_final_train_acc', float('nan')):.3f} | "
                     f"{'-' if loss is None else format(loss['min'], '.2f') + ' → ' + format(loss['last'], '.2f')} | "
                     f"{'-' if last is None else format(last, '.3f')} | "
                     f"**{a['mean']:.3f} ± {a['std']:.3f}** | {' '.join(f'{x:.2f}' for x in a['folds'])} | "
                     f"{top_pairs(r['confusion_sum'], r['class_names'], 4)} |")
    (RESULT_DIR / "cv_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="*", help="run 이름 패턴 (쉼표로 여러 개)")
    ap.add_argument("--cv", action="store_true", help="그룹 교차검증으로 실행")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--redo", action="store_true", help="끝난 실험도 다시")
    args = ap.parse_args()

    patterns = args.only.split(",")
    todo = [e for e in EXPERIMENTS if any(fnmatch.fnmatch(e[0], p) for p in patterns)]
    if args.list:
        for name, tag, t_opt in todo:
            std = "끝" if (RESULT_DIR / name / "summary.json").exists() else "  "
            cv = "끝" if (RESULT_DIR / "cv" / f"{name}.json").exists() else "  "
            print(f"[기본 {std}][CV {cv}] {name:28s} data: {DATA[tag]:45s} train: {t_opt}")
        return

    (RESULT_DIR / "cv").mkdir(parents=True, exist_ok=True)
    for name, tag, t_opt in todo:
        (run_cv if args.cv else run_standard)(sys.executable, name, tag, t_opt, args.redo)


if __name__ == "__main__":
    main()
