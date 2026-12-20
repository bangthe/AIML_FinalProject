"""
u8_make_demo.py  -  데모 영상 만들기 (원본 영상 위에 뼈대와 예측 라벨을 그려 MP4 로 저장)

데모 영상 조건
  1) 학습에 쓰지 않은 영상만         -> test 그룹(g01~g04)의 영상만 쓴다 (다른 split 은 거부)
  2) 예측 라벨이 영상 위에 보이게     -> 화면 위쪽에 Predicted / True, 맞으면 초록, 틀리면 빨강
  3) 모든 클래스가 한 번 이상         -> 클래스마다, test 그룹마다 앞에서 2개씩 = 5 x 4 x 2 = 40개
  4) 틀리는 장면 최소 하나            -> 영상을 골라 넣지 않고 위 규칙대로 뽑기 때문에 틀린 영상도 그대로 들어간다

예측은 u6_predict.py 의 함수를 그대로 쓴다 (영상 하나에 예측 하나: 최종 모델은 영상 전체를 한 번에 본다).

출력
  data/output/demo.mp4            (GitHub 에는 올리지 않는다. E-class 제출용)
  results/report/demo_<clip>.png  보고서에 넣을 캡처 (클래스마다 맞힌 영상 1개 + 틀린 영상 전부)

실행:
  python scripts/u8_make_demo.py
  python scripts/u8_make_demo.py --per_group 1          # 더 짧게
  python scripts/u8_make_demo.py --video my.mp4 --label UsingTheDrill   # 직접 찍은 영상 하나
  python scripts/u8_make_demo.py --my --per_group 1 --out demo_final.mp4   # 직접 찍은 영상 + test 영상
  python scripts/u8_make_demo.py --my --per_group 1 --unity_frames data/output/unity_frames --out demo_final.mp4   # 제출용: 직접 찍은 영상 1 -> Unity 1 -> 영상 2 -> Unity 2 ... -> test 영상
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

from u_common import load_clip                                              # noqa: E402
from u2_create_dataset import keypoint_path                                 # noqa: E402
from u6_predict import FINAL_RUN, MANIFEST, extract_video, load_model, predict   # noqa: E402
from utils.viser_test import POSE_CONNECTIONS                               # noqa: E402

OUT_DIR = ROOT / "data" / "output"
MY_DIR = ROOT / "data" / "my_videos"
MY_KP_DIR = ROOT / "data" / "my_keypoints"
SHOT_DIR = ROOT / "results" / "report"
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, RED, WHITE, YELLOW = (80, 220, 80), (60, 60, 255), (255, 255, 255), (60, 220, 255)   # BGR


def put(frame, text, org, scale, color, thick=2):
    cv2.putText(frame, text, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)   # 검은 테두리
    cv2.putText(frame, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def text_card(size, lines, seconds, fps):
    """검은 화면에 글자만 있는 장면 (처음: 클래스 이름, 끝: 결과 요약)."""
    w, h = size
    frame = np.zeros((h, w, 3), np.uint8)
    y = h // 2 - 22 * len(lines)
    for text, scale, color in lines:
        tw = cv2.getTextSize(text, FONT, scale, 2)[0][0]
        put(frame, text, ((w - tw) // 2, y), scale, color)
        y += int(55 * scale) + 14
    return [frame] * int(seconds * fps)


def unity_clip(shots, size):
    """Unity 재생 화면(저장된 그림 목록) -> 데모 크기에 맞춘 프레임 목록. 화면 비율은 유지한다."""
    frames = []
    for shot in shots:
        img = cv2.imdecode(np.fromfile(str(shot), np.uint8), cv2.IMREAD_COLOR)
        k = min(size[0] / img.shape[1], size[1] / img.shape[0])
        nw, nh = int(round(img.shape[1] * k)), int(round(img.shape[0] * k))
        canvas = np.zeros((size[1], size[0], 3), np.uint8)
        ox, oy = (size[0] - nw) // 2, (size[1] - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        frames.append(canvas)
    return frames


def draw_clip(video_path, kp_path, pred, conf, true, tally, size):
    """영상 하나 -> 뼈대와 라벨을 그린 프레임 목록."""
    w, h = size
    clip = load_clip(kp_path)
    image = clip["image"] if clip is not None else None          # 화면 좌표 (0~1), 빠진 프레임은 보간됨
    cap = cv2.VideoCapture(str(video_path))
    frames, t = [], 0
    color = GREEN if (not true or pred == true) else RED
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fh, fw = frame.shape[:2]                                   # 화면 비율을 유지한 채 맞추고 남는 곳은 검게 둔다
        k = min(w / fw, h / fh)
        nw, nh = int(round(fw * k)), int(round(fh * k))
        ox, oy = (w - nw) // 2, (h - nh) // 2
        canvas = np.zeros((h, w, 3), np.uint8)
        canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(frame, (nw, nh))
        frame = canvas
        if image is not None and t < len(image):
            pts = (image[t, :, :2] * [nw, nh] + [ox, oy]).astype(int)
            for a, b in POSE_CONNECTIONS:
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]), YELLOW, 2, cv2.LINE_AA)
            for a in sorted({i for c in POSE_CONNECTIONS for i in c}):
                cv2.circle(frame, tuple(pts[a]), 3, (255, 170, 60), -1, cv2.LINE_AA)
        bar = frame.copy()                                         # 위쪽에 반투명 검은 띠
        cv2.rectangle(bar, (0, 0), (w, 78), (0, 0, 0), -1)
        frame = cv2.addWeighted(bar, 0.55, frame, 0.45, 0)
        put(frame, f"Predicted: {pred}  ({conf:.2f})", (12, 32), 0.85, color)
        if true:
            put(frame, f"True: {true}" + ("" if pred == true else "   WRONG"), (12, 64), 0.65, WHITE)
        if tally:
            tw = cv2.getTextSize(tally, FONT, 0.6, 2)[0][0]
            put(frame, tally, (w - tw - 12, 64), 0.6, WHITE)
        put(frame, Path(video_path).stem, (12, h - 14), 0.5, WHITE, 1)
        frames.append(frame)
        t += 1
    cap.release()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=FINAL_RUN)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per_group", type=int, default=2, help="클래스마다, test 그룹마다 앞에서 몇 개씩 넣을지")
    ap.add_argument("--video", default="", help="직접 찍은 영상 하나로 만들기")
    ap.add_argument("--label", default="", help="--video 의 정답 (알면)")
    ap.add_argument("--hold", type=float, default=0.5, help="영상이 끝난 뒤 마지막 장면을 멈춰 두는 시간(초)")
    ap.add_argument("--my", action="store_true",
                    help="직접 찍은 영상(data/my_videos/<클래스>_<이름>.mp4)을 먼저 넣고 이어서 test 영상을 넣는다")
    ap.add_argument("--out", default="demo.mp4")
    ap.add_argument("--unity_frames", default="",
                    help="Unity 재생 화면을 저장한 폴더 (Tools > Action Demo > Record Demo Frames 가 만든다). "
                         "--my 와 함께 주면 직접 찍은 영상마다 바로 뒤에 그 영상의 Unity 장면을 붙인다")
    args = ap.parse_args()

    model = load_model(args.run, args.seed)
    size, fps = ((960, 540) if args.my else (720, 480)), 30

    # ---- 넣을 영상 고르기 ----
    items = []                                   # (영상 경로, 키포인트 경로, 정답)
    n_my = 0
    if args.video:
        items.append((Path(args.video), extract_video(args.video, 2, False), args.label))
    else:
        if args.my:                              # 직접 찍은 영상: 파일 이름의 앞부분이 정답, 클래스 순서대로
            for cls in model["classes"]:
                for v in sorted(MY_DIR.glob(f"{cls}_*.mp4")):
                    kp = MY_KP_DIR / (v.stem + ".npz")
                    items.append((v, kp if kp.exists() else extract_video(str(v), 2, False), cls))
            n_my = len(items)
        mf = pd.read_csv(MANIFEST)
        mf = mf[(mf["split"] == "test") & (mf["class"].isin(model["classes"]))]     # 학습에 안 쓴 영상만
        for cls in model["classes"]:
            for _, g in mf[mf["class"] == cls].groupby("group"):
                for _, r in g.sort_values("clip_no").head(args.per_group).iterrows():
                    items.append((ROOT / r["video_path"], keypoint_path(r), r["class"]))

    # Unity 장면: 파일 이름 c<번호>_f<프레임>.jpg 의 번호는 Unity 가 CSV 를 이름순으로 읽은 순서다.
    # 직접 찍은 영상도 이름순으로 세우면 같은 번호가 되므로 영상 이름 -> 그 영상의 Unity 그림 목록으로 묶는다.
    unity = {}
    if args.unity_frames:
        shots = sorted(Path(args.unity_frames).glob("c*_f*.jpg"))
        if not shots:
            sys.exit(f"Unity 프레임이 없습니다: {args.unity_frames}")
        stems = sorted(Path(v).stem for v, _, _ in items[:n_my])
        for s in shots:
            k = int(s.name[1:3])
            if k < len(stems):
                unity.setdefault(stems[k], []).append(s)
        if n_my and set(unity) != set(stems):
            sys.exit(f"Unity 장면 수와 직접 찍은 영상 수가 다릅니다: {sorted(unity)} / {stems}")

    missing = [str(v) for v, _, _ in items if not Path(v).exists()]
    if missing:
        sys.exit("원본 영상이 없습니다 (u0_prepare_hri30.py 로 먼저 꺼내세요):\n  " + "\n  ".join(missing[:5]))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / args.out
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    source = "my own recordings + HRI30 groups g01-g04" if n_my else "HRI30 groups g01-g04"
    intro = [("Action recognition demo", 0.8, WHITE),
             (f"Test videos not used in training ({source})", 0.6, WHITE), ("", 0.5, WHITE),
             ("Classes", 0.7, YELLOW)] + [(c, 0.65, WHITE) for c in model["classes"]]
    n_frames = 0
    for f in text_card(size, intro, 3.0, fps):
        writer.write(f); n_frames += 1

    rows, shown_ok, n_unity = [], set(), 0
    for i, (video, kp, true) in enumerate(items):
        if n_my and i in (0, n_my):              # 직접 찍은 영상과 HRI30 영상 사이에 구분 장면
            if i == 0:
                card = [("Part 1.  My own recordings", 0.8, YELLOW),
                        ("different person, room, camera and hand-held object", 0.6, WHITE)]
                if unity:
                    card.append(("each video is followed by its Unity visualization", 0.6, WHITE))
            else:
                card = [("Part 2.  HRI30 test videos", 0.8, YELLOW),
                        ("groups g01-g04, not used in training", 0.6, WHITE)]
            for f in text_card(size, card, 2.0, fps):
                writer.write(f); n_frames += 1
        prob, why = predict(model, kp)
        if prob is None:
            print(f"  건너뜀 {Path(video).stem}: {why}")
            continue
        pred, conf = model["classes"][int(prob.argmax())], float(prob.max())
        rows.append(dict(clip=Path(video).stem, source="my" if i < n_my else "hri30",
                         true=true, pred=pred, confidence=round(conf, 3),
                         correct=(pred == true) if true else None))
        n_ok = sum(1 for r in rows if r["correct"])
        tally = f"{n_ok}/{len(rows)} correct" if true else ""
        frames = draw_clip(video, kp, pred, conf, true, tally, size)
        for f in frames + [frames[-1]] * int(args.hold * fps):
            writer.write(f); n_frames += 1
        for f in unity_clip(unity.get(Path(video).stem, []), size) if i < n_my else []:   # 이 영상의 Unity 장면
            writer.write(f); n_frames += 1; n_unity += 1
        # 보고서용 캡처: 틀린 영상은 전부, 맞힌 영상은 클래스마다 처음 하나
        wrong = bool(true) and pred != true
        if wrong or (true, i < n_my) not in shown_ok:
            cv2.imwrite(str(SHOT_DIR / f"demo_{'wrong' if wrong else 'ok'}_{Path(video).stem}.png"),
                        frames[len(frames) // 2])
            if not wrong:
                shown_ok.add((true, i < n_my))

    df = pd.DataFrame(rows)
    if len(df) and df["correct"].notna().all():
        outro = [(f"{int(df['correct'].sum())} / {len(df)} videos correct", 0.9, WHITE), ("", 0.5, WHITE)]
        for cls in model["classes"]:
            part = df[df["true"] == cls]
            outro.append((f"{cls}: {int(part['correct'].sum())}/{len(part)}", 0.6,
                          GREEN if part["correct"].all() else RED))
        for f in text_card(size, outro, 4.0, fps):
            writer.write(f); n_frames += 1
    writer.release()
    df.to_csv(OUT_DIR / (Path(args.out).stem + "_clips.csv"), index=False)

    print(f"영상 {len(df)}개, 길이 {n_frames / fps:.0f}초 -> {out_path}" + (f" (Unity 장면 {n_unity / fps:.0f}초 포함)" if n_unity else ""))
    if len(df) and df["correct"].notna().all():
        print(f"맞힌 영상 {int(df['correct'].sum())}/{len(df)}")
        print(df[~df["correct"].astype(bool)].to_string(index=False))
        print("클래스별 등장 횟수:", df["true"].value_counts().to_dict())
    print(f"캡처: {SHOT_DIR}/demo_*.png")


if __name__ == "__main__":
    main()
