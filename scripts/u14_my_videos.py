"""
u14_my_videos.py  -  직접 찍은 영상으로 테스트한다 (UPGRADE_LOG 파트 14)

HRI30 의 test 영상은 학습에 쓰지 않은 사람이지만 장소·카메라·드릴은 학습 영상과 같다.
직접 찍은 영상은 사람, 장소, 카메라 높이, 손에 든 물건까지 전부 다르다. 모델이 배운 것이 거기서도 통하는지 본다.

  data/my_videos/<클래스 이름>_<아무 이름>.mp4   (예: Walking_my1.mp4.  정답은 파일 이름의 앞부분에서 읽는다)

하는 일
  1. 영상마다 키포인트 추출(u6.extract_video = u1 과 같은 함수) -> data/my_keypoints/
  2. 디폴트 코드 모델과 최종 모델(뼈대 LSTM, 손 조각 CNN 까지 한 2단계)로 예측. 시드 3개 모두.
  3. 틀린 이유를 보기 위해, 영상의 입력 특징 22개(영상 평균)를 같은 클래스의 HRI30 학습 영상들과 비교한다.
     값 = (내 영상 - 학습 영상들의 평균) / 학습 영상들의 표준편차.  절댓값이 크면 학습 때 본 적 없는 값이다.

실행:  python scripts/u14_my_videos.py
출력:  results/my_videos/my_videos.md, my_videos.json
영상에 뼈대와 예측 라벨을 그린 데모는 u8_make_demo.py --video 로 만든다.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import u6_predict as u6  # noqa: E402
from u_common import load_clip  # noqa: E402

VIDEO_DIR = ROOT / "data" / "my_videos"
KEYPOINT_DIR = ROOT / "data" / "my_keypoints"
OUT_DIR = ROOT / "results" / "my_videos"
SEEDS = [42, 43, 44]
FEATURES = ["팔꿈치 각도(좌)", "팔꿈치 각도(우)", "어깨 각도(좌)", "어깨 각도(우)", "골반 각도(좌)", "골반 각도(우)",
            "무릎 각도(좌)", "무릎 각도(우)", "양손 사이 거리", "손-골반 거리(좌)", "손-골반 거리(우)",
            "손-코 거리(좌)", "손-코 거리(우)", "손목 높이(좌)", "손목 높이(우)", "발목 사이 거리", "발목 높이 차",
            "몸통 기울기", "골반 이동 속도 x", "골반 이동 속도 y", "걸음 요약", "이동 요약"]


def video_features(m, path):
    """키포인트 파일 -> 모델 입력 (30, 22) 의 프레임 평균 (22,).  표준화하기 전의 값."""
    clip = load_clip(path)
    return np.asarray(u6.make_samples(clip["world"], clip["image"], m["opt"]))[0].mean(axis=0)


def main():
    # 영상은 저장소에 올리지 않는다. 영상이 없으면 올려 둔 키포인트(data/my_keypoints)와 손 조각 값(data/hand_prob)으로 같은 결과를 낸다
    videos = sorted(VIDEO_DIR.glob("*.mp4")) or sorted(KEYPOINT_DIR.glob("*.npz"))
    if not videos:
        sys.exit(f"영상이 없습니다: {VIDEO_DIR}\n<클래스 이름>_<이름>.mp4 로 넣으세요 (예: Walking_my1.mp4)")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    final = {s: u6.load_model(u6.FINAL_RUN, s) for s in SEEDS}
    default = {s: u6.load_model(u6.DEFAULT_RUN, s) for s in SEEDS}
    classes = final[SEEDS[0]]["classes"]

    # 같은 클래스의 HRI30 학습 영상(test 그룹 제외)들의 특징 분포
    mf = pd.read_csv(u6.MANIFEST)
    mf = mf[(mf["split"] != "test") & mf["class"].isin(classes)]
    ref = {c: np.stack([video_features(final[42], u6.keypoint_path(r)) for _, r in mf[mf["class"] == c].iterrows()])
           for c in classes}

    rows = []
    for video in videos:
        label = video.stem.split("_")[0]
        if label not in classes:
            print(f"[건너뜀] {video.name}: 파일 이름이 클래스 이름으로 시작하지 않음 ({', '.join(classes)})")
            continue
        path = u6.extract_video(video, 2, False) if video.suffix == ".mp4" else video
        z = np.load(path, allow_pickle=True)
        n_frames = int(z["n_frames"]) if "n_frames" in z else len(z["data"]) // 33
        row = dict(video=video.stem, label=label, frames=n_frames, detected=len(z["data"]) // 33,
                   hand=u6.hand_value(path), seeds=[])
        for s in SEEDS:
            p1, _ = u6.predict(final[s], path, hand=False)
            p2, _ = u6.predict(final[s], path)
            p0, _ = u6.predict(default[s], path)
            row["seeds"].append(dict(
                seed=s, default=classes[int(np.argmax(p0))], default_conf=float(p0.max()),
                lstm=classes[int(np.argmax(p1))], lstm_conf=float(p1.max()),
                final=classes[int(np.argmax(p2))], final_conf=float(p2.max()), final_prob=[float(v) for v in p2]))
        f = video_features(final[42], path)
        zs = (f - ref[label].mean(0)) / (ref[label].std(0) + 1e-8)
        row["zscore"] = {n: float(v) for n, v in zip(FEATURES, zs)}
        # 모델이 낸 답의 클래스와 비교하면 어느 쪽에 더 가까운가
        row["far_from"] = {c: float(np.abs((f - ref[c].mean(0)) / (ref[c].std(0) + 1e-8)).mean()) for c in classes}
        rows.append(row)

    def count(key):
        return [sum(r["seeds"][i][key] == r["label"] for r in rows) for i in range(len(SEEDS))]

    lines = [f"직접 찍은 영상 {len(rows)}개 (사람·장소·카메라·손에 든 물건 모두 HRI30 과 다름). 시드 {SEEDS}.", "",
             "| 영상 (정답) | 프레임 (포즈 검출) | 디폴트 코드 | 뼈대 LSTM 만 | 손 조각 값 | 최종 (2단계) |",
             "|---|---|---|---|---|---|"]

    def cell(r, key):
        return " / ".join(("O " if s[key] == r["label"] else "X ") + f"{s[key]} {s[key + '_conf']:.2f}" for s in r["seeds"])

    for r in rows:
        hand = "-" if r["hand"] is None else f"{r['hand']:.2f}"
        lines.append(f"| {r['label']} | {r['frames']} ({r['detected']}) | {cell(r, 'default')} | {cell(r, 'lstm')} | {hand} | {cell(r, 'final')} |")
    lines += ["", f"맞힌 수 (시드별, {len(rows)}개 중): 디폴트 코드 {count('default')}, 뼈대 LSTM 만 {count('lstm')}, 최종 {count('final')}", "",
              "학습 때 본 값에서 가장 멀리 벗어난 입력 특징 (같은 클래스의 HRI30 학습 영상 70개 기준, 표준편차 단위):", ""]
    for r in rows:
        top = sorted(r["zscore"].items(), key=lambda kv: -abs(kv[1]))[:4]
        near = min(r["far_from"], key=r["far_from"].get)
        lines.append(f"- {r['label']}: " + ", ".join(f"{n} {v:+.1f}" for n, v in top)
                     + f"  | 특징 전체로 볼 때 가장 가까운 클래스: {near} "
                     + "(" + ", ".join(f"{c} {v:.1f}" for c, v in r["far_from"].items()) + ")")
    text = "\n".join(lines) + "\n"
    (OUT_DIR / "my_videos.md").write_text(text, encoding="utf-8")
    (OUT_DIR / "my_videos.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
