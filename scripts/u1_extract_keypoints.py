"""
u1_extract_keypoints.py  -  영상 -> MediaPipe 3D 키포인트 (p1의 업그레이드 버전)

입력 : data/hri30_manifest.csv  (u0가 만든 목록: video_path, class, split ...)
출력 : data/raw_keypoints/<class>/<clip>.npz   (split 이 train / val 인 영상)
       data/test_keypoints/<class>/<clip>.npz  (split 이 test 인 영상)

p1과 다른 점
  - 영상마다 Pose 객체를 새로 만든다  (p1은 하나를 계속 써서 앞 영상의 추적 상태가 다음 영상에 섞임)
  - 끝난 영상은 건너뛴다              (중간에 끊겨도 다시 실행하면 이어서 진행)
  - 임시 파일에 쓴 뒤 이름을 바꾼다    (쓰다가 끊긴 반쪽 파일이 남지 않음)
  - 여러 프로세스로 동시에 처리한다    (--workers)
  - 화면 좌표(image)와 전체 프레임 수, fps 도 같이 저장한다
  - 끝난 파일을 구글 드라이브에 바로 복사한다 (--backup)

npz 의 "data" 는 p1과 같은 형식 (frame, landmark, x, y, z, visibility) 이라서
제공된 p2 / p4 의 load_raw_keypoints 로도 그대로 읽힌다.

실행 예:
  python scripts/u1_extract_keypoints.py --workers 3 --backup "G:/내 드라이브/AIML_final_HRI30"
"""
import argparse
import os
import shutil
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "hri30_manifest.csv"


def out_path_for(row):
    folder = "test_keypoints" if row["split"] == "test" else "raw_keypoints"
    return ROOT / "data" / folder / row["class"] / f"{row['clip']}.npz"


def extract_one(task):
    """영상 하나를 처리해서 npz 로 저장. (작업자 프로세스에서 실행)"""
    video_path, out_path, complexity = task
    import cv2
    import mediapipe as mp

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    rows, image_rows, frames = [], [], []
    frame_idx = 0

    # 영상마다 새 Pose 객체 -> 이전 영상의 추적/스무딩 상태가 넘어오지 않는다
    with mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=complexity,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    # y 부호를 뒤집는 것은 p1과 동일 (위쪽이 +)
                    rows.append((frame_idx, i, lm.x, -lm.y, lm.z, lm.visibility))
                image_rows.append([(lm.x, lm.y, lm.z) for lm in res.pose_landmarks.landmark])
                frames.append(frame_idx)
            frame_idx += 1
    cap.release()

    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        data=np.asarray(rows, dtype=np.float32).reshape(-1, 6),
        image=np.asarray(image_rows, dtype=np.float32).reshape(-1, 33, 3),
        frames=np.asarray(frames, dtype=np.int32),
        n_frames=frame_idx, fps=fps, width=width, height=height,
    )
    os.replace(tmp, out_path)                  # 다 쓴 뒤에만 진짜 이름으로 바꾼다
    return str(out_path), frame_idx, len(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3, help="동시에 돌릴 프로세스 수")
    ap.add_argument("--complexity", type=int, default=2, help="MediaPipe 모델 크기 0/1/2 (p1은 2)")
    ap.add_argument("--backup", type=str, default="", help="끝난 npz 를 복사해 둘 폴더(구글 드라이브)")
    ap.add_argument("--limit", type=int, default=0, help="앞에서 N개만 (시간 재보기용)")
    args = ap.parse_args()

    df = pd.read_csv(MANIFEST)
    df = df.sort_values("role", kind="stable")       # main 클래스 먼저, reserve 는 나중에
    tasks = []
    for _, row in df.iterrows():
        out = out_path_for(row)
        if not out.exists():                   # 이미 끝난 영상은 건너뜀 = 이어하기
            tasks.append((str(ROOT / row["video_path"]), str(out), args.complexity))
    if args.limit:
        tasks = tasks[:args.limit]

    print(f"전체 {len(df)}개 중 남은 영상 {len(tasks)}개, 작업자 {args.workers}개", flush=True)
    if not tasks:
        return

    backup = Path(args.backup) if args.backup else None
    start, total_frames, low = time.time(), 0, []

    with Pool(args.workers) as pool:
        for n, (out, n_frames, n_det) in enumerate(pool.imap_unordered(extract_one, tasks), 1):
            total_frames += n_frames
            if n_det < 0.8 * max(n_frames, 1):
                low.append((Path(out).name, n_det, n_frames))
            if backup:                         # 드라이브에 바로 복사 (진행상황 저장)
                rel = Path(out).relative_to(ROOT / "data")
                (backup / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(out, backup / rel)
            if n % 10 == 0 or n == len(tasks):
                el = time.time() - start
                eta = el / n * (len(tasks) - n)
                print(f"[{n}/{len(tasks)}] {total_frames / el:.1f} 프레임/초, "
                      f"경과 {el / 60:.1f}분, 남은 시간 약 {eta / 60:.1f}분", flush=True)

    print("추출 완료", flush=True)
    if low:
        print(f"포즈 검출률이 80% 미만인 영상 {len(low)}개:")
        for name, d, t in low[:30]:
            print(f"  {name}: {d}/{t}")


if __name__ == "__main__":
    main()
