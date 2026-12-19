"""
u0_prepare_hri30.py  -  HRI30 에서 쓸 클래스의 영상만 꺼내고, 분할표(manifest)를 만든다

입력 : 구글 드라이브의 HRI30.zip  (안에 videos.zip 이 압축 없이 들어 있음)
출력 : data/raw_videos/<class>/<clip>.avi
       data/hri30_manifest.csv   (clip, class, group, clip_no, split, role, video_path)

분할 원칙 (강의 14주차: "영상 단위로 나눌 것, 프레임 단위로 나누면 누수")
  HRI30 파일 이름은 v_<클래스>_g<그룹>_c<번호>.avi 이고, 한 그룹은 한 사람이 같은 동작을
  7번 반복한 묶음이다. 같은 그룹의 영상이 학습과 테스트에 같이 들어가면 "같은 사람의 거의 같은
  동작"으로 시험을 보는 셈이라, 영상 단위보다 더 엄격하게 **그룹 단위**로 나눈다.

    test  : g01~g04  (HRI30 공식 분할 1번의 테스트 그룹과 동일 -> 학습에 전혀 쓰지 않음)
    val   : g13~g14  (에폭/모델 선택용)
    train : g05~g12

실행:
  python scripts/u0_prepare_hri30.py --zip "G:/내 드라이브/AIML_final_HRI30/HRI30.zip"
"""
import argparse
import re
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from u_zipwindow import open_inner_zip  # noqa: E402

# 몸 동작 자체가 서로 다른 5개 (MediaPipe 는 손에 든 공구를 못 보므로 공구만 다른 클래스는 제외)
MAIN_CLASSES = [
    "Walking",                    # 빈손으로 걷기            : 이동 O, 팔 흔들기
    "WalkingWithDrill",           # 드릴을 들고 걷기         : 이동 O, 한 팔을 굽혀 들고 있음
    "PickUpDrill",                # 작업대에서 드릴 집기      : 이동 X, 허리를 숙여 손을 뻗음
    "UsingTheDrill",              # 제자리에서 드릴 작업      : 이동 X, 팔을 앞으로 뻗은 채 유지
    "MoveForwardWhileDrilling",   # 드릴 작업하며 앞으로 이동 : 이동 O, 팔을 앞으로 뻗음
]
# 나중 실험용 예비 클래스 (비슷한 동작을 넣으면 어떻게 되는지 보기 위함)
RESERVE_CLASSES = [
    "PutDownDrill",               # 드릴 내려놓기 (집기와 자세는 같고 시간 순서만 반대)
    "NoCollaborativeWithDrill",   # 작업 중단 (뻗은 팔을 내림)
    "DeliverObject",              # 물건 건네기 (팔을 뻗음 - 드릴 작업과 비슷)
]

TEST_GROUPS = {1, 2, 3, 4}
VAL_GROUPS = {13, 14}


def split_of(group):
    if group in TEST_GROUPS:
        return "test"
    if group in VAL_GROUPS:
        return "val"
    return "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="HRI30.zip 경로")
    args = ap.parse_args()

    inner = open_inner_zip(args.zip, "HRI30/videos.zip")
    wanted = MAIN_CLASSES + RESERVE_CLASSES
    rows = []

    for info in inner.infolist():
        m = re.match(r"videos/(\w+)/v_\w+_g(\d+)_c(\d+)\.avi$", info.filename)
        if not m or m[1] not in wanted:
            continue
        cls, group, clip_no = m[1], int(m[2]), int(m[3])
        clip = f"{cls}_g{group:02d}_c{clip_no:02d}"          # 파일 이름 오타(Drilll)와 무관하게 통일
        out = ROOT / "data" / "raw_videos" / cls / f"{clip}.avi"
        out.parent.mkdir(parents=True, exist_ok=True)

        if not (out.exists() and out.stat().st_size == info.file_size):   # 이미 꺼낸 파일은 건너뜀
            tmp = out.with_suffix(".part")
            tmp.write_bytes(inner.read(info.filename))
            tmp.replace(out)

        rows.append(dict(
            clip=clip, **{"class": cls}, group=group, clip_no=clip_no,
            split=split_of(group),
            role="main" if cls in MAIN_CLASSES else "reserve",
            video_path=out.relative_to(ROOT).as_posix(),
        ))
        if len(rows) % 50 == 0:
            print(f"{len(rows)}개 완료", flush=True)

    df = pd.DataFrame(rows).sort_values(["class", "group", "clip_no"]).reset_index(drop=True)
    df.to_csv(ROOT / "data" / "hri30_manifest.csv", index=False)
    print(df.groupby(["role", "class", "split"]).size().unstack(fill_value=0))
    print(f"\n총 {len(df)}개 영상, manifest 저장 완료")


if __name__ == "__main__":
    main()
