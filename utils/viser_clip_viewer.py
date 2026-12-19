"""
viser_clip_viewer.py  -  추출한 3D 키포인트를 브라우저에서 확인 (viser)

왼쪽  : MediaPipe 원본 (포즈가 빠진 프레임만 보간)
오른쪽: 전처리 후 (떨림 줄이기 + 골반 중심 + 몸 크기 + 몸 방향 정렬)

제공된 utils/viser_test.py 의 PoseViser 를 그대로 쓰고, 영상을 고르는 메뉴만 추가했다.

실행:  python utils/viser_clip_viewer.py      -> 브라우저에서 http://localhost:8080
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from utils.viser_test import PoseViser                      # noqa: E402
from u_common import load_clip, smooth, normalize_body     # noqa: E402


def find_clips():
    df = pd.read_csv(ROOT / "data" / "hri30_manifest.csv")
    clips = {}
    for _, r in df.iterrows():
        folder = "test_keypoints" if r["split"] == "test" else "raw_keypoints"
        p = ROOT / "data" / folder / r["class"] / f"{r['clip']}.npz"
        if p.exists():
            clips.setdefault(r["class"], []).append((f"{r['clip']} [{r['split']}]", p))
    return clips


def prepare(path):
    clip = load_clip(path)
    raw = clip["world"]
    feet = raw[:, [29, 30, 31, 32], 1].min()                 # 발이 바닥(y=0)에 닿도록 올린다
    raw = raw - np.array([0, feet, 0])
    proc = normalize_body(smooth(clip["world"], 5)) * 0.5    # 몸통 길이 1 -> 화면에 맞게 축소
    proc = proc - np.array([0, proc[:, [29, 30, 31, 32], 1].min(), 0])
    return raw, proc, clip


def main():
    clips = find_clips()
    if not clips:
        print("키포인트가 없습니다. 먼저 u1_extract_keypoints.py 를 실행하세요.")
        return

    vis = PoseViser(fps=30)
    vis.server.scene.set_up_direction("+y")                  # p1이 y를 위쪽으로 저장하므로
    vis._init_dual_handles(offset=1.5)

    classes = sorted(clips)
    gui_class = vis.server.gui.add_dropdown("Class", options=classes, initial_value=classes[0])
    gui_clip = vis.server.gui.add_dropdown("Clip", options=[n for n, _ in clips[classes[0]]])
    gui_info = vis.server.gui.add_text("Info", initial_value="", disabled=True)
    state = {"raw": None, "proc": None, "reload": True}

    @gui_class.on_update
    def _(_e):
        gui_clip.options = [n for n, _ in clips[gui_class.value]]
        state["reload"] = True

    @gui_clip.on_update
    def _(_e):
        state["reload"] = True

    print("브라우저에서 viser 주소를 열고 Class / Clip 을 골라 보세요. (끝내기: Ctrl+C)")
    t = 0
    while True:
        if state["reload"]:
            path = dict(clips[gui_class.value]).get(gui_clip.value) or clips[gui_class.value][0][1]
            state["raw"], state["proc"], clip = prepare(path)
            gui_info.value = (f"{len(state['raw'])} frames, {clip['fps']:.0f} fps, "
                              f"detected {clip['detect_ratio'] * 100:.0f}%")
            state["reload"], t = False, 0
        vis._update_dual_frame(state["raw"][t], state["proc"][t])
        t = (t + 1) % len(state["raw"])
        time.sleep(1 / vis.fps)


if __name__ == "__main__":
    main()
