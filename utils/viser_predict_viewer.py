"""
viser_predict_viewer.py  -  예측 결과를 브라우저에서 3D 로 확인 (viser)

u6_predict.py 의 viser 재생은 영상 하나를 고정해서 틀어 줄 뿐이라, 다른 영상을 보려면 다시 실행해야 했다.
이 뷰어는 메뉴에서 영상을 바꿔 가며, 같은 영상에 대해

  - 3D 뼈대 (최종 모델이 맞히면 초록, 틀리면 빨강)와 머리 위에 예측 라벨
  - 최종 모델과 디폴트 코드 모델의 클래스별 확률 (나란히)
  - 모델이 실제로 보는 30프레임: 그 프레임에서는 관절이 흰색으로 바뀐다 (영상 전체를 30구간으로 나눈 가운데 프레임)
  - 모델 입력 그 자체 (30 x 22 표준화 값 히트맵)
  - 원본 영상 (드릴처럼 뼈대에 없는 것을 같이 보려고)
  - "화면 이동 반영": MediaPipe 3D 좌표는 골반이 항상 원점이라 제자리걸음처럼 보인다.
    화면 좌표에서 골반이 옮겨 간 만큼 옆으로 움직여서, 요약값 '이동'(UPGRADE_LOG 파트 8)이 무엇을 보는지 눈으로 확인한다.

을 보여 준다. 예측은 u6_predict.py 의 load_model / predict 를 그대로 부르므로 u6 와 결과가 같다.
제공된 utils/viser_test.py 의 PoseViser 를 그대로 쓴다.

실행:  python utils/viser_predict_viewer.py            -> 브라우저에서 http://localhost:8080
       python utils/viser_predict_viewer.py --clip WalkingWithDrill_g04_c02   # 처음에 열 영상
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
import numpy as np                                                # noqa: E402
import pandas as pd                                               # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from utils.viser_test import PoseViser, POSE_CONNECTIONS          # noqa: E402
from u_common import load_clip, L_HIP, R_HIP, L_SHO, R_SHO        # noqa: E402
from u2_create_dataset import keypoint_path, make_samples, resample_index   # noqa: E402
from u6_predict import FINAL_RUN, DEFAULT_RUN, MANIFEST, load_model, predict  # noqa: E402

SHORT = {"Walking": "Walking", "WalkingWithDrill": "WalkWithDrill", "PickUpDrill": "PickUp",
         "UsingTheDrill": "UsingDrill", "MoveForwardWhileDrilling": "MoveForward"}
FEATURE_NAMES = (["elbow L", "elbow R", "shoulder L", "shoulder R", "hip L", "hip R", "knee L", "knee R",
                  "hands gap", "handL-hip", "handR-hip", "handL-nose", "handR-nose",
                  "wrist h L", "wrist h R", "ankle gap", "ankle dy", "trunk lean",
                  "root vx", "root vy"] + ["[sum] step", "[sum] moved"])
SPLITS = {"test (학습에 안 씀)": ("test", "main"), "val": ("val", "main"), "train": ("train", "main"),
          "배우지 않은 동작 (test)": ("test", "reserve")}
FILTERS = ["전체", "최종 모델 오답", "디폴트 오답", "두 모델 예측이 다름"]

GREEN, RED, GRAY, WHITE = [0.2, 0.85, 0.3], [0.95, 0.25, 0.2], [0.6, 0.6, 0.6], [1.0, 1.0, 1.0]


# ----------------------------------------------------------------------------
# 영상 하나 준비
# ----------------------------------------------------------------------------
def prob_table(models, probs):
    """두 모델의 클래스별 확률을 markdown 표로"""
    classes = models[0]["classes"]
    head = "| 클래스 | " + " | ".join("최종" if m["run"] == FINAL_RUN else "디폴트" for m in models) + " |"
    lines = [head, "|---|" + "---|" * len(models)]
    best = [int(np.argmax(p)) if p is not None else -1 for p in probs]
    for i, c in enumerate(classes):
        cells = []
        for k, p in enumerate(probs):
            if p is None:
                cells.append("-")
                continue
            v = f"{p[i]:.2f}"
            cells.append(f"**{v}**" if i == best[k] else v)
        lines.append(f"| {SHORT.get(c, c)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def input_heatmap(x, picks, title):
    """모델에 실제로 들어가는 (30, 22) 표준화 입력 -> 그림 (RGB 배열)"""
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=90)
    im = ax.imshow(x.T, aspect="auto", cmap="coolwarm", vmin=-3, vmax=3)
    ax.set_yticks(range(len(FEATURE_NAMES)))
    ax.set_yticklabels(FEATURE_NAMES, fontsize=6)
    ax.set_xticks([0, 9, 19, 29])
    ax.set_xticklabels([f"{k + 1}\n(f{picks[k]})" for k in (0, 9, 19, 29)], fontsize=6)
    ax.set_xlabel("model input step (original frame)", fontsize=7)
    ax.axhline(19.5, color="k", lw=0.8)                       # 프레임별 특징 20 | 영상 요약 2
    ax.set_title(title, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def upright_rotation(world):
    """
    카메라 기울기 보정용 회전 행렬 (화면 표시에만 쓴다. 학습·예측 입력은 바꾸지 않는다).

    MediaPipe 3D 좌표의 축은 '중력'이 아니라 '카메라'를 따른다. HRI30 카메라는 위에서 내려다보므로
    똑바로 선 사람도 카메라 쪽으로 기울어져 보인다 (몸통 약 13도, 다리 약 30도. UPGRADE_LOG_v2_archive 파트 11.5).
    프레임마다 몸의 축(발목 가운데 -> 어깨 가운데)을 구하고, 그 중앙값이 +y(위)가 되도록 돌린다.
    중앙값을 쓰는 것은 PickUpDrill 처럼 일부 구간에서 숙이는 동작에 덜 끌려가게 하려는 것이다.
    """
    sho = (world[:, 11] + world[:, 12]) / 2
    ank = (world[:, 27] + world[:, 28]) / 2
    axis = sho - ank
    axis /= np.linalg.norm(axis, axis=1, keepdims=True) + 1e-8
    a = np.median(axis, axis=0)
    a /= np.linalg.norm(a)
    up = np.array([0.0, 1.0, 0.0])
    v, c = np.cross(a, up), float(np.dot(a, up))            # a 를 up 으로 보내는 회전 (로드리게스 공식)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + vx + vx @ vx / (1 + c)
    return R, float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def read_video(path, width=360):
    """원본 영상 -> 작게 줄인 RGB 프레임 목록 (없으면 빈 목록)"""
    if not path or not Path(path).exists():
        return []
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        f = cv2.resize(f, (width, int(h * width / w)))
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def prepare(models, row):
    path = keypoint_path(row)
    clip = load_clip(path)
    world, image = clip["world"], clip["image"]
    probs = [predict(m, path)[0] for m in models]               # u6 와 같은 함수 -> 같은 결과

    # 모델이 보는 30프레임과 그 입력 값 (최종 모델의 설정으로 학습 때와 같은 함수로 만든다)
    fm = models[0]
    x = np.asarray(make_samples(world, image, fm["opt"])[0], dtype=np.float32)
    if fm["mean"] is not None:
        x = (x - np.asarray(fm["mean"])) / np.asarray(fm["std"])
    picks = resample_index(max(len(world), fm["opt"]["seq"]), fm["opt"]["seq"])

    # 화면에서 골반이 옮겨 간 거리 -> 3D 의 x 방향 이동 (몸통 길이를 맞춰서 미터로 바꿈)
    hip_img = (image[:, L_HIP, :2] + image[:, R_HIP, :2]) / 2
    sho_img = (image[:, L_SHO, :2] + image[:, R_SHO, :2]) / 2
    body_px = np.linalg.norm(sho_img - hip_img, axis=1).mean()
    torso_m = np.linalg.norm((world[:, L_SHO] + world[:, R_SHO]) / 2 - (world[:, L_HIP] + world[:, R_HIP]) / 2,
                             axis=1).mean()
    shift = (hip_img[:, 0] - hip_img[0, 0]) / max(body_px, 1e-6) * torso_m

    # 화면에 그릴 좌표 4가지: 좌우 반전 교정 (O/X) x 카메라 기울기 보정 (O/X). 모델 입력은 위의 world 그대로
    #   p1/u1 은 MediaPipe 좌표 (x 오른쪽, y 아래, z 카메라에서 멀어짐) 에서 y 만 뒤집어 저장했다.
    #   축 하나만 뒤집으면 회전이 아니라 거울상(행렬식 -1)이 되어, 카메라 쪽 손과 먼 쪽 손이 바뀌어 보인다.
    #   z 도 같이 뒤집으면 (x, -y, -z) = x 축으로 180도 회전이라 거울상이 아니다 (UPGRADE_LOG_v2_archive 파트 11.6).
    views, tilt = {}, 0.0
    for fix in (True, False):
        base = world * np.array([1.0, 1.0, -1.0]) if fix else world
        views[(fix, False)] = base - np.array([0, base[:, [29, 30, 31, 32], 1].min(), 0])   # 발이 바닥(y=0)에
        R, ang = upright_rotation(base)
        up = base @ R.T
        views[(fix, True)] = up - np.array([0, up[:, [29, 30, 31, 32], 1].min(), 0])
        tilt = ang if fix else tilt
    pred = fm["classes"][int(np.argmax(probs[0]))] if probs[0] is not None else "?"
    known = row["class"] in fm["classes"]
    return dict(views=views, n=len(world), tilt=tilt, shift=shift, fps=clip["fps"], probs=probs,
                x=x, picks=set(int(p) for p in picks), pick_list=list(picks), pred=pred,
                conf=float(np.max(probs[0])) if probs[0] is not None else 0.0,
                correct=(pred == row["class"]) if known else None,
                video=read_video(ROOT / row["video_path"]))


def split_predictions(models, mf, split, role, cache):
    """필터용: 이 split 영상 전부의 예측 (한 번만 계산해서 둔다)"""
    key = (split, role)
    if key not in cache:
        rows = []
        for _, r in mf[(mf["split"] == split) & (mf["role"] == role)].iterrows():
            p = [predict(m, keypoint_path(r))[0] for m in models]
            names = [m["classes"][int(np.argmax(q))] if q is not None else "" for m, q in zip(models, p)]
            rows.append(dict(clip=r["clip"], true=r["class"], pred=names[0],
                             base_pred=names[1] if len(names) > 1 else names[0]))
        cache[key] = pd.DataFrame(rows).set_index("clip")
    return cache[key]


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=FINAL_RUN)
    ap.add_argument("--baseline", default=DEFAULT_RUN)
    ap.add_argument("--seed", type=int, default=42, help="u6 와 같이 시드 42 모델이 기본")
    ap.add_argument("--clip", default="", help="처음에 열 영상 (manifest 의 clip 이름)")
    args = ap.parse_args()

    models = [load_model(args.run, args.seed)]
    if args.baseline.lower() != "none":
        models.append(load_model(args.baseline, args.seed))
    mf = pd.read_csv(MANIFEST)

    vis = PoseViser(fps=30)                                     # 제공된 뷰어 (뼈대, 바닥 격자)
    server = vis.server
    server.scene.set_up_direction("+y")                         # p1/u1 이 y 를 위쪽으로 저장하므로
    server.initial_camera.position = (0.0, 1.4, 3.5)            # 처음 시점: 원본 영상의 카메라 쪽(+z)에서 본다
    server.initial_camera.look_at = (0.0, 0.9, 0.0)
    label = server.scene.add_label("/pred_label", "", position=(0, 2, 0), anchor="bottom-center",
                                   font_screen_scale=1.3)
    gui = server.gui

    # ---------------- GUI ----------------
    with gui.add_folder("영상 고르기"):
        g_split = gui.add_dropdown("Split", options=list(SPLITS), initial_value=list(SPLITS)[0])
        g_filter = gui.add_dropdown("보기", options=FILTERS, initial_value=FILTERS[0])
        g_class = gui.add_dropdown("Class", options=["-"])
        g_clip = gui.add_dropdown("Clip", options=["-"])
        g_prev = gui.add_button("◀ 이전 영상")
        g_next = gui.add_button("다음 영상 ▶")
    with gui.add_folder("재생"):
        g_play = gui.add_checkbox("재생", initial_value=True)
        g_speed = gui.add_slider("속도", min=0.25, max=2.0, step=0.25, initial_value=1.0)
        g_frame = gui.add_slider("프레임", min=0, max=1, step=1, initial_value=0)
        g_mirror = gui.add_checkbox("좌우 반전 교정", initial_value=True,
                                    hint="저장 좌표는 y 만 뒤집혀 거울상. 표시만 바꾼다")
        g_up = gui.add_checkbox("카메라 기울기 보정", initial_value=True,
                                hint="표시만 바꾼다. 모델 입력은 원래 좌표 그대로")
        g_move = gui.add_checkbox("화면 이동 반영", initial_value=False,
                                  hint="3D 좌표는 골반이 항상 원점. 화면에서 골반이 옮겨 간 만큼 옆으로 움직인다")
        g_step = gui.add_text("모델 입력", initial_value="", disabled=True)
    with gui.add_folder("예측"):
        g_true = gui.add_text("정답", initial_value="", disabled=True)
        g_pred = gui.add_text("최종 모델", initial_value="", disabled=True)
        g_base = gui.add_text("디폴트 코드", initial_value="", disabled=True)
        g_table = gui.add_markdown("")
    with gui.add_folder("원본 영상", expand_by_default=True):
        g_showvid = gui.add_checkbox("보기", initial_value=True)
        g_video = gui.add_image(np.zeros((240, 360, 3), np.uint8), format="jpeg", jpeg_quality=70)
    with gui.add_folder("모델 입력 (30 x 22, 표준화)", expand_by_default=False):
        g_heat = gui.add_image(np.zeros((10, 10, 3), np.uint8), format="png")

    lock = threading.RLock()                                   # 콜백 안에서 다시 잡아도 멈추지 않게
    state = dict(reload=True, clips={}, data=None, t=0, seek=None)
    cache = {}

    def clip_list():
        """현재 split / 필터에 맞는 영상: {class: [clip, ...]}"""
        split, role = SPLITS[g_split.value]
        sub = mf[(mf["split"] == split) & (mf["role"] == role)]
        if g_filter.value != "전체":
            g_step.value = "필터 계산 중 ..."
            pr = split_predictions(models, mf, split, role, cache)
            if g_filter.value == "최종 모델 오답":
                keep = pr.index[pr["pred"] != pr["true"]]
            elif g_filter.value == "디폴트 오답":
                keep = pr.index[pr["base_pred"] != pr["true"]]
            else:
                keep = pr.index[pr["pred"] != pr["base_pred"]]
            sub = sub[sub["clip"].isin(keep)]
        out = {}
        for _, r in sub.sort_values("clip").iterrows():
            out.setdefault(r["class"], []).append(r["clip"])
        return out

    def refresh_lists():
        clips = clip_list()
        state["clips"] = clips
        if not clips:
            g_class.options, g_clip.options = ["(없음)"], ["(없음)"]
            return
        cls = g_class.value if g_class.value in clips else sorted(clips)[0]
        g_class.options = sorted(clips)
        g_class.value = cls
        g_clip.options = clips[cls]
        g_clip.value = clips[cls][0]

    def move_clip(step):
        flat = [c for k in sorted(state["clips"]) for c in state["clips"][k]]
        if g_clip.value not in flat:
            return
        nxt = flat[(flat.index(g_clip.value) + step) % len(flat)]
        cls = mf.loc[mf["clip"] == nxt, "class"].iloc[0]
        if cls != g_class.value:
            g_class.value = cls
            g_clip.options = state["clips"][cls]
        g_clip.value = nxt

    @g_split.on_update
    def _(_):
        with lock:
            refresh_lists()

    @g_filter.on_update
    def _(_):
        with lock:
            refresh_lists()

    @g_class.on_update
    def _(_):
        if g_class.value in state["clips"]:
            g_clip.options = state["clips"][g_class.value]
            g_clip.value = state["clips"][g_class.value][0]

    @g_clip.on_update
    def _(_):
        state["reload"] = True

    @g_prev.on_click
    def _(_):
        move_clip(-1)

    @g_next.on_click
    def _(_):
        move_clip(+1)

    @g_frame.on_update
    def _(_):
        if not g_play.value:
            state["seek"] = int(g_frame.value)

    def load_current():
        row = mf[mf["clip"] == g_clip.value]
        if row.empty:
            return
        row = row.iloc[0]
        d = prepare(models, row)
        state["data"], state["t"] = d, 0
        vis.fps = d["fps"]
        g_frame.max = d["n"] - 1
        g_true.value = row["class"] + ("" if d["correct"] is not None else "  (배우지 않은 동작)")
        mark = {True: "  ✔", False: "  ✘", None: ""}[d["correct"]]
        g_pred.value = f"{d['pred']} ({d['conf']:.2f}){mark}"
        if len(models) > 1 and d["probs"][1] is not None:
            bp = models[1]["classes"][int(np.argmax(d["probs"][1]))]
            bm = "" if d["correct"] is None else ("  ✔" if bp == row["class"] else "  ✘")
            g_base.value = f"{bp} ({float(np.max(d['probs'][1])):.2f}){bm}"
        g_table.content = (prob_table(models, d["probs"])
                           + f"\n\n카메라 기울기 보정: {d['tilt']:.0f}도 세움 (표시만)")
        g_heat.image = input_heatmap(d["x"], d["pick_list"], f"{row['clip']}  ->  {d['pred']}")
        label.text = f"{SHORT.get(d['pred'], d['pred'])} {d['conf']:.2f}{mark}"
        print(f"{row['clip']}: 정답 {row['class']} | 최종 {g_pred.value} | 디폴트 {g_base.value}")

    with lock:
        first = mf[mf["clip"] == args.clip]
        if len(first):                                          # --clip 으로 처음 영상을 고른 경우
            r = first.iloc[0]
            g_split.value = next(k for k, v in SPLITS.items() if v == (r["split"], r["role"]))
            refresh_lists()
            g_class.value = r["class"]
            g_clip.options = state["clips"][r["class"]]
            g_clip.value = r["clip"]
        else:
            refresh_lists()
    print(f"브라우저에서 http://localhost:{server.get_port()} 을 열고 영상을 골라 보세요. (끝내기: Ctrl+C)")

    try:
        while True:
            with lock:
                if state["reload"]:
                    state["reload"] = False
                    load_current()
            d = state["data"]
            if d is None:
                time.sleep(0.1)
                continue
            if state["seek"] is not None:
                state["t"], state["seek"] = state["seek"], None
            t = state["t"]

            pts = d["views"][(g_mirror.value, g_up.value)][t].copy()
            if g_move.value:
                pts[:, 0] += d["shift"][t]
            base_col = GRAY if d["correct"] is None else (GREEN if d["correct"] else RED)
            in_input = t in d["picks"]
            vis.pose_points.colors = np.tile(WHITE if in_input else base_col, (33, 1))
            vis.pose_points.point_size = 0.05 if in_input else 0.03
            vis.pose_lines.colors = np.tile(base_col, (len(POSE_CONNECTIONS), 2, 1))
            vis._update_frame(pts)
            label.position = tuple(pts[0] + np.array([0, 0.25, 0]))

            k = sum(1 for p in d["pick_list"] if p <= t)
            g_step.value = (f"프레임 {t + 1}/{d['n']}  |  모델 입력 {k}/30"
                            + ("  ← 이 프레임을 봄" if in_input else ""))
            if g_showvid.value and d["video"]:
                g_video.image = d["video"][min(t, len(d["video"]) - 1)]

            if g_play.value:
                g_frame.value = t
                state["t"] = (t + 1) % d["n"]
            time.sleep(1 / (d["fps"] * g_speed.value))
    except KeyboardInterrupt:
        print("종료")


if __name__ == "__main__":
    main()
