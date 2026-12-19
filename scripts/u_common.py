"""
u_common.py  -  업그레이드 파이프라인(u0~u3)이 같이 쓰는 함수 모음

  1) 키포인트 불러오기 : 포즈가 안 잡힌 프레임을 보간해서 시간축을 맞춘다
  2) 전처리            : 흔들림 줄이기, 골반 중심 정렬, 몸 크기 정규화, 몸 방향 정렬
  3) 특징 만들기       : 좌표 + 속도 + 관절 각도 + 손 거리 + 화면상 이동
  4) 모델              : 1D-CNN, RNN/LSTM/GRU (MLP는 제공된 p3_train_mlp.py 의 ActionMLP를 그대로 사용)
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent

# ----------------------------------------------------------------------------
# MediaPipe Pose 관절 번호 (33개 중 자주 쓰는 것)
# ----------------------------------------------------------------------------
NOSE = 0
L_SHO, R_SHO = 11, 12
L_ELB, R_ELB = 13, 14
L_WRI, R_WRI = 15, 16
L_HIP, R_HIP = 23, 24
L_KNE, R_KNE = 25, 26
L_ANK, R_ANK = 27, 28

# 행동 구분에 쓰는 관절 17개: 코 + 팔 6개 + 골반/다리/발 10개
# (눈·귀·입 1~10번, 손가락 17~22번은 작고 잘 흔들려서 뺀다)
USE_JOINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]

# 좌우 대칭 관절 쌍 (좌우 반전 증강에 사용)
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
            (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]


# ----------------------------------------------------------------------------
# 1) 불러오기
# ----------------------------------------------------------------------------
def load_clip(path):
    """
    u1이 저장한 npz 하나를 읽는다.
    반환: dict(world=(T,33,3), image=(T,33,3), vis=(T,33), fps, detect_ratio)
          포즈가 한 번도 안 잡힌 영상이면 None

    제공 코드(p1)는 포즈가 안 잡힌 프레임을 그냥 건너뛰어서 시간이 압축된다.
    여기서는 원래 프레임 번호 자리에 선형 보간으로 채워 넣는다.
    """
    z = np.load(path, allow_pickle=True)
    data = z["data"]
    if data.size == 0:
        return None

    data = data.astype(np.float64)
    k = len(data) // 33                                  # 포즈가 잡힌 프레임 수
    frames = data[:, 0].reshape(k, 33)[:, 0].astype(int)  # 잡힌 프레임의 원래 번호
    world = data[:, 2:5].reshape(k, 33, 3)
    vis = data[:, 5].reshape(k, 33)
    image = z["image"].astype(np.float64) if "image" in z else np.zeros_like(world)

    n_frames = int(z["n_frames"]) if "n_frames" in z else int(frames.max()) + 1
    fps = float(z["fps"]) if "fps" in z else 30.0

    full_t = np.arange(n_frames)
    world = _interp_time(full_t, frames, world)
    image = _interp_time(full_t, frames, image)
    vis = _interp_time(full_t, frames, vis[..., None])[..., 0]

    return dict(world=world, image=image, vis=vis, fps=fps,
                detect_ratio=k / max(n_frames, 1))


def _interp_time(full_t, known_t, values):
    """values (K, J, C) 를 시간축 full_t 길이로 선형 보간."""
    k, j, c = values.shape
    flat = values.reshape(k, j * c)
    out = np.empty((len(full_t), j * c))
    for d in range(j * c):
        out[:, d] = np.interp(full_t, known_t, flat[:, d])
    return out.reshape(len(full_t), j, c)


# ----------------------------------------------------------------------------
# 2) 전처리
# ----------------------------------------------------------------------------
def smooth(seq, win=5):
    """시간 방향 이동평균. 프레임마다 튀는 떨림(jitter)을 줄인다."""
    if win <= 1 or len(seq) < win:
        return seq
    pad = win // 2
    padded = np.concatenate([seq[:1].repeat(pad, 0), seq, seq[-1:].repeat(pad, 0)], 0)
    csum = np.cumsum(np.concatenate([np.zeros_like(padded[:1]), padded], 0), 0)
    return (csum[win:] - csum[:-win]) / win


def normalize_body(world, align_rotation=True, scale=True):
    """
    world: (T,33,3)  ->  사람 크기·위치·방향 차이를 없앤 좌표 (T,33,3)

      - 위치: 골반 중심을 원점으로
      - 크기: 몸통 길이(어깨 중심~골반 중심)의 평균으로 나눔 -> 키가 달라도 같은 값
      - 방향: 구간 평균 골반 방향이 x축을 향하도록 세로축(y) 기준으로 회전
              -> 카메라가 옆에서 찍든 앞에서 찍든 비슷한 값
    """
    seq = world.copy()
    hip = (seq[:, L_HIP] + seq[:, R_HIP]) / 2
    seq = seq - hip[:, None, :]

    sho = (seq[:, L_SHO] + seq[:, R_SHO]) / 2
    torso = np.linalg.norm(sho, axis=1).mean()          # 골반이 원점이므로 어깨 중심의 길이
    if scale:
        seq = seq / max(torso, 1e-6)

    if align_rotation:
        d = (seq[:, L_HIP] - seq[:, R_HIP]).mean(0)      # 오른쪽 골반 -> 왼쪽 골반
        angle = np.arctan2(d[2], d[0])                   # xz 평면에서의 각도
        seq = rotate_y(seq, angle)
    return seq


def rotate_y(seq, angle):
    """세로축(y) 기준으로 angle 라디안만큼 회전."""
    c, s = np.cos(angle), np.sin(angle)
    out = seq.copy()
    out[..., 0] = c * seq[..., 0] + s * seq[..., 2]
    out[..., 2] = -s * seq[..., 0] + c * seq[..., 2]
    return out


# ----------------------------------------------------------------------------
# 3) 특징
# ----------------------------------------------------------------------------
def joint_angle(a, b, c):
    """관절 b에서 a-b-c 가 이루는 각도(라디안). 입력은 (T,3)."""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-8)
    return np.arccos(np.clip(cos, -1, 1))


def angles_and_distances(seq):
    """관절 각도 8개 + 손 거리 5개. 좌표가 아니라 '몸의 모양'이라서 카메라 방향이 달라도 같은 값이다."""
    ang = np.stack([
        joint_angle(seq[:, L_SHO], seq[:, L_ELB], seq[:, L_WRI]),      # 팔꿈치 (좌, 우)
        joint_angle(seq[:, R_SHO], seq[:, R_ELB], seq[:, R_WRI]),
        joint_angle(seq[:, L_HIP], seq[:, L_SHO], seq[:, L_ELB]),      # 어깨: 팔을 얼마나 들었나
        joint_angle(seq[:, R_HIP], seq[:, R_SHO], seq[:, R_ELB]),
        joint_angle(seq[:, L_SHO], seq[:, L_HIP], seq[:, L_KNE]),      # 골반: 허리를 얼마나 숙였나
        joint_angle(seq[:, R_SHO], seq[:, R_HIP], seq[:, R_KNE]),
        joint_angle(seq[:, L_HIP], seq[:, L_KNE], seq[:, L_ANK]),      # 무릎
        joint_angle(seq[:, R_HIP], seq[:, R_KNE], seq[:, R_ANK]),
    ], axis=1)
    hip = (seq[:, L_HIP] + seq[:, R_HIP]) / 2
    dist = np.stack([
        np.linalg.norm(seq[:, L_WRI] - seq[:, R_WRI], axis=1),         # 양손 사이
        np.linalg.norm(seq[:, L_WRI] - hip, axis=1),                   # 손-골반
        np.linalg.norm(seq[:, R_WRI] - hip, axis=1),
        np.linalg.norm(seq[:, L_WRI] - seq[:, NOSE], axis=1),          # 손-코
        np.linalg.norm(seq[:, R_WRI] - seq[:, NOSE], axis=1),
    ], axis=1)
    return ang, dist


def root_velocity(image):
    """화면에서 골반이 움직인 속도 2개 (몸통 길이 단위). MediaPipe 3D 좌표는 골반이 항상 원점이라 따로 구한다."""
    hip_img = (image[:, L_HIP, :2] + image[:, R_HIP, :2]) / 2          # 화면 좌표(0~1)
    sho_img = (image[:, L_SHO, :2] + image[:, R_SHO, :2]) / 2
    body_px = np.linalg.norm(sho_img - hip_img, axis=1).mean()         # 화면에서의 몸통 길이
    return np.diff(hip_img, axis=0, prepend=hip_img[:1]) / max(body_px, 1e-6) * 10


def compact_features(world, image, use_root=True):
    """
    좌표를 쓰지 않고 '몸의 모양과 움직임'만 숫자 20개로 요약한 특징 (L, 20).

      각도 8 : 팔꿈치, 어깨, 골반, 무릎 (좌우)
      거리 5 : 양손 사이, 손-골반, 손-코
      높이 2 : 손목이 골반보다 얼마나 높은가 (좌우)
      다리 2 : 발목 사이 거리, 두 발목의 높이 차이 (걸음을 떼는가)
      몸통 1 : 몸통이 세로축에서 기울어진 각도 (숙였는가)
      이동 2 : 화면에서 골반이 움직인 속도
    길이는 모두 몸통 길이로 나눠서 키가 달라도 같은 값이 된다.
    """
    seq = normalize_body(world, align_rotation=False, scale=True)
    ang, dist = angles_and_distances(seq)
    sho = (seq[:, L_SHO] + seq[:, R_SHO]) / 2                          # 골반이 원점이므로 몸통 벡터
    height = np.stack([seq[:, L_WRI, 1], seq[:, R_WRI, 1]], axis=1)
    legs = np.stack([np.linalg.norm(seq[:, L_ANK] - seq[:, R_ANK], axis=1),
                     seq[:, L_ANK, 1] - seq[:, R_ANK, 1]], axis=1)
    lean = np.arccos(np.clip(sho[:, 1] / (np.linalg.norm(sho, axis=1) + 1e-8), -1, 1))[:, None]
    parts = [ang, dist, height, legs, lean]
    if use_root:                                       # --no_root 로 빼고 비교할 수 있게
        parts.append(root_velocity(image))
    return np.concatenate(parts, axis=1).astype(np.float32)


def motion_summary(world, image):
    """
    구간 전체를 요약한 값 2개를 모든 프레임에 똑같이 붙인다 (L, 2).

      걸음 : 발목 사이 거리의 표준편차 (구간 안에서 걸음을 뗐으면 커진다)
      이동 : 구간의 처음과 끝 사이에 골반이 화면에서 옮겨 간 거리 (몸통 길이 단위)

    프레임별 값만으로는 모델이 "구간 안에서 발이 움직였는가"를 스스로 계산해야 하는데,
    진단(UPGRADE_LOG 파트 3.2)에서 이 값 하나가 UsingTheDrill / MoveForward 를 98% 갈랐기 때문에 직접 넣어 준다.
    """
    seq = normalize_body(world, align_rotation=False, scale=True)
    step = np.linalg.norm(seq[:, L_ANK] - seq[:, R_ANK], axis=1).std()
    hip_img = (image[:, L_HIP, :2] + image[:, R_HIP, :2]) / 2
    sho_img = (image[:, L_SHO, :2] + image[:, R_SHO, :2]) / 2
    body_px = np.linalg.norm(sho_img - hip_img, axis=1).mean()
    moved = np.linalg.norm(hip_img[-1] - hip_img[0]) / max(body_px, 1e-6)
    return np.tile([step, moved], (len(world), 1))


def arm_swing(world):
    """
    팔을 얼마나 흔드는지 요약한 값 2개를 모든 프레임에 똑같이 붙인다 (L, 2).

      어깨에서 본 손목 위치가 구간 안에서 얼마나 퍼져 있는가 (x, y, z 분산의 합에 루트, 몸통 길이 단위).
      두 팔 중 더 많이 흔든 쪽, 덜 흔든 쪽 순서로 넣는다 (어느 손에 드릴을 들었는지는 영상마다 다르므로).

    WalkingWithDrill 과 Walking 을 가르려고 넣었다: 드릴을 내려 들고 걸으면 손목 높이는 같지만
    팔을 덜 흔든다는 것이 진단에서 보였다 (UPGRADE_LOG 파트 10.1: 넣어 봤지만 나빠져서 최종 모델에는 쓰지 않는다).
    """
    seq = normalize_body(world, align_rotation=False, scale=True)
    left = np.sqrt((seq[:, L_WRI] - seq[:, L_SHO]).var(axis=0).sum())
    right = np.sqrt((seq[:, R_WRI] - seq[:, R_SHO]).var(axis=0).sum())
    return np.tile([max(left, right), min(left, right)], (len(world), 1))


def make_features(world, image, mode="full", use_velocity=True, use_angles=True,
                  use_root=True, align_rotation=True, scale=True, joints="body", extra=()):
    """
    한 구간 (L,33,3) -> 특징 (L, F)

    mode="raw"     : 원본 좌표 그대로                        <- 제공 코드와 같은 입력
    mode="norm"    : 골반 중심·몸통 길이·몸 방향으로 정규화한 좌표
    mode="full"    : 정규화 좌표 + 아래 특징 전부
    mode="compact" : 좌표 없이 각도·거리·높이·다리·이동만 20개 (compact_features)
    joints         : "all" 33개 관절(99) / "body" 얼굴·손가락을 뺀 17개(51)
    extra          : raw / norm 좌표에 골라서 덧붙일 특징 (실험에서 하나씩 넣어 보려고 분리)
        "vel"  속도   : 좌표의 프레임 간 차이 (움직임의 빠르기와 방향)
        "ang"  각도 8 + 거리 5 (angles_and_distances)
        "root" 이동 2 : 화면에서 골반이 움직인 속도 (root_velocity)
        "sum"  요약 2 : 구간 전체의 걸음·이동 요약 (motion_summary, compact 에서만)
        "swing" 요약 2 : 구간 전체의 팔 흔들림 (arm_swing, compact 에서만)
    """
    if mode == "compact":
        feat = compact_features(world, image, use_root)
        if "sum" in extra:                             # 구간 요약값 2개를 덧붙인다
            feat = np.concatenate([feat, motion_summary(world, image)], axis=1).astype(np.float32)
        if "swing" in extra:                           # 팔 흔들림 요약값 2개를 덧붙인다
            feat = np.concatenate([feat, arm_swing(world)], axis=1).astype(np.float32)
        return feat

    use = USE_JOINTS if joints == "body" else list(range(33))     # 관절 17개 또는 33개 전부
    extra = set(extra)
    if mode == "full":
        extra = {name for name, on in (("vel", use_velocity), ("ang", use_angles), ("root", use_root)) if on}

    seq = world if mode == "raw" else normalize_body(world, align_rotation, scale)
    parts = [seq[:, use].reshape(len(seq), -1)]

    if "vel" in extra:
        vel = np.diff(parts[0], axis=0, prepend=parts[0][:1])
        parts.append(vel * 10)                           # 좌표와 크기를 비슷하게
    if "ang" in extra:
        parts += list(angles_and_distances(seq))
    if "root" in extra:
        parts.append(root_velocity(image))

    return np.concatenate(parts, axis=1).astype(np.float32)


def mirror_clip(world, image):
    """좌우 반전 증강: x 부호를 뒤집고 왼쪽/오른쪽 관절을 서로 바꾼다."""
    w, im = world.copy(), image.copy()
    w[..., 0] *= -1
    im[..., 0] = 1 - im[..., 0]
    for a, b in LR_PAIRS:
        w[:, [a, b]] = w[:, [b, a]]
        im[:, [a, b]] = im[:, [b, a]]
    return w, im


# ----------------------------------------------------------------------------
# 4) 모델  (MLP 는 제공된 p3_train_mlp.py 의 ActionMLP 를 그대로 쓴다)
# ----------------------------------------------------------------------------
class TemporalCNN(nn.Module):
    """
    1D-CNN: 수업의 CNN(이미지의 가로·세로 방향 합성곱)을 시간 방향 한 줄로 바꾼 것.
    필터가 "연속한 5프레임"을 한 번에 보고 지나가므로 짧은 움직임 패턴을 찾는다.

    입력 (B, L=30, F)
      -> Conv1d(F->64, k=5, p=2) + ReLU     길이 30  ((30 + 2*2 - 5)/1 + 1 = 30)
      -> MaxPool1d(2)                        길이 15
      -> Conv1d(64->64, k=5, p=2) + ReLU    길이 15
      -> 시간 평균                           (B, 64)
      -> Dropout -> Linear(64 -> 클래스 수)
    """

    def __init__(self, n_features, num_classes, hidden=64, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(n_features, hidden, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.pool = nn.MaxPool1d(2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        h = x.transpose(1, 2)                  # Conv1d 는 (B, 채널=F, 길이=L) 순서를 받는다
        h = self.pool(self.relu(self.conv1(h)))
        h = self.relu(self.conv2(h))
        h = h.mean(dim=2)                      # 시간 평균 -> (B, hidden)
        return self.fc(self.dropout(h))


class RecurrentClassifier(nn.Module):
    """
    순환 모델(RNN / LSTM / GRU) + 선형층.  수업의 "simpleRNN + MLP" 구조.
    프레임을 1번부터 30번까지 순서대로 읽고, 마지막 시점의 hidden state 로 분류한다.

    입력 (B, L=30, F) -> 순환층(hidden) -> 마지막 시점 h_30 (B, hidden)
                      -> Dropout -> Linear(hidden -> 클래스 수)
    """

    def __init__(self, kind, n_features, num_classes, hidden=64, dropout=0.3):
        super().__init__()
        layer = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.rnn = layer(input_size=n_features, hidden_size=hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        output, _ = self.rnn(x)                # output: 모든 시점의 hidden state (B, L, hidden)
        last = output[:, -1]                   # 마지막 시점만 사용
        return self.fc(self.dropout(last))


def build_model(name, seq_len, n_features, num_classes, dropout=0.3, hidden=64):
    if name == "cnn":
        return TemporalCNN(n_features, num_classes, dropout=dropout)
    if name in ("rnn", "lstm", "gru"):
        return RecurrentClassifier(name, n_features, num_classes, hidden=hidden, dropout=dropout)
    raise ValueError(name)
