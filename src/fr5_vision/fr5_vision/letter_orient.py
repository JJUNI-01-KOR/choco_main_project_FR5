"""글자 큐브 윗면의 "글자 위쪽" 방향 (김예은).

YOLO-OBB 의 각도는 90° 마다 같은 박스라서 (xywhr 의 r 은 90° 단위가 모호하다) 글자가 어느 쪽을
보고 있는지 알 수 없다. 그래서 박스 안을 똑바로 편 사진(크롭)을 만들고, 작은 분류 모델이
"시계 방향으로 90° 를 몇 번 돌리면 글자가 바로 서는가" (k = 0~3) 를 답한다.

  crop_cube      : OBB 박스 → 정사각형 크롭 (크롭 x 축 = 박스 w 방향, y 축 = h 방향)
  predict_k      : 크롭 → k (모델 필요, torch 는 이 함수 안에서만 import)
  up_angle_deg   : (r, k) → 사진 좌표에서 글자 위쪽이 가리키는 각도 [deg]. atan2(y 아래, x)
  up_vector_in_crop : k → 크롭 좌표에서 글자 위쪽 벡터

사진 각도 → base 각도 변환과 집는 손목 각도는 fr5_task/letter_pose.py 가 맡는다.
학습·라벨링은 tools/yolo/11_orient_label.py, 12_train_orient.py.
"""
import math

import cv2
import numpy as np

CROP = 96           # 모델 입력 크기 [px]
PAD = 1.15          # 박스보다 조금 넓게 자른다 (비율)


def crop_cube(bgr, xywhr, size=CROP, pad=PAD):
    """OBB (cx, cy, w, h, r[rad]) 안쪽을 size x size 로 편다. 크롭 x 축 = (cos r, sin r)."""
    cx, cy, w, h, r = xywhr
    side = max(w, h) * pad
    k = side / size
    ux, uy = math.cos(r), math.sin(r)
    vx, vy = -math.sin(r), math.cos(r)
    half = size / 2.0
    # dst(x, y) → src: 중심 + (x-half)*k*u + (y-half)*k*v
    m = np.array([[k * ux, k * vx, cx - half * k * (ux + vx)],
                  [k * uy, k * vy, cy - half * k * (uy + vy)]], np.float32)
    return cv2.warpAffine(bgr, m, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def up_vector_in_crop(k):
    """크롭을 시계 방향으로 k 번 90° 돌리면 글자가 선다 → 크롭에서 글자 위쪽 벡터 (x, y 아래)."""
    x, y = 0, -1
    for _ in range(k % 4):
        x, y = y, -x        # 화면에서 반시계 90°
    return (x, y)


def up_angle_deg(r, k):
    """사진 좌표(y 아래)에서 글자 위쪽이 가리키는 각도 [deg]."""
    cx_, cy_ = up_vector_in_crop(k)
    ux, uy = math.cos(r), math.sin(r)
    vx, vy = -math.sin(r), math.cos(r)
    return math.degrees(math.atan2(cx_ * uy + cy_ * vy, cx_ * ux + cy_ * vx))


def combine_tta(probs):
    """입력을 시계로 j 번(0~3) 돌려 넣은 네 번의 확률 → 원래 크롭의 k 확률.

    j 번 돌린 입력의 답이 k_j 면 원래 크롭은 (k_j + j) % 4 번 돌려야 선다.
    """
    out = np.zeros(4)
    for j, p in enumerate(probs):
        for kj in range(4):
            out[(kj + j) % 4] += p[kj]
    return out / len(probs)


class OrientNet:
    """크롭 → k 분류기. 학습 도구(12_train_orient.py)와 같은 구조를 쓴다."""

    @staticmethod
    def build():
        import torch.nn as nn

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))
        return nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 96),
                             nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2),
                             nn.Linear(96, 4))


def to_tensor(crops_bgr):
    """크롭 목록 → (N, 1, CROP, CROP) float. 밝기 차이를 줄이려고 장마다 평균 0·분산 1."""
    import torch
    arr = []
    for c in crops_bgr:
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32)
        arr.append((g - g.mean()) / (g.std() + 1e-3))
    return torch.from_numpy(np.stack(arr))[:, None]


def load_model(path, device='cpu'):
    import torch
    net = OrientNet.build()
    net.load_state_dict(torch.load(path, map_location=device))
    return net.to(device).eval()


def predict_k(net, crop_bgr, device='cpu'):
    """크롭 한 장 → (k, 확신도). 네 방향으로 돌려 넣은 답을 합친다."""
    import torch
    views = [np.ascontiguousarray(np.rot90(crop_bgr, -j)) for j in range(4)]
    with torch.no_grad():
        p = torch.softmax(net(to_tensor(views).to(device)), dim=1).cpu().numpy()
    merged = combine_tta(list(p))
    k = int(np.argmax(merged))
    return k, float(merged[k])
