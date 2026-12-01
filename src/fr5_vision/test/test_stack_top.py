# 탑 윗면 중심·회전 시험 (김찬중, 12/01). 판 2 를 P_STACK2_PICKUP 에서 내려다본 가짜 depth + 색 사진.
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_vision.stack_height import stack_top     # noqa: E402

K = [[603.7, 0.0, 426.9], [0.0, 603.1, 253.2], [0.0, 0.0, 1.0]]     # 11/30 D435 컬러 848x480
PLATE = 303.0


def scene(layers, cx_mm=40.8, cy_mm=64.7, yaw=0.0, seed=0):
    """layers 층 탑. 윗면 중심을 카메라 기준 (cx_mm, cy_mm), 그림 기준 yaw° 로 놓는다. 반환: depth, bgr."""
    rng = np.random.default_rng(seed)
    h, w = 480, 848
    d = PLATE + rng.normal(0, 0.5, (h, w))
    d[:110, :] = 1700.0                                     # 판 밖
    bgr = np.full((h, w, 3), (150, 190, 215), np.uint8)    # 나무색 (채도 약 45)
    z = PLATE - 25.0 * layers
    u, v = cx_mm * K[0][0] / z + K[0][2], cy_mm * K[1][1] / z + K[1][2]
    side = 25.0 * K[0][0] / z
    box = cv2.boxPoints(((u, v), (side, side), yaw)).astype(np.int32)
    top = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(top, box, 255)
    # 옆면: 윗면을 원근 방향(바깥쪽)으로 조금 밀린 자리에 중간 높이로 (depth 만 쓰면 테두리가 흐려진다)
    side_face = np.roll(np.roll(top, -6, 0), -4, 1) & ~top
    d[side_face > 0] = z + 12.0
    d[top > 0] = z + rng.normal(0, 0.5, int((top > 0).sum()))
    bgr[(top > 0) | (side_face > 0)] = (200, 90, 20)       # 파란 큐브
    d[rng.random((h, w)) < 0.03] = 0                        # 값 없음
    return d, bgr


def test_center_matches_each_layer():
    for layers in (1, 2, 3):
        d, bgr = scene(layers, cx_mm=45.0, cy_mm=60.0, seed=layers)
        top = stack_top(d, K, bgr=bgr, roi=(150, 120, 848, 480))
        assert top is not None and top['by'] == 'color'
        assert abs(top['center_mm'][0] - 45.0) < 1.0 and abs(top['center_mm'][1] - 60.0) < 1.0, top
        assert abs(top['height'] - 25.0 * layers) <= 1.0
        assert abs(top['side_mm'] - 25.0) < 2.5


def test_yaw_is_read():
    for yaw in (-12.0, 0.0, 7.0):
        d, bgr = scene(2, yaw=yaw)
        top = stack_top(d, K, bgr=bgr, roi=(150, 120, 848, 480))
        diff = (top['yaw'] - yaw + 45.0) % 90.0 - 45.0
        assert abs(diff) < 1.5, (yaw, top['yaw'])


def test_depth_only_still_finds_center():
    d, _ = scene(1)
    top = stack_top(d, K, roi=(150, 120, 848, 480))
    assert top is not None and top['by'] == 'depth'
    assert abs(top['center_mm'][0] - 40.8) < 2.0 and abs(top['center_mm'][1] - 64.7) < 2.0


def test_empty_plate_gives_none():
    d, bgr = scene(0)
    d[:] = np.where(d > 1000, d, PLATE)
    assert stack_top(d, K, bgr=bgr, roi=(150, 120, 848, 480)) is None
