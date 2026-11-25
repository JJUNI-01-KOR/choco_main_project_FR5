# letter_orient 기하 시험. 모델 없이, 비대칭 무늬를 돌려 붙인 가짜 사진으로 확인한다.
# 실행: python3 -m pytest src/fr5_vision/test/test_letter_orient.py
import math
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_vision.letter_orient import (combine_tta, crop_cube, up_angle_deg,   # noqa: E402
                                      up_vector_in_crop)

S = 96


def upright_pattern():
    """위쪽이 어디인지 분명한 비대칭 무늬 (F 와 위쪽 점)."""
    img = np.full((S, S), 235, np.uint8)
    cv2.putText(img, 'F', (22, 74), cv2.FONT_HERSHEY_SIMPLEX, 2.4, 0, 6)
    cv2.circle(img, (80, 12), 6, 0, -1)
    return img


def scene(angle_ccw_deg, center=(200, 160)):
    """무늬를 화면에서 반시계로 angle 만큼 돌려 붙인 사진."""
    canvas = np.full((320, 400), 235, np.uint8)
    pat = upright_pattern()
    m = cv2.getRotationMatrix2D((S / 2, S / 2), angle_ccw_deg, 1.0)
    m[:, 2] += (center[0] - S / 2, center[1] - S / 2)
    cv2.warpAffine(pat, m, (400, 320), canvas, borderMode=cv2.BORDER_TRANSPARENT)
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)


def expected_up_deg(angle_ccw_deg):
    a = math.radians(angle_ccw_deg)
    return math.degrees(math.atan2(-math.cos(a), -math.sin(a)))     # 화면 좌표(y 아래)


def oracle_k(crop):
    """기준 무늬와 가장 닮게 만드는 시계 방향 90° 회전 횟수 (모델 대신 쓰는 정답)."""
    ref = cv2.resize(upright_pattern(), (crop.shape[1], crop.shape[0])).astype(np.float32)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    errs = [np.abs(np.rot90(gray, -k) - ref).mean() for k in range(4)]
    return int(np.argmin(errs))


def angle_diff(a, b):
    return abs((a - b + 180) % 360 - 180)


@pytest.mark.parametrize('angle', [0, 30, 90, 137, 200, 271, 340])
@pytest.mark.parametrize('obb_flip', [0, 1, 2, 3])      # OBB 각도는 90° 단위로 모호하다
def test_up_angle_matches_known_rotation(angle, obb_flip):
    img = scene(angle)
    r = math.radians(-angle) + obb_flip * math.pi / 2
    crop = crop_cube(img, (200, 160, S, S, r), size=S)
    k = oracle_k(crop)
    assert angle_diff(up_angle_deg(r, k), expected_up_deg(angle)) < 2.0


def test_up_vector_in_crop():
    assert up_vector_in_crop(0) == (0, -1)
    assert up_vector_in_crop(1) == (-1, 0)      # 시계로 한 번 돌려 세우려면 글자 위쪽은 왼쪽
    assert up_vector_in_crop(2) == (0, 1)
    assert up_vector_in_crop(3) == (1, 0)


def test_combine_tta_agrees_on_consistent_votes():
    # 입력을 시계로 j 번 돌려 넣었을 때 모델이 (4-j)%4 라고 답했다면 원래 정답은 0
    probs = []
    for j in range(4):
        p = np.zeros(4)
        p[(0 - j) % 4] = 1.0
        probs.append(p)
    out = combine_tta(probs)
    assert int(np.argmax(out)) == 0 and out[0] == pytest.approx(1.0)
