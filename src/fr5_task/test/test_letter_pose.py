# letter_pose 시험. 실행: python3 -m pytest src/fr5_task/test/test_letter_pose.py
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_task.letter_pose import (angle_diff, calibrate_cam_yaw, check_place_config,   # noqa: E402
                                  grasp_rz, image_up_to_base, nearest_equivalent,
                                  upright_after_place)

PLACE_RZ = -179.656     # P_SLOT1_1 의 rz
FACE = 90.0             # 글자 위쪽이 base +y 를 향하게 (예시)


def test_image_up_to_base_clockwise_in_image_is_clockwise_in_base():
    # 카메라 x 축이 base +x, 사진에서 위쪽(-y)을 보는 글자 → base +y
    assert angle_diff(image_up_to_base(-90.0, cam_x_base_deg=0.0), 90.0) < 1e-6
    # 사진에서 오른쪽(+x)을 보면 base +x
    assert angle_diff(image_up_to_base(0.0, 0.0), 0.0) < 1e-6
    # 사진에서 아래쪽(+y 아래)은 base -y
    assert angle_diff(image_up_to_base(90.0, 0.0), -90.0) < 1e-6


def test_calibrate_cam_yaw_round_trip():
    cam = 37.0
    theta_img = -20.0
    up_base = image_up_to_base(theta_img, cam)
    assert angle_diff(calibrate_cam_yaw(theta_img, up_base), cam) < 1e-6


@pytest.mark.parametrize('seed', range(20))
def test_grasp_then_place_puts_letter_up_on_face(seed):
    rng = random.Random(seed)
    cube_edge = rng.uniform(-45, 45)                  # 큐브가 놓인 각도
    up = cube_edge + 90 * rng.randint(0, 3)           # 글자 위쪽은 모서리 중 하나
    rz = grasp_rz(up, PLACE_RZ, FACE)
    assert angle_diff(upright_after_place(up, rz, PLACE_RZ), FACE) < 1e-6
    # 손가락이 큐브 모서리와 나란히 닫힌다: rz - 글자 위쪽 이 90° 의 배수 (P_SLOT1_1 의 rz 가
    # 90° 배수에서 0.344° 어긋나 있어서 그만큼은 허용)
    off = (rz - up) % 90.0
    assert min(off, 90.0 - off) < 0.5


def test_check_place_config_requires_multiple_of_90():
    assert check_place_config(-179.656, 90.0) is True       # 0.344° 어긋남, 허용 오차(2°) 안
    assert check_place_config(-179.656, 45.0) is False
    with pytest.raises(ValueError):
        check_place_config(0.0, 45.0, strict=True)


def test_nearest_equivalent_keeps_within_wrist_range():
    assert nearest_equivalent(-170.0, ref=170.0) == pytest.approx(190.0)
    assert nearest_equivalent(10.0, ref=-10.0) == pytest.approx(10.0)
