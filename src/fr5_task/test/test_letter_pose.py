# letter_pose 시험. 실행: python3 -m pytest src/fr5_task/test/test_letter_pose.py
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_task.letter_pose import (angle_diff, calibrate_cam_yaw, check_fingers_across_row,   # noqa: E402
                                  check_place_config, closing_axis_deg, finger_axis_deg,
                                  grasp_rz, image_up_to_base, nearest_equivalent, plan_grasp,
                                  plan_options, suggest_place_rz, upright_after_place)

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


def axis_gap(axis_deg, target_deg):
    """두 축(0~180) 사이 각도 차이 (0~90)."""
    d = abs(axis_deg - target_deg) % 180.0
    return min(d, 180.0 - d)


@pytest.mark.parametrize('up', [-90.0, -10.0, 33.0, 91.0, 170.0])
def test_plan_up_down_open_grasps_directly_along_letter_up(up):
    plan = plan_grasp(up, True, False, PLACE_RZ, FACE)
    assert not plan.regrasp
    assert axis_gap(closing_axis_deg(plan.final_rz, PLACE_RZ, FACE), up % 180.0) < 1e-6
    assert angle_diff(upright_after_place(up, plan.final_rz, PLACE_RZ), FACE) < 1e-6


@pytest.mark.parametrize('up', [-90.0, 0.0, 47.0, 135.0])
def test_plan_both_open_prefers_up_down_without_regrasp(up):
    plan = plan_grasp(up, True, True, PLACE_RZ, FACE)
    assert not plan.regrasp


@pytest.mark.parametrize('up', [-90.0, 0.0, 47.0, 135.0])
def test_plan_left_right_only_regrasps_then_places_upright(up):
    plan = plan_grasp(up, False, True, PLACE_RZ, FACE)
    assert plan.regrasp
    # 처음에는 글자 위쪽과 직각인 면(좌·우)을 잡는다
    assert axis_gap(closing_axis_deg(plan.first_rz, PLACE_RZ, FACE), up % 180.0) == pytest.approx(90.0)
    # 같은 rz 로 내려놓으면 큐브 방향이 그대로라서, 다시 잡는 rz 로 놓으면 글자가 선다
    assert angle_diff(upright_after_place(up, plan.final_rz, PLACE_RZ), FACE) < 1e-6
    assert axis_gap(closing_axis_deg(plan.final_rz, PLACE_RZ, FACE), up % 180.0) < 1e-6


def test_plan_left_right_picks_rz_near_current_wrist():
    up = 0.0
    final = grasp_rz(up, PLACE_RZ, FACE)
    a = plan_grasp(up, False, True, PLACE_RZ, FACE, ref_rz_deg=final + 80)
    b = plan_grasp(up, False, True, PLACE_RZ, FACE, ref_rz_deg=final - 80)
    assert angle_diff(a.first_rz, final + 90) < 1e-6
    assert angle_diff(b.first_rz, final - 90) < 1e-6


def test_plan_returns_none_when_both_axes_blocked():
    assert plan_grasp(0.0, False, False, PLACE_RZ, FACE) is None


# 11/25 실측 (권오민): P_BOX2_DROP rz -178.85 에서 손가락이 base x(0°)로 벌어지고, rz 를 + 로 돌리면 + 로 돈다
REF = dict(grip_axis_deg=0.0, ref_rz_deg=-178.85, turn_sign=1.0)


def test_current_slot_pose_closes_fingers_along_the_row():
    # 줄이 base x 방향이고 글자 위쪽이 -y 라서, 손가락은 y 축(90°)으로 닫혀야 한다.
    # 지금 P_SLOT1_1 의 rz(-179.656)는 x 축으로 닫혀 줄과 나란하다 → 옆 큐브와 부딪힌다.
    assert finger_axis_deg(-179.656, **REF) == pytest.approx(179.194, abs=0.01)
    assert check_fingers_across_row(-179.656, -90.0, **REF) is False
    with pytest.raises(ValueError, match='옆 큐브'):
        check_fingers_across_row(-179.656, -90.0, strict=True, **REF)


def test_suggested_place_rz_closes_across_the_row():
    a, b = suggest_place_rz(-90.0, **REF)
    assert sorted((a, b)) == [pytest.approx(-88.85), pytest.approx(91.15)]
    assert check_fingers_across_row(a, -90.0, **REF) and check_fingers_across_row(b, -90.0, **REF)


@pytest.mark.parametrize('up', [-90.0, -22.0, 40.0, 150.0])
@pytest.mark.parametrize('ref', [-178.8, 0.0, 90.0, 170.0])
def test_plan_keeps_the_place_rz_whatever_the_wrist_reference(up, ref):
    # 놓는 rz 가 180° 바뀌면 J6 한계 때문에 반대로 크게 돈다 (11/26 실물). 놓는 rz 는 고정하고 집는 rz 를 맞춘다
    plan = plan_grasp(up, True, False, PLACE_RZ, FACE, ref_rz_deg=ref)
    assert angle_diff(plan.place_rz, PLACE_RZ) < 1e-6
    assert angle_diff(upright_after_place(up, plan.final_rz, plan.place_rz), FACE) < 1e-6
    assert axis_gap(closing_axis_deg(plan.final_rz, PLACE_RZ, FACE), up % 180.0) < 1e-6


@pytest.mark.parametrize('up_down', [True, False])
def test_plan_options_end_with_the_flipped_grasp_as_a_fallback(up_down):
    # 손목 한계로 못 가는 각도에서만 쓰는 대체: 반대쪽에서 집고 놓는 rz 도 180° 바꾼다
    options = plan_options(-22.0, up_down, not up_down, PLACE_RZ, FACE, ref_rz_deg=-178.8)
    assert len(options) == (2 if up_down else 4)
    assert angle_diff(options[0].place_rz, PLACE_RZ) < 1e-6
    assert angle_diff(options[-1].place_rz, PLACE_RZ + 180.0) < 1e-6
    for plan in options:
        assert angle_diff(upright_after_place(-22.0, plan.final_rz, plan.place_rz), FACE) < 1e-6
        if not up_down:
            assert angle_diff(plan.first_rz, plan.final_rz) == pytest.approx(90.0)


def test_plan_without_reference_keeps_original_place_rz():
    plan = plan_grasp(-22.0, True, False, PLACE_RZ, FACE)
    assert plan.final_rz == pytest.approx(grasp_rz(-22.0, PLACE_RZ, FACE))
    assert plan.place_rz == pytest.approx(PLACE_RZ)


def test_plan_regrasp_also_uses_flipped_final_and_consistent_place_rz():
    plan = plan_grasp(-22.0, False, True, PLACE_RZ, FACE, ref_rz_deg=-178.8)
    assert plan.regrasp
    assert angle_diff(upright_after_place(-22.0, plan.final_rz, plan.place_rz), FACE) < 1e-6
    assert angle_diff(plan.first_rz, plan.final_rz) == pytest.approx(90.0)
