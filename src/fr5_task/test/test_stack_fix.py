# 탑 정렬 보정(stack_fix) 시험 (김찬중, 12/01). 실행: python3 -m pytest src/fr5_task/test/test_stack_fix.py
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_task.stack_fix import stack_fix     # noqa: E402

A = [[-1.0082, -0.0684], [-0.0803, 0.9878]]
PTS = {'STACK_CAM_A': A, 'STACK_REF_CAM_MM': [40.8, 64.7], 'STACK_REF_YAW_IMG': 0.0,
       'GRIP_TURN_SIGN': 1, 'STACK_FIX_MAX_MM': 8, 'STACK_FIX_MAX_DEG': 10}


def top(x=40.8, y=64.7, yaw=0.0, height=25.0):
    return dict(center_mm=(x, y), yaw=yaw, height=height, side_mm=25.0, n=2000, by='color')


def quiet(*_):
    pass


def test_no_offset_when_cube_is_at_reference():
    dx, dy, drz = stack_fix(top(), 2, PTS, log=quiet)
    assert abs(dx) < 1e-9 and abs(dy) < 1e-9 and abs(drz) < 1e-9


def test_camera_offset_goes_through_matrix():
    # 카메라 x +3 mm → base 로 A 의 첫 열만큼
    dx, dy, _ = stack_fix(top(x=43.8), 2, PTS, log=quiet)
    assert abs(dx - 3 * A[0][0]) < 1e-6 and abs(dy - 3 * A[1][0]) < 1e-6


def test_rotation_follows_base_angle_and_turn_sign():
    _, _, drz = stack_fix(top(yaw=4.0), 2, PTS, log=quiet)
    # A 는 좌우가 뒤집힌 행렬(det < 0)이라 그림에서 + 로 돈 것이 base 에서는 - 로 돈 것이다
    assert -4.5 < drz < -3.5
    _, _, drz_flip = stack_fix(top(yaw=4.0), 2, dict(PTS, GRIP_TURN_SIGN=-1), log=quiet)
    assert abs(drz + drz_flip) < 1e-9


def test_yaw_can_be_turned_off():
    _, _, drz = stack_fix(top(yaw=4.0), 2, dict(PTS, STACK_FIX_USE_YAW=False), log=quiet)
    assert drz == 0.0


def test_rejects_wrong_height_and_large_offset():
    assert stack_fix(top(height=50.0), 2, PTS, log=quiet) is None       # 2층을 놓을 때 아래는 25 mm 여야
    assert stack_fix(top(x=52.0), 2, PTS, log=quiet) is None            # 11 mm 밀림 > 8
    assert stack_fix(None, 3, PTS, log=quiet) is None


def test_large_rotation_keeps_position_only():
    fix = stack_fix(top(x=42.8, yaw=20.0), 3, dict(PTS), log=quiet)
    assert fix is None or fix[2] == 0.0      # 3층: 높이 25 ≠ 50 → None
    dx, dy, drz = stack_fix(top(x=42.8, yaw=20.0, height=50.0), 3, PTS, log=quiet)
    assert drz == 0.0 and abs(dx) > 1.0


def test_missing_calibration_means_no_fix():
    # 다른 points 파일을 쓰거나 값을 비워 둔 경우: 큐브를 쥔 채 예외로 죽지 않고 티칭값으로 놓는다
    for key in ('STACK_CAM_A', 'STACK_REF_CAM_MM'):
        assert stack_fix(top(x=43.0), 2, {k: v for k, v in PTS.items() if k != key}, log=quiet) is None
