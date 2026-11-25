# cam_map 시험. 실행: python3 -m pytest src/fr5_task/test/test_cam_map.py
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_task import cam_map                                                # noqa: E402

# 시험용 참값: 카메라가 손목에 -90° 돌아가 붙어 있고 좌우가 뒤집힌 경우
A_TRUE = [[0.0, -1.0], [-1.0, 0.0]]
T_TRUE = [12.0, -55.0]


# 참값으로 카메라 좌표를 만든다: base 에서 (ox, oy) 떨어진 큐브가 카메라에 보이는 자리.
def cam_of(ox, oy):
    # [ox, oy] = A · [x, y] + T  →  A 가 자기 자신의 역행렬이다
    dx, dy = ox - T_TRUE[0], oy - T_TRUE[1]
    return (A_TRUE[0][0] * dx + A_TRUE[0][1] * dy, A_TRUE[1][0] * dx + A_TRUE[1][1] * dy)


def test_fit_recovers_transform():
    samples = [(*cam_of(ox, oy), ox, oy) for ox, oy in ((0, 0), (50, 0), (0, 50), (-50, -50))]
    A, T, err = cam_map.fit(samples)
    assert err < 1e-6
    for i in range(2):
        assert abs(T[i] - T_TRUE[i]) < 1e-6
        for j in range(2):
            assert abs(A[i][j] - A_TRUE[i][j]) < 1e-6


def test_fit_needs_three_points():
    try:
        cam_map.fit([(0, 0, 0, 0), (1, 0, 1, 0)])
    except ValueError:
        return
    raise AssertionError('ValueError 가 나야 한다')


def test_to_base_adds_tcp_position():
    x, y = cam_map.to_base(cam_of(30, -20), (-236.0, -490.0), A_TRUE, T_TRUE)
    assert abs(x - (-206.0)) < 1e-6 and abs(y - (-510.0)) < 1e-6


# 그림에서 오른쪽(0°)은 이 변환에서 base 의 -y 방향(-90°)이다.
def test_angle_to_base_follows_transform():
    assert abs(cam_map.angle_to_base(0.0, A_TRUE) - (-90.0)) < 1e-6
    assert abs(abs(cam_map.angle_to_base(90.0, A_TRUE)) - 180.0) < 1e-6      # 180° 와 -180° 는 같은 방향
    # 좌우가 뒤집힌 변환이라 그림에서 +20° 는 base 에서 -20° 다
    turn = cam_map.angle_to_base(20.0, A_TRUE) - cam_map.angle_to_base(0.0, A_TRUE)
    assert abs((turn + 180) % 360 - 180 - (-20.0)) < 1e-6


def test_fold_keeps_angle_within_45():
    assert cam_map.fold(50.0) == -40.0
    assert cam_map.fold(-50.0) == 40.0
    assert math.isclose(cam_map.fold(10.0), 10.0)
