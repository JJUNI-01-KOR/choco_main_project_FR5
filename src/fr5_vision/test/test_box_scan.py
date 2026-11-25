# box_scan 시험. 실행: python3 -m pytest src/fr5_vision/test/test_box_scan.py
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_vision.box_scan import CubeInfo, grip_flags, median_yaw, merge_frames   # noqa: E402
from fr5_vision.color_detector import Detection                                  # noqa: E402

K = np.array([[600.0, 0, 424.0], [0, 600.0, 240.0], [0, 0, 1]])
Z_TOP = 375.0           # 큐브 윗면까지 거리 → 바닥은 400


def det(label, x, y, yaw=0.0):
    return Detection(label, 0, 0, yaw, 1000.0, x=x, y=y, z=Z_TOP)


def test_median_yaw_handles_wrap():
    assert abs(abs(median_yaw([44.0, -44.0, 43.0])) - 44.0) < 1e-6
    assert abs(median_yaw([10.0, 12.0, 30.0]) - 12.0) < 1e-6


def test_merge_takes_median_and_drops_flicker():
    frames = [[det('red', 0, 0), det('blue', 100, 0)],
              [det('red', 2, 0)],
              [det('red', 1, 0), det('green', -100, 0)]]
    cubes = merge_frames(frames)
    assert [c.label for c in cubes] == ['red']          # 절반 넘게 보인 것만 남는다
    assert cubes[0].x == 1.0 and cubes[0].confidence == 1.0


def test_same_color_cubes_stay_separate():
    frames = [[det('red', 0, 0), det('red', 40, 0)]] * 3
    assert len(merge_frames(frames)) == 2


def test_lone_cube_is_free_on_both_axes():
    cube = grip_flags([CubeInfo('red', 0, 0, Z_TOP, 0.0)])[0]
    assert cube.grip_ok_0 and cube.grip_ok_90 and cube.blocked == [False] * 4


# 오른쪽(+x)에 붙은 큐브가 있으면 0° 축의 + 쪽만 막힌다. 90° 축으로는 잡을 수 있다.
def test_neighbor_blocks_one_side():
    cubes = grip_flags([CubeInfo('red', 0, 0, Z_TOP, 0.0), CubeInfo('blue', 30, 0, Z_TOP, 0.0)])
    assert cubes[0].blocked == [True, False, False, False]
    assert not cubes[0].grip_ok_0 and cubes[0].grip_ok_90


def test_gap_of_18mm_is_enough():
    far = grip_flags([CubeInfo('red', 0, 0, Z_TOP, 0.0), CubeInfo('blue', 25 + 19, 0, Z_TOP, 0.0)])
    near = grip_flags([CubeInfo('red', 0, 0, Z_TOP, 0.0), CubeInfo('blue', 25 + 16, 0, Z_TOP, 0.0)])
    assert far[0].grip_ok_0 and not near[0].grip_ok_0


def test_rotated_cube_uses_its_own_axes():
    # 45° 돌아간 큐브의 0° 축은 대각선 방향이다. 그 방향에 있는 큐브만 막는다.
    cubes = grip_flags([CubeInfo('red', 0, 0, Z_TOP, 45.0), CubeInfo('blue', 22, 22, Z_TOP, 45.0)])
    assert cubes[0].blocked[0] and not cubes[0].blocked[2] and not cubes[0].blocked[3]


# 깊이 영상: 바닥은 400, 벽(높이 30)은 370 으로 읽힌다. 벽이 +x 쪽 10 mm 옆에 있으면 그쪽이 막힌다.
# 20 mm 떨어져 있으면 틈(18 mm)이 충분하므로 막히지 않는다.
def test_depth_sees_wall_next_to_cube():
    for gap, expect in ((10.0, True), (20.0, False)):
        depth = np.full((480, 848), 400.0, np.float32)
        wall_u = int(round((12.5 + gap) * K[0, 0] / Z_TOP + K[0, 2]))
        depth[:, wall_u:] = 370.0
        cube = grip_flags([CubeInfo('red', 0, 0, Z_TOP, 0.0)], depth, K)[0]
        assert cube.blocked == [expect, False, False, False]


def test_depth_ignores_holes_and_own_side_face():
    depth = np.full((480, 848), 400.0, np.float32)
    depth[200:280, 380:470] = 0.0                       # 큐브 둘레 깊이를 못 읽음
    cube = grip_flags([CubeInfo('red', 0, 0, Z_TOP, 0.0)], depth, K)[0]
    assert cube.grip_ok_0 and cube.grip_ok_90
    # 화면 가운데에서 먼 큐브: 가운데 쪽(-x)에 자기 옆면이 높게 찍혀도 막힌 것으로 보지 않는다
    depth = np.full((480, 848), 400.0, np.float32)
    x = 150.0
    side_from = int(round((x - 12.5 - 9.0) * K[0, 0] / Z_TOP + K[0, 2]))
    side_to = int(round((x - 12.5) * K[0, 0] / Z_TOP + K[0, 2]))
    depth[:, side_from:side_to] = 385.0
    cube = grip_flags([CubeInfo('red', x, 0, Z_TOP, 0.0)], depth, K)[0]
    assert cube.grip_ok_0
