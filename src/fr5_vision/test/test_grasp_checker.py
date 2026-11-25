# grasp_checker 시험. 기울어진 바닥에 큐브·벽을 그린 합성 depth 로 확인한다.
# 실행: python3 -m pytest src/fr5_vision/test/test_grasp_checker.py
import math
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_vision.grasp_checker import (axes_for_letter, check_cube, check_cubes,   # noqa: E402
                                      fit_floor)

W, H, FX = 640, 480, 600.0
Z0 = 0.40               # 화면 가운데 바닥 깊이 [m]
MM_PX = Z0 * 1000 / FX  # 약 0.67 mm/px (윗면 높이에서는 조금 작다)


def make_floor(tilt_deg=3.0, noise_mm=0.5, seed=0):
    vs, us = np.mgrid[0:H, 0:W]
    slope = math.tan(math.radians(tilt_deg)) / FX      # 픽셀당 깊이 증가 [m/px]
    d = Z0 + slope * (us - W / 2)
    rng = np.random.default_rng(seed)
    return (d + rng.normal(0, noise_mm / 1000, d.shape)).astype(np.float32)


def put_box(depth, cx, cy, size_mm, r, height_mm=25.0, along=(0.0, 0.0)):
    """중심 (cx, cy)+along[px] 에 한 변 size_mm 인 상자(높이 height_mm)를 r 회전해서 그린다."""
    s = size_mm / MM_PX / 2
    ux, uy, vx, vy = math.cos(r), math.sin(r), -math.sin(r), math.cos(r)
    c = (cx + along[0], cy + along[1])
    pts = np.array([[c[0] + a * s * ux + b * s * vx, c[1] + a * s * uy + b * s * vy]
                    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], np.float32)
    m = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(m, np.round(pts).astype(np.int32), 1)
    depth[m > 0] -= height_mm / 1000.0


def neighbor(depth, cx, cy, r, face, gap_mm, size_mm=25.0, height_mm=25.0):
    """face 방향으로, 면에서 gap_mm 떨어진 곳에 이웃 큐브를 놓는다."""
    dist = (12.5 + gap_mm + size_mm / 2) / MM_PX
    dirs = {0: (math.cos(r), math.sin(r)), 1: (-math.cos(r), -math.sin(r)),
            2: (-math.sin(r), math.cos(r)), 3: (math.sin(r), -math.cos(r))}
    d = dirs[face]
    put_box(depth, cx, cy, size_mm, r, height_mm, along=(d[0] * dist, d[1] * dist))


def scene(r, neighbors=(), tilt=3.0):
    depth = make_floor(tilt)
    cx, cy = 320, 240
    put_box(depth, cx, cy, 25.0, r)
    for face, gap in neighbors:
        neighbor(depth, cx, cy, r, face, gap)
    return depth, (cx, cy, 40.0, 40.0, r)


def check(depth, cube):
    floor = fit_floor(depth)
    return check_cube(depth, floor, cube, FX)


@pytest.mark.parametrize('r', [0.0, math.radians(30), math.radians(-47), math.radians(80)])
def test_isolated_cube_all_clear_even_on_tilted_floor(r):
    depth, cube = scene(r)
    res = check(depth, cube)
    assert res.blocked == (False, False, False, False)
    assert res.grip_ok_0 and res.grip_ok_90 and res.any_ok


@pytest.mark.parametrize('r', [0.0, math.radians(30), math.radians(-47)])
@pytest.mark.parametrize('face', [0, 1, 2, 3])
def test_close_neighbor_blocks_only_that_face(r, face):
    depth, cube = scene(r, [(face, 8.0)])           # 면에서 8 mm: 18 mm 영역 안
    res = check(depth, cube)
    expected = [i == face for i in range(4)]
    assert list(res.blocked) == expected
    axis0 = face in (0, 1)
    assert res.grip_ok_0 == (not axis0)
    assert res.grip_ok_90 == axis0


def test_neighbor_just_outside_region_does_not_block():
    depth, cube = scene(math.radians(20), [(0, 24.0)])    # 24 mm 떨어짐 > 18 mm
    assert check(depth, cube).blocked == (False, False, False, False)


def test_both_faces_of_axis_blocked_leaves_other_axis():
    depth, cube = scene(0.0, [(0, 6.0), (1, 6.0)])
    res = check(depth, cube)
    assert not res.grip_ok_0 and res.grip_ok_90


def test_all_four_blocked_means_cannot_grasp():
    depth, cube = scene(math.radians(15), [(0, 5.0), (1, 5.0), (2, 5.0), (3, 5.0)])
    assert not check(depth, cube).any_ok


def test_wall_height_30mm_blocks():
    depth = make_floor()
    put_box(depth, 320, 240, 25.0, 0.0)
    # +x 쪽 면에서 5 mm 떨어진 곳부터 벽 (두께 8 mm, 높이 30 mm)
    x0 = int(320 + (12.5 + 5) / MM_PX)
    depth[:, x0:x0 + int(8 / MM_PX)] -= 0.030
    res = check(depth, (320, 240, 40.0, 40.0, 0.0))
    assert res.blocked[0] and not res.blocked[1]


def test_missing_depth_counts_as_blocked_but_small_holes_do_not():
    depth, cube = scene(0.0)
    x0 = int(320 + 12.5 / MM_PX)
    depth_small = depth.copy()
    depth_small[235:245, x0 + 3:x0 + 8] = 0           # 작은 구멍 (영역의 5 % 미만)
    assert not check(depth_small, cube).faces[0].blocked
    depth_big = depth.copy()
    depth_big[:, x0:x0 + int(20 / MM_PX)] = 0          # 영역 전체가 비어 있음
    assert check(depth_big, cube).faces[0].blocked


def test_region_outside_image_counts_as_blocked():
    depth = make_floor()
    cube = (8.0, 240.0, 40.0, 40.0, 0.0)             # 왼쪽 가장자리
    put_box(depth, 8, 240, 25.0, 0.0)
    res = check_cube(depth, fit_floor(depth), cube, FX)
    assert res.faces[1].blocked                          # -x 쪽은 영상 밖


def test_check_cubes_fits_floor_from_neighbourhood():
    depth = make_floor(4.0)
    cubes = []
    for cx, cy in ((200, 200), (440, 280)):
        put_box(depth, cx, cy, 25.0, 0.2)
        cubes.append((cx, cy, 40.0, 40.0, 0.2))
    out = check_cubes(depth, cubes, FX)
    assert all(o.any_ok and o.blocked == (False,) * 4 for o in out)


def test_axes_for_letter_maps_up_down_to_axis_90_when_k_even():
    depth, cube = scene(0.0, [(0, 6.0), (1, 6.0)])       # 축 0 막힘, 축 90 열림
    res = check(depth, cube)
    assert axes_for_letter(res, 0) == (True, False)       # 위·아래 = 축 90 → 열림
    assert axes_for_letter(res, 1) == (False, True)       # 위·아래 = 축 0 → 막힘
    assert axes_for_letter(res, 2) == (True, False)
    assert axes_for_letter(res, 3) == (False, True)


@pytest.mark.parametrize('cx', [100, 540])
def test_off_center_cube_on_tilted_floor_needs_plane_fit(cx):
    # 3° 기울면 화면 가장자리 바닥 깊이가 가운데와 15 mm 넘게 다르다.
    # 고정 깊이로 보면 가까운 쪽 바닥이 "솟은 것"으로 보여 멀쩡한 큐브가 막힘이 된다.
    from fr5_vision.grasp_checker import FloorPlane
    depth = make_floor(3.0)
    put_box(depth, cx, 240, 25.0, 0.0)
    cube = (cx, 240, 40.0, 40.0, 0.0)
    assert check(depth, cube).blocked == (False,) * 4
    fixed = check_cube(depth, FloorPlane(0, 0, Z0), cube, FX)
    if cx < 320:                        # 왼쪽은 바닥이 더 가깝다 → 고정 깊이로는 전부 막힘으로 오판
        assert all(fixed.blocked)


def fatten(depth, px=7):
    """가까운 물체(큐브)가 바깥으로 px 만큼 부풀어 보이는 depth 번짐을 흉내낸다 (최솟값 필터)."""
    return cv2.erode(depth, np.ones((2 * px + 1, 2 * px + 1), np.uint8))


@pytest.mark.parametrize('r', [0.0, math.radians(35)])
def test_depth_smear_of_isolated_cube_is_not_counted_as_neighbor(r):
    depth, cube = scene(r)
    depth = fatten(depth, 7)                      # 약 4.7 mm: 실물 D435 의 가장자리 번짐 정도
    assert check(depth, cube).blocked == (False,) * 4
    # 마진 0 이면 부푼 가장자리를 이웃으로 오판한다 (11/25 실물 장면에서 18개 중 16개가 막힘이던 원인)
    zero = check_cube(depth, fit_floor(depth), cube, FX, margin_mm=0.0)
    assert all(zero.blocked)


def test_close_neighbor_still_blocks_with_margin_and_smear():
    depth, cube = scene(0.0, [(0, 10.0)])         # 면에서 10 mm: 18 mm 영역 안
    res = check(fatten(depth, 7), cube)
    assert res.blocked == (True, False, False, False)


def scene_with_side_face(cx, cy):
    """화면 가운데에서 먼 큐브: 윗면 아래로 가운데 쪽 옆면이 같이 찍힌다 (윗면 + 바닥 자리의 볼록 껍질)."""
    depth = make_floor(0.0)
    top = np.array([[cx + a, cy + b] for a in (-18, 18) for b in (-18, 18)], np.float32)   # 윗면(40 px)
    center = np.array([W / 2.0, H / 2.0])
    # 바닥 자리는 가운데 쪽으로 cube / 바닥깊이 = 0.025 / 0.40 만큼 당겨져 보인다
    base = (top - center) * (1 - 0.025 / Z0) + center
    hull = cv2.convexHull(np.vstack([top, base]).astype(np.float32))
    m = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(m, np.round(hull).astype(np.int32), 1)
    depth[m > 0] -= 0.015                     # 옆면: 바닥보다 15 mm 높게 보임 (10 mm 이상이라 솟은 것으로 셈)
    mt = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(mt, np.round(top).astype(np.int32), 1)
    depth[mt > 0] -= 0.010                    # 윗면은 25 mm
    return depth, (cx, cy, 40.0, 40.0, 0.0)


@pytest.mark.parametrize('cx,cy', [(560, 60), (80, 60), (540, 420)])
def test_own_side_face_far_from_image_center_is_not_a_blocker(cx, cy):
    depth, cube = scene_with_side_face(cx, cy)
    assert check(depth, cube).blocked == (False,) * 4


def test_side_face_correction_matters():
    from fr5_vision.grasp_checker import FloorPlane
    depth, cube = scene_with_side_face(560, 60)
    floor = FloorPlane(0.0, 0.0, Z0)
    # 보정이 없다면(주점을 큐브 자리에 둔다 = 옆면이 안 보이는 가정) 가운데 쪽 면이 막힘으로 나온다
    naive = check_cube(depth, floor, cube, FX, principal=(560, 60))
    assert any(naive.blocked)
