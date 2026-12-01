# gripper_model 시험.  실행: python3 -m pytest src/fr5_gui/test/test_gripper_model.py
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_gui.gripper_model import (box, extrude, finger, finger_parts,       # noqa: E402
                                   finger_shift, fixed_parts)


def bounds(tris):
    pts = tris.reshape(-1, 3)
    return pts.min(axis=0), pts.max(axis=0)


def test_box_has_twelve_triangles_and_right_size():
    b = box(40.0, 20.0, 10.0, 30.0, cx=5.0)
    assert b.shape == (12, 3, 3)
    lo, hi = bounds(b)
    assert np.allclose(lo, [-15, -10, 10]) and np.allclose(hi, [25, 10, 30])


# 모든 삼각형이 바깥을 봐야 음영이 뒤집히지 않는다.
def test_triangles_face_outward():
    for tris in (box(10, 10, 0, 10), finger(1.0)[1], extrude([(0, 0), (4, 0), (2, 3)], -1, 1, 'xz')):
        center = tris.reshape(-1, 3).mean(axis=0)
        normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        assert (np.einsum('ij,ij->i', normal, tris.mean(axis=1) - center) > 0).all()


def test_gripper_is_160_long_from_flange_to_fingertip():
    lo = min(bounds(t)[0][2] for t, _ in fixed_parts())
    hi = max(bounds(t)[1][2] for t, _, _ in finger_parts())
    assert lo == 0.0 and hi == 160.0


# 실물 사진의 모양: 위는 두께 11 블록, 가운데부터 두께 4 의 날, 끝은 2.5. 안쪽 면은 곧다.
def test_finger_is_block_then_thin_blade():
    white, jaw = finger(1.0)
    pts = white.reshape(-1, 3)

    def thick_at(z):
        return pts[np.isclose(pts[:, 2], z)][:, 0].max()

    assert np.isclose(thick_at(127.0), 11.0)        # 블록 위
    assert np.isclose(thick_at(134.0), 11.0)        # 블록 아래 (7 mm 내려온 곳)
    assert np.isclose(thick_at(138.0), 4.0)         # 날이 시작하는 곳
    assert np.isclose(thick_at(160.0), 2.5)         # 손끝
    assert np.isclose(pts[:, 0].min(), 0.0)         # 안쪽 면은 가운데(x = 0)
    assert np.allclose(bounds(white)[0][1], -7.0) and np.allclose(bounds(white)[1][1], 7.0)
    assert np.allclose(bounds(jaw)[0], [0, -8, 122]) and np.allclose(bounds(jaw)[1], [12, 8, 127])


def test_left_finger_mirrors_right():
    left, right = finger(-1.0)[0], finger(1.0)[0]
    assert np.isclose(bounds(left)[0][0], -11.0) and np.isclose(bounds(left)[1][0], 0.0)
    assert np.isclose(bounds(right)[0][0], 0.0) and np.isclose(bounds(right)[1][0], 11.0)


def test_finger_shift_gives_44mm_gap_at_full_open():
    assert finger_shift(0) == 0.0
    assert np.isclose(2 * finger_shift(100), 44.0)
    assert np.isclose(2 * finger_shift(70), 30.8)           # 집기 전 벌림
    assert finger_shift(150) == finger_shift(100) and finger_shift(-5) == 0.0


# 브래킷과 D435 가 URDF(11/24 실측) 치수대로, CAMERA_SIDE 쪽에 붙는다.
def test_camera_and_bracket_match_urdf_size_and_side():
    from fr5_gui.gripper_model import CAMERA_SIDE, camera_parts
    wall, plate, gusset, camera = [tris.reshape(-1, 3) for tris, _ in camera_parts()]
    size = lambda p: (p.max(axis=0) - p.min(axis=0)).round(3).tolist()      # noqa: E731
    assert size(wall) == [60.0, 6.0, 74.0]
    assert size(plate) == [100.0, 68.0, 13.0]
    assert size(gusset) == [60.0, 44.0, 61.0]
    assert size(camera) == [88.0, 25.0, 25.0]
    assert camera[:, 2].min() == 84.0 and camera[:, 2].max() == 109.0       # 가로판 밑, 렌즈 면이 플랜지 아래 109 mm
    for part in (wall, plate, gusset, camera):
        assert (part[:, 1] * CAMERA_SIDE > 0).all()                         # 전부 같은 쪽에 붙는다
    mirrored = camera_parts(side=-CAMERA_SIDE)[3][0].reshape(-1, 3)
    assert (mirrored[:, 1] * CAMERA_SIDE < 0).all()
