# 상자 1 모서리 큐브 좌표 정리·검산 (tools/calib/measure_box1_corners.py)
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_task.box_corners import EXPECTED_MM, order_corners, side_lengths          # noqa: E402

# 중심 (195, -549), 안쪽 300 → 큐브 중심은 ±137.5. 순서: 사진 왼쪽 위(X 큼, Y 작음), 오른쪽 위, 왼쪽 아래, 오른쪽 아래
SQUARE = [(332.5, -686.5), (57.5, -686.5), (332.5, -411.5), (57.5, -411.5)]


def rotate(p, deg, c=(195.0, -549.0)):
    r = math.radians(deg)
    dx, dy = p[0] - c[0], p[1] - c[1]
    return (c[0] + math.cos(r) * dx - math.sin(r) * dy, c[1] + math.sin(r) * dx + math.cos(r) * dy)


def close(a, b):
    return all(math.dist(p, q) < 1e-6 for p, q in zip(a, b))


@pytest.mark.parametrize('deg', [0.0, 3.0, -3.0])
def test_four_corners_are_ordered_from_any_input_order(deg):
    want = [rotate(p, deg) for p in SQUARE]
    assert close(order_corners([want[3], want[0], want[2], want[1]]), want)


@pytest.mark.parametrize('missing', [0, 1, 2, 3])
def test_missing_fourth_corner_is_computed_from_three(missing):
    want = [rotate(p, 2.0) for p in SQUARE]
    three = [p for i, p in enumerate(want) if i != missing]
    assert close(order_corners(three), want)


@pytest.mark.parametrize('n', [2, 5])
def test_only_three_or_four_points(n):
    with pytest.raises(ValueError):
        order_corners((SQUARE * 2)[:n])


def test_side_lengths_show_how_far_from_the_box_size():
    assert EXPECTED_MM == 275.0
    assert side_lengths(SQUARE) == pytest.approx([275.0] * 4)
    bad = list(SQUARE)
    bad[3] = (66.5, -411.5)            # 오른쪽 아래가 9mm 안쪽
    top, bottom, left, right = side_lengths(bad)
    assert bottom == pytest.approx(266.0) and top == pytest.approx(275.0)
