# letter_layout 시험. 실행: python3 -m pytest src/fr5_task/test/test_letter_layout.py
import math
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from fr5_task.letter_layout import layout, plate_to_base      # noqa: E402
from fr5_task.points import Points                            # noqa: E402


def points():
    """판이 base -X 방향으로 반듯하게 놓인 시험용 값 (원점 (-500, -40))."""
    pts = Points(os.path.join(HERE, '..', 'config', 'points.yaml'))
    pts._flat['P_PLATE1_ORIGIN'] = {'p': [-500.0, -40.0, 0, 0, 0, 0]}
    pts._flat['P_PLATE1_XEND'] = {'p': [-834.0, -40.0, 0, 0, 0, 0]}
    return pts


def test_plate_axes():
    pts = points()
    assert plate_to_base(pts, 0, 0) == pytest.approx((-500.0, -40.0))
    assert plate_to_base(pts, 334, 234) == pytest.approx((-834.0, 194.0))


def test_word_is_centered_first_letter_on_robot_side_and_digit_farther_from_person():
    out = layout(points(), 'GREEN', '2')
    assert [o[0] for o in out] == ['G', 'R', 'E', 'E', 'N', '2']
    xs = [o[1] for o in out[:5]]
    assert xs == pytest.approx([-500 - v for v in (63, 115, 167, 219, 271)])
    assert all(o[2] == pytest.approx(-40 + 161) for o in out[:5])
    assert out[5][1:3] == pytest.approx((-667.0, -40 + 73))
    assert out[5][2] < out[0][2]                    # 숫자 줄이 -Y (사람에게서 멂)


def test_inset_corners_do_not_shift_the_center():
    a, b = points(), points()
    b._flat['P_PLATE1_ORIGIN'] = {'p': [-502.5, -40.0, 0, 0, 0, 0]}
    b._flat['P_PLATE1_XEND'] = {'p': [-831.5, -40.0, 0, 0, 0, 0]}
    assert [o[1] for o in layout(a, 'RED')] == pytest.approx([o[1] for o in layout(b, 'RED')])


def test_rejects_bad_teaching_and_too_long_word():
    pts = points()
    with pytest.raises(ValueError):
        layout(pts, 'ABCDEFG')
    pts._flat['P_PLATE1_XEND'] = {'p': [-780.0, -40.0, 0, 0, 0, 0]}
    with pytest.raises(ValueError, match='거리'):
        layout(pts, 'RED')


def test_taught_points_in_yaml_give_positions_inside_reach():
    pts = Points(os.path.join(HERE, '..', 'config', 'points.yaml'))
    for _, x, y, _z in layout(pts, 'PURPLE', '3'):
        assert math.hypot(x, y) < 850.0


def test_swapped_point_names_give_the_same_layout():
    a, b = points(), points()
    b._flat['P_PLATE1_ORIGIN'], b._flat['P_PLATE1_XEND'] = a._flat['P_PLATE1_XEND'], a._flat['P_PLATE1_ORIGIN']
    assert layout(b, 'RED', '1') == layout(a, 'RED', '1')
