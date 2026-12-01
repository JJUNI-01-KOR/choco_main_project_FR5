# measure_grip_offset.py 의 계산식 시험 (로봇·카메라 없이).
#   cd ~/choco_ws && python3 -m pytest tools/calib/test_measure_grip_offset.py -q
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src', 'fr5_task'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src', 'fr5_vision'))

from measure_grip_offset import ANGLES, fit_offset, grip_axes      # noqa: E402


# 정해 둔 a, w, g 로 각도마다 "카메라가 본 큐브 - TCP" 를 만든다.
def make_samples(a, w, g, axis, sign, noise=0.0, angles=ANGLES):
    rng = np.random.default_rng(1)
    out = []
    for turn in angles:
        u, v = grip_axes(turn, axis, sign)
        d = a * u + w * v - np.array(g) + rng.normal(0.0, noise, 2) if noise else a * u + w * v - np.array(g)
        out.append((turn, float(d[0]), float(d[1])))
    return out


# 잡음이 없으면 넣은 값을 그대로 되찾는다 (손가락 방향 0°·90°, 회전 방향 +·- 모두).
@pytest.mark.parametrize('axis,sign', [(0, 1), (90, 1), (0, -1), (90, -1)])
def test_fit_recovers_values(axis, sign):
    a, w, g, err = fit_offset(make_samples(1.8, -0.6, (1.4, 0.9), axis, sign), axis, sign)
    assert a == pytest.approx(1.8, abs=1e-6) and w == pytest.approx(-0.6, abs=1e-6)
    assert g == pytest.approx([1.4, 0.9], abs=1e-6)
    assert err < 1e-6


# 0.3 mm 잡음이 있어도 7개 각도면 0.5 mm 안으로 맞는다.
def test_fit_with_noise():
    a, w, g, err = fit_offset(make_samples(2.0, 0.5, (2.0, 2.0), 0, 1, noise=0.3), 0, 1)
    assert abs(a - 2.0) < 0.5 and abs(w - 0.5) < 0.5
    assert abs(g[0] - 2.0) < 0.5 and abs(g[1] - 2.0) < 0.5
    assert err < 1.0


# 어긋남이 없으면 반지름도 g 도 0 이다.
def test_fit_no_offset():
    a, w, g, err = fit_offset(make_samples(0.0, 0.0, (0.0, 0.0), 0, 1), 0, 1)
    assert math.hypot(a, w) < 1e-9 and math.hypot(*g) < 1e-9


# 보정의 뜻: 카메라가 본 자리에 g 를 더한 곳으로 TCP 를 보내면, 어느 각도에서든 큐브가 손가락 안의 같은 자리(a, w)에 온다.
def test_fix_makes_grip_position_constant():
    a0, w0, g0 = 1.7, -0.8, (1.2, 2.1)
    a, w, g, _ = fit_offset(make_samples(a0, w0, g0, 0, 1), 0, 1)
    for turn in (-80.0, -20.0, 0.0, 45.0, 75.0):
        u, v = grip_axes(turn, 0, 1)
        cube_true = np.array([10.0, -20.0])                         # 큐브가 실제로 있는 곳
        seen = cube_true - np.array(g0)                             # 카메라가 본 곳 (보정이 g0 만큼 어긋나 있다)
        tcp = seen + np.array(g)                                    # 보정해서 보낸 TCP
        rel = cube_true - tcp
        assert abs(rel @ v) < 1e-6 and abs(rel @ u) < 1e-6          # 큐브 중심이 TCP 에 온다


def test_needs_three_angles():
    with pytest.raises(ValueError):
        fit_offset([(0.0, 0.1, 0.2), (30.0, 0.3, 0.1)], 0, 1)
