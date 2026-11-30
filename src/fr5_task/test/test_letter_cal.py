# letter_cal 시험. 실행: python3 -m pytest src/fr5_task/test/test_letter_cal.py
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_task.letter_cal import calibrate, sanity, spread_area, yaml_values   # noqa: E402

A_TRUE = [[-0.9996, -0.0215], [-0.0197, 1.013]]       # 상자 2 에서 잰 값 모양 (x 가 뒤집힘)
T_TRUE = [49.16, -45.29]
SCAN = (-236.4, -489.8)


def base_of(cam):
    return (SCAN[0] + A_TRUE[0][0] * cam[0] + A_TRUE[0][1] * cam[1] + T_TRUE[0],
            SCAN[1] + A_TRUE[1][0] * cam[0] + A_TRUE[1][1] * cam[1] + T_TRUE[1])


CAMS = [(-110.0, -70.0), (100.0, -60.0), (90.0, 80.0), (-90.0, 70.0)]


def test_recovers_known_transform_from_four_cubes():
    A, T, err = calibrate(CAMS, [base_of(c) for c in CAMS], SCAN)
    assert np.allclose(A, A_TRUE, atol=1e-6) and np.allclose(T, T_TRUE, atol=1e-6) and err < 1e-6
    assert sanity(A) == []


def test_tolerates_measurement_noise_of_one_mm():
    rng = np.random.default_rng(1)
    base = [(b[0] + rng.normal(0, 1.0), b[1] + rng.normal(0, 1.0)) for b in map(base_of, CAMS)]
    A, T, err = calibrate(CAMS, base, SCAN)
    assert err < 2.0
    probe = (50.0, 20.0)      # 측정에 안 쓴 점의 예측 오차
    px = SCAN[0] + A[0][0] * probe[0] + A[0][1] * probe[1] + T[0]
    py = SCAN[1] + A[1][0] * probe[0] + A[1][1] * probe[1] + T[1]
    assert np.hypot(px - base_of(probe)[0], py - base_of(probe)[1]) < 3.0


def test_rejects_too_few_or_clustered_or_collinear_points():
    with pytest.raises(ValueError, match='3개'):
        calibrate(CAMS[:2], [base_of(c) for c in CAMS[:2]], SCAN)
    line = [(-100.0, 0.0), (0.0, 0.0), (100.0, 0.0)]
    with pytest.raises(ValueError, match='몰려'):
        calibrate(line, [base_of(c) for c in line], SCAN)
    near = [(0.0, 0.0), (20.0, 0.0), (0.0, 20.0)]
    with pytest.raises(ValueError, match='몰려'):
        calibrate(near, [base_of(c) for c in near], SCAN)
    with pytest.raises(ValueError, match='다르다'):
        calibrate(CAMS, [base_of(c) for c in CAMS[:3]], SCAN)


def test_spread_area():
    assert spread_area([(0, 0), (100, 0), (0, 100)]) == pytest.approx(5000.0)


def test_sanity_flags_wrong_scale_and_missing_mirror():
    assert sanity([[-1.0, 0.0], [0.0, 1.0]]) == []
    assert any('크기' in w for w in sanity([[-2.0, 0.0], [0.0, 2.0]]))
    assert any('행렬식' in w for w in sanity([[1.0, 0.0], [0.0, 1.0]]))


def test_yaml_values_format():
    v = yaml_values(A_TRUE, T_TRUE)
    assert v['BOX1_CAM_A'] == '[[-0.9996, -0.0215], [-0.0197, 1.0130]]'
    assert v['BOX1_CAM_T'] == '[49.16, -45.29]'


def test_yaml_values_for_box2_use_box2_keys():
    v = yaml_values(A_TRUE, T_TRUE, box=2)
    assert sorted(v) == ['BOX2_CAM_A', 'BOX2_CAM_T']
    assert v['BOX2_CAM_T'] == '[49.16, -45.29]'


def test_yaml_values_reject_unknown_box():
    with pytest.raises(ValueError):
        yaml_values(A_TRUE, T_TRUE, box=3)
