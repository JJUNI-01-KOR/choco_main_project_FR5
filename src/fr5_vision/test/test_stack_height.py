# 탑 높이 재기 시험 (김찬중, 11/30). 실물 사진(11/30, 1·2·3층 → 25, 51, 75 mm)과 비슷한 가짜 depth 로 확인한다.
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_vision.stack_height import stack_height     # noqa: E402


def fake_depth(layers, plate=305.0, tilt=0.02, seed=0):
    """848x480. 판은 왼쪽→오른쪽으로 살짝 기울고, 위쪽 띠는 판 밖(먼 바닥)이다. 탑 꼭대기 옆에 그림자 구멍."""
    rng = np.random.default_rng(seed)
    h, w = 480, 848
    xs = np.arange(w)[None, :].repeat(h, 0)
    d = plate + tilt * (xs - 500) + rng.normal(0, 0.6, (h, w))
    d[:110, :] = 1700.0                                  # 판 밖
    if layers:
        top = plate - 25.0 * layers
        d[390:420, 505:560] = plate - 25.0 * layers * 0.5   # 비스듬히 보이는 옆면
        d[365:425, 495:555] = top + rng.normal(0, 0.5, (60, 60))
        d[365:425, 480:495] = 0                          # 그림자 (값 없음)
    d[rng.random((h, w)) < 0.05] = np.nan                # 듬성듬성 빈 점
    return d


def test_measures_each_layer_within_one_mm():
    for layers in (1, 2, 3):
        res = stack_height(fake_depth(layers, seed=layers), roi=(150, 120, 848, 480))
        assert res is not None
        assert abs(res['height'] - 25.0 * layers) <= 1.0, res
        assert 480 <= res['center'][0] <= 560 and 360 <= res['center'][1] <= 430


def test_empty_plate_gives_none():
    assert stack_height(fake_depth(0), roi=(150, 120, 848, 480)) is None


def test_zero_means_no_value():
    d = fake_depth(2)
    d[np.isnan(d)] = 0                                   # 카메라는 값 없음을 0 으로 준다
    res = stack_height(d, roi=(150, 120, 848, 480))
    assert abs(res['height'] - 50.0) <= 1.0
