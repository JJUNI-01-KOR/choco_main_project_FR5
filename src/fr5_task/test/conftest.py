# 시험은 실측값에 기대지 않는다. 스캔 자세를 다시 티칭하면 points.yaml 의 BOX*_CAM_A/T 는 다시 잴 때까지 비어 있으므로,
# 저장소의 points.yaml 을 직접 읽는 시험에는 시험용 값(11/25 실측)을 채워 준다. tmp 에 만든 복사본은 건드리지 않는다.
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from fr5_task.points import Points      # noqa: E402

REPO_POINTS = os.path.realpath(os.path.join(HERE, '..', 'config', 'points.yaml'))
TEST_CAL = {'BOX1_CAM_A': [[-1.0101, -0.0141], [-0.0092, 0.9994]], 'BOX1_CAM_T': [48.97, -47.98],
            'BOX2_CAM_A': [[-0.9996, -0.0215], [-0.0197, 1.0130]], 'BOX2_CAM_T': [49.16, -45.29]}


@pytest.fixture(autouse=True)
def calibrated_repo_points(monkeypatch):
    original = Points.__init__

    def init(self, path=None):
        original(self, path)
        if os.path.realpath(self.path) == REPO_POINTS:
            for key, value in TEST_CAL.items():
                if self._flat.get(key) is None:
                    self._flat[key] = value

    monkeypatch.setattr(Points, '__init__', init)
