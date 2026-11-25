# letter_scan 시험: 모델 없이 가짜 YOLO·방향 모델로 변환과 흐름만 본다.
# 실행: python3 -m pytest src/fr5_vision/test/test_letter_scan.py
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import fr5_vision.letter_scan as ls                                          # noqa: E402
from fr5_vision.letter_scan import depth_at, to_cam_mm                       # noqa: E402


def test_to_cam_mm_center_is_zero_and_scales_with_depth():
    assert to_cam_mm(424, 240, 0.4, 600, 600, 424, 240) == (0.0, 0.0)
    x, y = to_cam_mm(424 + 60, 240 - 30, 0.4, 600, 600, 424, 240)
    assert (round(x, 3), round(y, 3)) == (40.0, -20.0)          # 60 px = 60/600 x 400 mm


def test_depth_at_ignores_holes():
    d = np.full((20, 20), 0.4, np.float32)
    d[10, 10] = 0
    d[9:12, 9:12] = np.where(d[9:12, 9:12] == 0, 0, 0.4)
    assert depth_at(d, 10, 10) == np.float32(0.4)
    assert depth_at(np.zeros((5, 5), np.float32), 2, 2) == 0.0


class FakeYolo:
    names = {0: 'E', 1: 'L'}

    def __call__(self, *a, **k):
        t = lambda v: SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array(v)))   # noqa: E731
        class Obb:
            xywhr = t([[300.0, 200.0, 40.0, 40.0, 0.0], [500.0, 300.0, 40.0, 40.0, 0.0]])
            conf = t([0.9, 0.8])
            cls = t([0, 1])

            def __len__(self):
                return 2
        return [SimpleNamespace(obb=Obb())]


def test_scan_letters_pipeline_with_fakes(monkeypatch):
    monkeypatch.setattr(ls, 'predict_k', lambda net, crop: (0, 0.99))     # 글자가 이미 서 있다(위쪽 = 사진 위)
    depth = np.full((480, 848), 0.4, np.float32)
    for cx, cy in ((300, 200), (500, 300)):
        depth[cy - 20:cy + 20, cx - 20:cx + 20] -= 0.025
    K = [[615.0, 0, 424.0], [0, 615.0, 240.0], [0, 0, 1]]
    seen = ls.scan_letters(np.zeros((480, 848, 3), np.uint8), depth, K, FakeYolo(), net=None)
    assert [s.label for s in seen] == ['E', 'L']
    e = seen[0]
    assert e.ok0 and e.ok90                                   # 혼자 있는 큐브
    assert abs(e.up - (-90.0)) < 1e-6                         # k=0, r=0: 글자 위쪽 = 사진 위쪽 = -90°
    # 위치: (300-424) px 왼쪽 → x 음수, (200-240) px 위 → y 음수
    assert e.x < 0 and e.y < 0
    assert 330 < e.z < 400
