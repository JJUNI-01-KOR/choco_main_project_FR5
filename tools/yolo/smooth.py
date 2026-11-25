"""라이브 화면 깜빡임 줄이기 (14_grasp_view.py, 15_pick_check.py 가 같이 쓴다).

  DepthMedian  : 최근 n 프레임의 depth 중앙값 (구멍(0)은 빼고). 프레임마다 다른 노이즈와 구멍을 줄인다.
  dedup        : 같은 자리에 겹친 검출은 신뢰도가 높은 하나만 남긴다.
  FaceTracker  : 큐브 면마다 막힘 상태를 기억한다. 막히는 기준과 풀리는 기준을 다르게 둬서
                 경계에 걸친 면이 초록과 빨강 사이를 오가지 않게 한다 (히스테리시스).
"""
import warnings
from collections import deque

import numpy as np


class DepthMedian:
    def __init__(self, n=5):
        self.buf = deque(maxlen=n)

    def push(self, depth):
        self.buf.append(np.where(depth > 0, depth, np.nan).astype(np.float32))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            med = np.nanmedian(np.stack(self.buf), axis=0)
        return np.nan_to_num(med, nan=0.0).astype(np.float32)


def dedup(found, min_dist_px=14.0):
    """found: [(xywhr, label, conf)]. 중심이 min_dist_px 안이면 신뢰도 높은 것만."""
    keep = []
    for item in sorted(found, key=lambda f: -f[2]):
        if all(np.hypot(item[0][0] - k[0][0], item[0][1] - k[0][1]) >= min_dist_px for k in keep):
            keep.append(item)
    return keep


class FaceTracker:
    """큐브 위치로 이전 프레임의 같은 큐브를 찾아 면 상태를 이어 간다."""

    def __init__(self, match_px=20.0, block=0.10, release=0.06, zero_block=0.5, zero_release=0.35, keep=8):
        self.match_px, self.block, self.release = match_px, block, release
        self.zero_block, self.zero_release, self.keep = zero_block, zero_release, keep
        self.tracks = []        # [{'x','y','state':[4],'age'}]

    def begin(self):
        for t in self.tracks:
            t['age'] += 1

    def end(self):
        self.tracks = [t for t in self.tracks if t['age'] <= self.keep]

    def stable(self, x, y, faces):
        """faces: FaceReport 4개 → 안정화된 막힘 4개."""
        best, best_d = None, self.match_px
        for t in self.tracks:
            d = np.hypot(t['x'] - x, t['y'] - y)
            if d < best_d:
                best, best_d = t, d
        if best is None:
            best = {'x': x, 'y': y, 'state': [f.blocked for f in faces], 'age': 0}
            self.tracks.append(best)
            return tuple(best['state'])
        best.update(x=x, y=y, age=0)
        for i, f in enumerate(faces):
            if best['state'][i]:
                best['state'][i] = not (f.high_frac < self.release and f.zero_frac < self.zero_release)
            else:
                best['state'][i] = f.high_frac >= self.block or f.zero_frac >= self.zero_block
        return tuple(best['state'])
