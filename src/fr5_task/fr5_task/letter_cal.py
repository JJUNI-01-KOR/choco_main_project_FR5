"""상자 1·2 카메라 → 로봇 변환(BOX*_CAM_A/T) 맞추기 (김예은). 로봇·카메라를 모르는 순수 계산.

  [X, Y] = 찍을 때 TCP [X, Y] + A · [카메라 x, y] + T      (mm)
큐브 서너 개의 (카메라 좌표, 실제 로봇 좌표) 쌍으로 구한다. 측정은 tools/calib/set_box1_cam.py.
수식은 cam_map.fit 을 쓴다 (같은 평면 변환).
"""
import itertools

import numpy as np

from . import cam_map

MIN_AREA_MM2 = 6000.0       # 점 세 개가 이루는 삼각형 넓이. 이보다 좁으면 한쪽에 몰려 있다 (예: 한 줄)
MAX_ERR_MM = 2.0            # 맞춘 뒤 남은 오차. 손가락 여유가 한쪽 2.9 mm 라서 이보다 크면 쓸 수 없다


def spread_area(points):
    """점들 중 세 점이 이루는 가장 큰 삼각형 넓이 [mm²]."""
    best = 0.0
    for a, b, c in itertools.combinations(points, 3):
        best = max(best, abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2.0)
    return best


def calibrate(cam_xy, base_xy, scan_xy, min_area=MIN_AREA_MM2):
    """cam_xy: [(x, y)] 카메라 기준 mm, base_xy: 같은 큐브의 로봇 좌표 [(X, Y)], scan_xy: 찍을 때 TCP (X, Y).

    반환: (A 2x2, T [tx, ty], 남은 오차 최댓값 mm). 점이 3개 미만이거나 한쪽에 몰려 있으면 ValueError.
    """
    if len(cam_xy) != len(base_xy):
        raise ValueError('카메라 좌표와 로봇 좌표의 개수가 다르다')
    if len(cam_xy) < 3:
        raise ValueError('큐브가 3개 이상 필요하다')
    if spread_area(cam_xy) < min_area:
        raise ValueError(f'큐브가 한쪽에 몰려 있다 (삼각형 넓이 {spread_area(cam_xy):.0f} mm² < {min_area:.0f}). '
                         '상자 구석구석의 큐브를 고른다')
    samples = [(c[0], c[1], b[0] - scan_xy[0], b[1] - scan_xy[1]) for c, b in zip(cam_xy, base_xy)]
    return cam_map.fit(samples)


def sanity(A):
    """A 가 위에서 수직으로 본 카메라답게 생겼는지. 문제가 있으면 경고 문장 목록."""
    m = np.asarray(A, float)
    warnings = []
    sv = np.linalg.svd(m, compute_uv=False)
    if not (0.9 <= sv.min() and sv.max() <= 1.1):
        warnings.append(f'A 의 크기가 1 에서 멀다 (특이값 {sv.min():.3f}~{sv.max():.3f}). 카메라가 수직으로 안 보거나 '
                        '측정이 틀렸다 (상자 2 의 값은 -0.9996/1.013 처럼 1 근처)')
    if np.linalg.det(m) > 0:
        warnings.append('A 의 행렬식이 양수다. 위에서 찍은 사진은 base 와 한 축이 뒤집혀야 정상이라 음수여야 한다')
    return warnings


def yaml_values(A, T, box=1):
    if box not in (1, 2):
        raise ValueError(f'상자는 1 또는 2: {box}')
    return {f'BOX{box}_CAM_A': f'[[{A[0][0]:.4f}, {A[0][1]:.4f}], [{A[1][0]:.4f}, {A[1][1]:.4f}]]',
            f'BOX{box}_CAM_T': f'[{T[0]:.2f}, {T[1]:.2f}]'}
