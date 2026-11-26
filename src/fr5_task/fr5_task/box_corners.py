"""상자 1 안쪽 네 모서리에 붙인 큐브 중심의 정리·검산 (김예은). 순수 계산.

순서는 push_policy.frame_from_corner_cubes 와 points.yaml BOX1_CORNER_CUBES 의 것:
  [사진 왼쪽 위, 오른쪽 위, 왼쪽 아래, 오른쪽 아래]. 사진 왼쪽 = base X 큰 쪽, 사진 위 = base Y 작은 쪽.
상자가 base 축에서 45° 넘게 돌아가 있지 않다고 본다.
"""
import math

BOX_INNER_MM, CUBE_MM = 300.0, 25.0
EXPECTED_MM = BOX_INNER_MM - CUBE_MM       # 모서리에 딱 붙인 큐브 중심 사이 거리


def order_corners(points):
    """모서리 큐브 base (x, y) 3~4개 → 정해진 순서의 4개. 3개면 직각인 점의 맞은편을 계산해 채운다."""
    p = [(float(x), float(y)) for x, y in points]
    if len(p) == 3:
        # 가장 긴 변이 대각선. 그 변에 없는 점이 직각 꼭짓점이고, 빠진 점은 그 맞은편이다
        i, j = max(((0, 1), (0, 2), (1, 2)), key=lambda e: math.dist(p[e[0]], p[e[1]]))
        v = p[3 - i - j]
        p.append((p[i][0] + p[j][0] - v[0], p[i][1] + p[j][1] - v[1]))
    if len(p) != 4:
        raise ValueError('모서리 큐브는 3개 또는 4개여야 한다')
    by_y = sorted(p, key=lambda q: q[1])
    top, bottom = by_y[:2], by_y[2:]
    return sorted(top, key=lambda q: -q[0]) + sorted(bottom, key=lambda q: -q[0])


def side_lengths(corners):
    """정해진 순서의 4점 → [위, 아래, 왼쪽, 오른쪽] 변 길이 [mm]."""
    tl, tr, bl, br = corners
    return [math.dist(tl, tr), math.dist(bl, br), math.dist(tl, bl), math.dist(tr, br)]
