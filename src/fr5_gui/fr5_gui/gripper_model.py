# 그리퍼 모양 (권오민). DH PGEA-100-40-O 와 쐐기형 손가락을 실측 치수로 만든다. numpy 만 쓴다.
#
# 치수는 팀의 pgea_description (README 와 URDF) 과 같다. 좌표는 플랜지 면 기준 [mm]:
#   +Z = 플랜지에서 손가락 끝 방향, +X = 손가락이 벌어지는 방향, 원점 = 플랜지 중심.
#     0 ~  10  검은 어댑터 링 (지름 63, 가정)
#    10 ~ 100  몸체 (가로 37, 두께 29)
#   100 ~ 122  금속 하우징 (가로 55, 두께 29)
#   122 ~ 127  조 (가로 12, 폭 16). 손가락과 같이 움직인다
#   127 ~ 160  흰 손가락. 위쪽 7 mm 는 두께 11 의 블록, 그 아래 4 mm 에서 비스듬히 깎여
#              두께 4 가 되고, 나머지 22 mm 는 얇은 날로 내려와 끝에서 2.5 가 된다. 안쪽 면은 곧다.
# 손가락 모양과 조, 손가락 폭은 11/25 실물 사진에서 비율로 읽은 값이다 (하우징 가로 55 mm 기준).
# pgea_description 의 "두께 15 → 3 쐐기, 폭 20" 과 다르다. 자로 재면 아래 FINGER_* 숫자를 고친다.
# 벌림: 0 % = 0 mm (닫힘) ~ 100 % = 44 mm (열림). 손가락 하나는 그 절반만 움직인다.
# 카메라(D435)와 브래킷은 장착 위치를 아직 재지 않아 넣지 않았다.
import numpy as np

OPEN_MM_AT_100 = 44.0
DEFAULT_PCT = 70.0          # 그리퍼 값을 받지 못할 때 그려 둘 벌림 (집기 전 벌림과 같다)
JAW_Z = 122.0
FINGER_Z = 127.0
FINGER_LEN = 33.0
FINGER_BLOCK_THICK = 11.0   # 위쪽 블록의 두께 (X)
FINGER_BLOCK_LEN = 7.0      # 블록이 곧게 내려오는 길이
FINGER_CHAMFER_LEN = 4.0    # 블록에서 날로 비스듬히 깎이는 길이
FINGER_BLADE_THICK = 4.0    # 날이 시작하는 곳의 두께
FINGER_TIP = 2.5            # 날 끝의 두께
FINGER_WIDTH = 14.0         # 손가락 폭 (Y)
JAW_SIZE = (12.0, 16.0)     # 조의 가로 (X), 폭 (Y)

BLACK = (0.13, 0.13, 0.15, 1.0)
DARK = (0.24, 0.25, 0.29, 1.0)
STEEL = (0.72, 0.74, 0.78, 1.0)
WHITE = (1.0, 1.0, 1.0, 1.0)


# 볼록 다각형을 한 방향으로 밀어 입체로 만든다. 삼각형 배열 (N, 3, 3) 을 돌려준다.
# poly: 평면 위 꼭짓점 [(a, b), ...], lo~hi: 미는 범위, plane: 'xy' 면 z 로, 'xz' 면 y 로 민다.
# 삼각형의 앞뒤는 모두 바깥을 보게 맞춘다 (음영이 뒤집히지 않게).
def extrude(poly, lo, hi, plane='xy'):
    def point(a, b, c):
        return (a, b, c) if plane == 'xy' else (a, c, b)

    low = [point(a, b, lo) for a, b in poly]
    high = [point(a, b, hi) for a, b in poly]
    n = len(poly)
    tris = []
    for i in range(1, n - 1):
        tris.append((low[0], low[i], low[i + 1]))
        tris.append((high[0], high[i], high[i + 1]))
    for i in range(n):
        j = (i + 1) % n
        tris.append((low[i], low[j], high[j]))
        tris.append((low[i], high[j], high[i]))
    tris = np.array(tris, dtype=float)
    center = tris.reshape(-1, 3).mean(axis=0)
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    inward = np.einsum('ij,ij->i', normal, tris.mean(axis=1) - center) < 0
    tris[inward] = tris[inward][:, ::-1]
    return tris


# 중심이 (cx, cy) 이고 크기가 (sx, sy) 인 상자를 z0~z1 에 만든다.
def box(sx, sy, z0, z1, cx=0.0, cy=0.0):
    poly = [(cx - sx / 2, cy - sy / 2), (cx + sx / 2, cy - sy / 2),
            (cx + sx / 2, cy + sy / 2), (cx - sx / 2, cy + sy / 2)]
    return extrude(poly, z0, z1)


# 손가락 하나 (조 포함). side = +1 이면 +X 쪽, -1 이면 -X 쪽. 안쪽 면이 x = 0 에 온다 (닫힌 자리).
# 옆에서 본 모양이 오목해서 블록과 날 두 조각으로 나눠 만든 뒤 합친다.
def finger(side):
    z0 = FINGER_Z
    z1 = z0 + FINGER_BLOCK_LEN
    z2 = z1 + FINGER_CHAMFER_LEN
    z3 = z0 + FINGER_LEN
    block = [(0, z0), (FINGER_BLOCK_THICK, z0), (FINGER_BLOCK_THICK, z1), (FINGER_BLADE_THICK, z2), (0, z2)]
    blade = [(0, z2), (FINGER_BLADE_THICK, z2), (FINGER_TIP, z3), (0, z3)]
    half = FINGER_WIDTH / 2
    white = np.concatenate([extrude([(side * x, z) for x, z in part], -half, half, 'xz')
                            for part in (block, blade)])
    jaw = box(JAW_SIZE[0], JAW_SIZE[1], JAW_Z, FINGER_Z, cx=side * JAW_SIZE[0] / 2)
    return white, jaw


# 움직이지 않는 부분. [(삼각형, 색)]
def fixed_parts():
    ring = [(31.5 * np.cos(a), 31.5 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 20, endpoint=False)]
    return [(extrude(ring, 0.0, 10.0), BLACK),
            (box(37.0, 29.0, 10.0, 100.0), DARK),
            (box(55.0, 29.0, 100.0, JAW_Z), STEEL)]


# 손가락 두 개. [(삼각형, 색, side)]. 그릴 때 x 로 side * finger_shift(pct) 만큼 옮긴다.
def finger_parts():
    out = []
    for side in (-1.0, 1.0):
        wedge, jaw = finger(side)
        out.append((wedge, WHITE, side))
        out.append((jaw, STEEL, side))
    return out


# 벌림 [%] → 손가락 하나가 가운데에서 움직인 거리 [mm]. 범위를 벗어난 값은 0~100 으로 자른다.
def finger_shift(pct):
    return min(max(float(pct), 0.0), 100.0) / 100.0 * OPEN_MM_AT_100 / 2.0
