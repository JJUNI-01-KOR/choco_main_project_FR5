"""판 1 글자 배치: 단어 + 숫자 → 놓을 base 좌표 (김예은). 순수 계산.

단어마다 판 가운데를 기준으로 SLOT_PITCH 간격으로 놓는다. 숫자는 먼 쪽 줄, 문자는 사람 쪽 줄.
  i 번째(0부터) 글자의 판 x = LETTER_ROW_PLATE_XY[0] + (i - (N-1)/2) * SLOT_PITCH
판 좌표: x = 긴 변을 따라 ORIGIN → XEND, y = 사람 쪽(base +Y). 좌표는 큐브 중심.

판의 위치는 P_PLATE1_ORIGIN, P_PLATE1_XEND 의 XY 로 정한다. 모서리를 손끝으로 대면 안쪽으로
몇 mm 들어와 찍히므로, 모서리가 아니라 두 점의 가운데를 기준으로 계산해 그 치우침을 없앤다.
놓는 높이는 큐브를 물고 티칭한 P_SLOT1_1 의 z 를 쓴다.
"""
import math

EDGE_TOL_MM = 10.0      # 티칭한 두 점 사이 거리가 판 긴 변과 이보다 다르면 잘못 잡은 것


def plate_to_base(pts, px, py):
    """판 좌표 [mm] → base (X, Y)."""
    ox, oy = pts.pose('P_PLATE1_ORIGIN')[:2]
    ex_, ey_ = pts.pose('P_PLATE1_XEND')[:2]
    if ox < ex_:                                   # 이름을 바꿔 티칭해도 X 가 큰 쪽(로봇 쪽)에서 시작한다
        ox, oy, ex_, ey_ = ex_, ey_, ox, oy
    width, height = pts['PLATE1_SIZE_MM']
    length = math.hypot(ex_ - ox, ey_ - oy)
    if abs(length - width) > EDGE_TOL_MM:
        raise ValueError(f'P_PLATE1_ORIGIN~XEND 거리 {length:.1f} mm 가 판 긴 변 {width} mm 와 다르다')
    ux, uy = (ex_ - ox) / length, (ey_ - oy) / length          # 판 x 방향
    vx, vy = -uy, ux
    if vy < 0:                                                 # 판 y 는 base +Y (사람 쪽)
        vx, vy = -vx, -vy
    cx = (ox + ex_) / 2.0 + vx * height / 2.0                  # 판 가운데
    cy = (oy + ey_) / 2.0 + vy * height / 2.0
    dx, dy = px - width / 2.0, py - height / 2.0
    return cx + ux * dx + vx * dy, cy + uy * dx + vy * dy


def layout(pts, word, digit=''):
    """[(글자, X, Y, Z)] 를 놓는 순서(숫자 제외 글자는 첫 글자부터, 숫자는 마지막)대로."""
    word = word.upper()
    limit = int(pts['SLOT_MAX'])
    if not 1 <= len(word) <= limit:
        raise ValueError(f'글자는 1~{limit}개')
    z = pts.pose('P_SLOT1_1')[2]
    row_x, row_y = pts['LETTER_ROW_PLATE_XY']
    pitch = float(pts['SLOT_PITCH'])
    out = []
    for i, ch in enumerate(word):
        x, y = plate_to_base(pts, row_x + (i - (len(word) - 1) / 2.0) * pitch, row_y)
        out.append((ch, x, y, z))
    if digit:
        x, y = plate_to_base(pts, *pts['DIGIT_PLATE_XY'])
        out.append((str(digit), x, y, z))
    return out
