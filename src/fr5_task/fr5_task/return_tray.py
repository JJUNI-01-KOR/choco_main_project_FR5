# 권오민 파트: 회수 (설계서 2.5, 3.2). 판 위의 큐브를 하나씩 집어 상자에 내려놓는다.
#
# "집을 자세 목록 + 놓을 자리 목록" 을 받는 함수 하나(return_items)로 탑과 글자를 같이 처리한다.
#   return_stack(layers)   : 판 2 의 탑을 맨 위층부터 상자 2 로 (11/25 실물 확인)
#   return_letters(word, digit) : 판 1 에 배열된 글자를 상자 1 로 (P_BOX1_DROP 티칭이 있어야 한다)
#     집을 자리는 배열과 같은 계산(letter_layout.layout)에서 받는다. 손목도 놓을 때와 같은 PLACE_RZ_DEG.
#     상자 1 의 큐브 좌표(occupied)를 주면 상자 전체에서 넓은 빈 곳을 골라 놓고,
#     모자라면 좁은 빈 곳(35 mm), 그것도 없으면 놓지 않고 멈춘다 (12/02. 전에는 집었던 자리 picked 에 도로 놓았다).
#
# 큐브 하나의 흐름:
#   접근점 → 내려가 집기 → 다시 올라와 파지 확인 → 상자 위(놓을 자리 위)로 → 내려가 놓기 → 올라오기
#
# 지금은 티칭값만 쓴다 (카메라 보정 없음). 큐브가 티칭 위치에서 벗어나 있으면 못 잡는다.
# 놓을 자리는 공급(supply.py)이 집었던 자리(pick_history)를 받으면 그 자리, 없으면 P_BOX2_DROP 에서 옆으로 벌린 자리다.
# 놓기 전에 그 자리가 비었는지는 occupied (상자를 찍은 큐브 좌표)를 줄 때만 확인한다. 탑도 글자도 같다.
#
# 이 파일은 ROS 를 모른다 (conv_arrange.py 와 같은 모양). dry_run 인 RobotIO 를 주면 로그만 남긴다.
import math
import time
from dataclasses import dataclass, field

from .letter_layout import layout
from .letter_place import TRAVEL_Z_DEFAULT
from .letter_pose import finger_axis_deg
from .robot_io import offset_pose

OK = 'OK'
GRIP_FAILED = 'GRIP_FAILED'     # 재시도까지 했지만 못 잡음
STOPPED = 'STOPPED'             # 큐브 사이에서 사람이 멈춤
NO_SPACE = 'NO_SPACE'           # 상자에 빈 놓을 자리가 모자람 (시작 전이면 움직이지 않고, 든 뒤면 제자리에 도로 놓고 멈춘다)
NO_VISION = 'NO_VISION'         # 큐브를 든 채 상자를 다시 찍었는데 카메라에서 답이 없음 (제자리에 도로 놓고 멈춘다)

DROP_APPROACH_DZ = 150.0        # 놓을 자리 위 접근 높이 [mm]
# 놓을 자리: P_BOX2_DROP 에서 (dx, dy) [mm]. 같은 점에 놓으면 큐브가 서로 위에 떨어진다.
# P_BOX2_DROP (x -103) 은 상자 2 의 +x 쪽 벽에서 약 4 cm 안쪽이다. +x 로 45 mm 옮긴 자리(x -58)는
# 벽 위였다 (11/25 실물). 그래서 상자 안쪽인 -x 로만 벌린다. 스캔 자세의 TCP 가 x -236 이라 그쪽이 상자 가운데다.
DROP_OFFSETS = [(0.0, 0.0), (-45.0, 0.0), (-90.0, 0.0)]
# 상자 1 에 놓을 자리: P_BOX1_DROP 에서 (dx, dy) [mm]. 글자 6 + 숫자 1 = 7곳, 간격 60 mm.
# 띄워 놓아야 다음 주문 때 밀지 않고 바로 집을 수 있다. 둘째 줄은 상자 안쪽(-y). +y 는 벽이다 (한계 y -415).
BOX1_DROP_OFFSETS = [(0.0, 0.0), (60.0, 0.0), (120.0, 0.0), (180.0, 0.0),
                     (0.0, -60.0), (60.0, -60.0), (120.0, -60.0)]
# 놓을 자리 중심에서 이 거리 [mm] 안에 큐브가 있으면 그 자리는 쓰지 않는다.
# 큐브 반쪽 12.5 + 옆 큐브 대각선 반쪽 17.7 + 손가락 두께 15.
DROP_CLEAR_MM = 45.0
# 45 mm 자리가 없을 때 쓰는 좁은 자리 (12/02). 큐브끼리는 닿지 않는 거리다 (큐브 반쪽 12.5 + 옆 큐브 대각선 반쪽 17.7 = 30.2).
# 손가락이 내려가는 쪽은 그대로 DROP_CLEAR_MM 이 비어 있어야 한다 (finger_free).
DROP_CLEAR_MIN_MM = 35.0
# 손가락이 내려가는 띠의 반폭 [mm]: 손가락 폭 반 10 + 옆 큐브 대각선 반쪽 17.7.
FINGER_ACROSS_MM = 28.0
DROP_WALL_MM = 25.0             # 넓은 빈 곳을 찾을 때 벽에 붙은 큐브 중심 자리에서 안쪽으로 띄우는 거리 [mm]
DROP_GRID_MM = 5.0              # 넓은 빈 곳을 찾는 격자 간격 [mm]
# 스캔으로 빈 것을 확인한 상자 2 자리에 놓을 때, 바닥에서 집는 높이(Z_TRAY_PICK)보다 띄우는 높이 [mm].
DROP_HEIGHT_CLEAR = 5.0
CUBE_MM = 25.0                  # 큐브 한 변
# 회수 때 판 위의 큐브(판 1 의 글자, 판 2 의 탑)를 집기 전에 그리퍼를 벌릴 폭 [%]. 100% = 44 mm (큐브 25 mm, 한쪽 여유 9.5 mm).
# 회수는 잘 집는 것이 먼저라 끝까지 벌린다 (11/27). 판 위에는 손가락이 닿을 옆 큐브가 없다:
# 글자는 손가락이 줄과 직각으로 벌어지고, 탑은 주변이 비어 있다. 상자에 놓을 때 여는 폭은 그대로 GRIP_OPEN_PCT 다.
RETURN_OPEN_PCT = 100.0


# 놓을 자리 spots [(x, y)] 중에서 큐브 occupied [(x, y)] 와 clear [mm] 넘게 떨어진 자리의 번호만 돌려준다.
def free_spots(spots, occupied, clear):
    return [n for n, (x, y) in enumerate(spots)
            if all((x - ox) ** 2 + (y - oy) ** 2 > clear ** 2 for ox, oy in occupied)]


# 구간별 속도 [%]. 모드 1 의 속도표(points.yaml 의 VEL_APPROACH, VEL_PICK_DOWN, VEL_LIFT, VEL_CARRY,
# VEL_PLACE_DOWN, VEL_PLACE_UP, VEL_RETURN)를 공급·회수도 같이 쓴다 (11/27).
#   key  : 속도표의 이름. 값이 없으면 로봇 기본 속도(slow 면 vel_pick, 아니면 vel_move)
# 시험 노드가 vel_move 를 주면 robot.vel_cap 에 그 값이 들어 있다. 그때는 모든 구간이 그 속도를 넘지 않는다
# (처음 돌릴 때 vel_move:=10 으로 전체를 느리게 하려고).
def speed(robot, pts, key, slow=False):
    v = float(pts.get(key, robot.vel_pick if slow else robot.vel_move))
    cap = getattr(robot, 'vel_cap', None)
    return min(v, float(cap)) if cap else v


# (x, y) 에서 가장 가까운 큐브까지의 거리 [mm]. 큐브가 없으면 무한대.
def nearest(x, y, occupied):
    return min((math.hypot(x - ox, y - oy) for ox, oy in occupied), default=math.inf)


# 로그에 쓸 글: (x, y) 에서 가장 가까운 큐브까지의 거리.
def gap_text(x, y, occupied):
    gap = nearest(x, y, occupied)
    return '상자에 큐브 없음' if math.isinf(gap) else f'가장 가까운 큐브 {gap:.0f} mm'


# p (x, y) 에 큐브를 놓을 때 손가락이 옆 큐브에 닿지 않는지 본다.
#   axis_deg : 손가락이 닫히는 축의 base 각도 (letter_pose.finger_axis_deg)
# 닫히는 축 방향으로 along [mm] 안, 그 옆으로 across [mm] 안에 큐브 중심이 있으면 닿는다.
def finger_free(p, taken, axis_deg, along=DROP_CLEAR_MM, across=FINGER_ACROSS_MM):
    c, s = math.cos(math.radians(axis_deg)), math.sin(math.radians(axis_deg))
    for ox, oy in taken:
        dx, dy = ox - p[0], oy - p[1]
        if abs(dx * c + dy * s) < along and abs(-dx * s + dy * c) < across:
            return False
    return True


# 상자 안에서 빈 곳의 한가운데를 넓은 곳부터 count 곳까지 고른다. 고른 곳도 큐브로 쳐서 다음 곳을 고른다.
# 가장 넓은 곳의 여유가 clear [mm] 에 못 미치면 거기서 그친다 (count 보다 적게 돌려줄 수 있다).
#   corners : 네 모서리에 붙인 큐브 중심 [(x, y)] x 4 (BOX1_CORNER_CUBES). 큐브 중심이 갈 수 있는 범위다
#   ok      : (p, taken) -> bool. 주면 이 조건에 맞는 점만 고른다 (좁은 자리의 손가락 확인)
# 여유 = 큐브와 벽 중 가까운 쪽까지의 거리. 벽도 큐브처럼 쳐야 빈 곳의 가운데가 나온다 (큐브만 보면 벽 쪽으로 붙는다, 11/27).
# 벽까지는 "벽에 붙은 큐브의 중심" 까지로 잰다: 큐브 중심 범위의 가장자리까지 거리 + 큐브 한 변(25).
def widest_spots(corners, occupied, count, clear, margin=DROP_WALL_MM, step=DROP_GRID_MM, ok=None):
    xs, ys = sorted(c[0] for c in corners), sorted(c[1] for c in corners)
    lo_x, hi_x, lo_y, hi_y = xs[1], xs[2], ys[1], ys[2]
    x0, x1, y0, y1 = lo_x + margin, hi_x - margin, lo_y + margin, hi_y - margin
    grid = [(x0 + i * step, y0 + k * step)
            for i in range(int((x1 - x0) / step) + 1) for k in range(int((y1 - y0) / step) + 1)]

    def room(p, taken):
        wall = min(p[0] - lo_x, hi_x - p[0], p[1] - lo_y, hi_y - p[1]) + CUBE_MM
        return min(nearest(p[0], p[1], taken), wall)

    taken, out = list(occupied), []
    while grid and len(out) < count:
        cand = grid if ok is None else [p for p in grid if ok(p, taken)]
        if not cand:
            break
        best = max(cand, key=lambda p: room(p, taken))
        if room(best, taken) < clear:
            break
        out.append(best)
        taken.append(best)
    return out


# 손목 각도 rz 를 기준 각도 ref 에 가까운 쪽으로 반 바퀴 돌려 맞춘다 [deg]. 손가락이 닫히는 축은 그대로다.
def near_rz(rz, ref):
    turn = (rz - ref + 90.0) % 180.0 - 90.0
    out = ref + turn
    return out - 360.0 if out > 180.0 else out + 360.0 if out <= -180.0 else out


# 되돌릴 큐브 하나. name 은 로그에 쓸 이름 (예: '3층', '2번 자리').
#   above, pick : 집을 자리 위 접근 자세와 집는 자세
#   drop        : 놓는 자세
#   via_pick : 집을 자리 위로 관절 이동할 때 기준으로 삼을 점 이름 (movej_to_pose). 없으면 직선으로 간다
#   via_drop : 놓으러 가기 전에 거칠 점 이름 (관절 이동). 없으면 직선으로 간다
@dataclass
class Item:
    name: str
    above: list
    pick: list
    drop: list
    via_pick: str = None
    via_drop: str = None
    via_back: str = None            # 놓지 못해 제자리로 되돌아갈 때 먼저 거칠 점 이름 (관절 이동)
    key: int = 0                    # 결과에 남길 번호 (층 번호 1~3, 자리 번호 0~)
    replan: object = None           # () -> (놓는 자세, 상태). 큐브를 든 채 상자를 다시 찍어 놓을 자리를 새로 정한다
    open_pct: float = None          # 집기 전에 그리퍼를 벌릴 폭 [%]. 없으면 GRIP_OPEN_PCT


@dataclass
class Result:
    status: str
    returned: list = field(default_factory=list)    # 되돌려 놓은 번호 (집은 순서대로)
    failed_layer: int = None                        # 못 잡은 번호 (없으면 None. 자리 번호는 0 부터라 0 과 구분한다)
    retries: int = 0                                # 다시 잡은 횟수 합계
    duration_s: float = 0.0

    @property
    def ok(self):
        return self.status == OK


class ReturnTray:
    # confirm(번호) -> bool: 큐브마다 시작 전에 부른다. False 면 거기서 멈춘다 (단독 시험에서 Enter 대기용).
    def __init__(self, robot, points, confirm=None, log=print):
        self.robot = robot
        self.pts = points
        self.confirm = confirm
        self.log = log
        self._placed = []       # 이번 회수에서 이미 큐브를 놓은 자리 [(x, y)]. 다시 찍은 사진에 안 잡혀도 피한다

    # 구간 속도 [%] (모듈의 speed 참고).
    def _v(self, key, slow=False):
        return speed(self.robot, self.pts, key, slow)

    # 회수 전용 속도. 설정에 없으면 공용 키 값을 쓴다 (12/02. 글자·쌓기의 내려가기 속도는 그대로 둔다).
    def _v_return(self, key, fallback, slow=False):
        return self._v(key if self.pts.get(key) is not None else fallback, slow)

    # layer 층 큐브를 집는 자세 = 쌓을 때 놓은 자세 = P_STACK2 + (layer - 1) x STACK_PITCH.
    def stack_pose(self, layer):
        pitch = float(self.pts.get('STACK_PITCH', 25.0))
        return offset_pose(self.pts.pose('P_STACK2'), dz=(layer - 1) * pitch)

    # n 번째(0 부터)로 되돌리는 큐브를 놓을 자세. 자리 수를 넘으면 처음 자리부터 다시 쓴다.
    def drop_pose(self, n):
        offsets = self.pts.get('RETURN_DROP_OFFSETS', DROP_OFFSETS)
        dx, dy = offsets[n % len(offsets)]
        return offset_pose(self.pts.pose('P_BOX2_DROP'), dx=dx, dy=dy)

    # 상자 2 의 (x, y) 자리에 놓는 자세. 높이는 바닥에서 집는 높이(Z_TRAY_PICK) + 띄우는 높이.
    #   checked=False : 자리가 비었는지 모른다. DROP_HEIGHT (30 mm, 설계서 3.4). 그 자리에 큐브가 있어도 그 위에 떨어진다
    #   checked=True  : 스캔으로 빈 것을 확인했다. DROP_HEIGHT_CLEAR (5 mm) 까지 내려가서 놓는다 (11/27 실물: 30, 10 은 높았음)
    # 띄우는 높이가 곧 큐브 바닥과 상자 바닥 사이의 틈이다. 0 보다 작게는 내려가지 않는다 (바닥에 박히지 않게).
    def drop_pose_at(self, x, y, checked=False):
        pose = self.pts.pose('P_BOX2_DROP')
        pose[0], pose[1] = float(x), float(y)
        if checked:
            raise_mm = float(self.pts.get('DROP_HEIGHT_CLEAR', DROP_HEIGHT_CLEAR))
        else:
            raise_mm = float(self.pts.get('DROP_HEIGHT', 30.0))
        pose[2] = float(self.pts['Z_TRAY_PICK']) + max(0.0, raise_mm)
        return pose

    # 판 1 의 (x, y, z) 에 놓인 글자 큐브의 위 접근 자세와 집는 자세.
    # 손목은 배열이 놓을 때 쓴 PLACE_RZ_DEG 그대로: 손가락이 줄과 직각으로 닫혀 글자의 위·아래 면을 잡는다.
    # 반 바퀴 반대(-88.85)는 J6 가 한계 근처라 쓰지 않는다 (11/26). RETURN_RZ_DEG 를 주면 그 값을 쓴다.
    def letter_poses(self, x, y, z):
        rx, ry = self.pts.pose('P_SLOT1_1')[3:5]
        rz = float(self.pts.get('RETURN_RZ_DEG', self.pts['PLACE_RZ_DEG']))
        travel_z = float(self.pts.get('PLACE_TRAVEL_Z', TRAVEL_Z_DEFAULT))
        return [x, y, travel_z, rx, ry, rz], [x, y, z, rx, ry, rz]

    # 탑 전체를 되돌린다. layers: 지금 쌓여 있는 층 수 (1~3). 맨 위층부터 1층까지 차례로.
    # drop_xy: 놓을 자리 [(x, y), ...] (공급의 pick_history). 뒤에서부터 쓴다. 모자라면 P_BOX2_DROP 쪽 자리를 쓴다.
    # occupied: 상자 2 에 지금 있는 큐브 중심 [(x, y)] (스캔 결과). 주면 글자 회수와 같은 순서로 자리를 고른다:
    #           넓은 빈 곳 → 모자라면 좁은 빈 곳 → 그것도 없으면 움직이지 않고 NO_SPACE (choose_spots).
    # rescan  : () -> [(x, y)] 또는 None. 주면 큐브를 들 때마다 상자 2 를 다시 찍어 그 큐브의 자리를 새로 정한다
    #           (그 사이 큐브가 굴렀거나 사람이 옮겨도 따라간다). 자리가 없으면 탑에 도로 올려놓고 멈춘다.
    #           rescan 만 주고 occupied 를 안 주면 시작 전 스캔 없이 바로 탑을 집으러 간다 (11/27: 회수를 누르면 바로 집기).
    def return_stack(self, layers, drop_xy=None, occupied=None, rescan=None):
        if not 1 <= layers <= 3:
            raise ValueError('layers는 1~3')
        self._placed = []
        spots = list(reversed(drop_xy or []))
        above = self.pts.pose('P_STACK2_PICKUP')
        order = list(range(layers, 0, -1))
        back = {layer: (spots[n][0], spots[n][1], None) for n, layer in enumerate(order) if n < len(spots)}
        if occupied is None:
            drops = [self.drop_pose_at(*spots[n]) if n < len(spots) else self.drop_pose(n) for n in range(layers)]
        else:
            drops = self.stack_drops(order, occupied, back)
            if drops is None:
                return Result(status=NO_SPACE)
        via = 'P_STACK2_VIA' if self.pts.get('P_STACK2_VIA') is not None else None
        items = []
        for n, layer in enumerate(order):
            replan = None if rescan is None else self._replanner(rescan, lambda cubes, k=layer: self.stack_drops([k], cubes, back))
            items.append(Item(f'{layer}층', above, self.stack_pose(layer), drops[n], via_back=via, key=layer, replan=replan,
                              open_pct=float(self.pts.get('RETURN_OPEN_PCT', RETURN_OPEN_PCT))))

        # 판 2 로 가는 큰 이동은 관절 이동으로 (손목이 크게 돌면 직선 이동이 관절 한계에 걸린다)
        t0 = time.monotonic()
        vel = self._v('VEL_RETURN')
        if self.pts.get('P_STACK2_VIA') is not None:
            self.robot.move_point('P_STACK2_VIA', vel=vel)
        self.robot.move_point('P_STACK2_PICKUP', vel=vel)
        return self.return_items(items, t0=t0)

    # 지금 쥐고 있는 큐브를 상자 2 의 빈 곳에 놓는다 (탑을 거치지 않는 시험용. 상자 2 에서 집어 상자 2 안에서 옮길 때).
    #   rescan : () -> [(x, y)] 또는 None. 큐브를 쥔 채 상자 2 를 찍는다
    #   back   : (x, y) 그 큐브를 집었던 자리. 12/02 부터 쓰지 않는다 (부르는 쪽을 그대로 두려고 받기만 한다)
    # 반환: OK, NO_SPACE(놓을 곳 없음), NO_VISION(카메라 답 없음). OK 가 아니면 큐브를 쥔 채 스캔 자세에 서 있다.
    def drop_held_in_box2(self, rescan, back=None):
        self._placed = []
        spot = {} if back is None else {1: (float(back[0]), float(back[1]), None)}
        drop, status = self._replanner(rescan, lambda cubes: self.stack_drops([1], cubes, spot))()
        if drop is None:
            return status
        above = offset_pose(drop, dz=DROP_APPROACH_DZ)
        self.robot.movel(above, vel=self._v('VEL_CARRY'), what='놓을 자리 위')
        self.robot.movel(drop, vel=self._v('VEL_PLACE_DOWN', slow=True), what='놓을 자리')
        self.robot.open(speed=self.pts.get('PLACE_OPEN_SPEED_PCT', 10))
        self.robot.movel(above, vel=self._v('VEL_PLACE_UP'), what='놓을 자리 위 (후퇴)')
        return OK

    # 탑 회수: 되돌릴 층(order)마다 상자 2 에 놓을 자세를 정한다. 자리가 모자라면 None.
    # 고정 자리는 티칭한 높이 그대로, 나머지는 스캔으로 확인한 자리라 낮은 높이(DROP_HEIGHT_CLEAR)에서 놓는다.
    def stack_drops(self, order, occupied, back):
        offsets = self.pts.get('RETURN_DROP_OFFSETS', DROP_OFFSETS)
        fixed = [tuple(self.drop_pose(n)[:2]) for n in range(len(offsets))]
        chosen = self.choose_spots(order, occupied, self.pts.get('BOX2_CORNER_CUBES'), fixed, back, '층',
                                   rz=self.pts.pose('P_BOX2_DROP')[5])
        if chosen is None:
            return None
        drops = []
        for x, y, _, how in chosen:
            pose = self.pts.pose('P_BOX2_DROP') if how == 'FIXED' else self.drop_pose_at(x, y, checked=True)
            pose[0], pose[1] = x, y
            drops.append(pose)
        return drops

    # 큐브를 든 채 상자를 다시 찍어 그 큐브 하나의 놓는 자세를 정하는 함수를 만든다.
    #   rescan : () -> [(x, y)] 또는 None (카메라 답 없음)
    #   choose : 큐브 좌표 목록을 받아 [놓는 자세] 또는 None 을 돌려주는 함수
    # 이번 회수에서 이미 놓은 자리는 사진에 안 잡혀도 큐브가 있는 것으로 친다.
    def _replanner(self, rescan, choose):
        def replan():
            cubes = rescan()
            if cubes is None:
                self.log('카메라에서 답이 없어 놓을 자리를 확인하지 못함')
                return None, NO_VISION
            drops = choose(list(cubes) + self._placed)
            return (None, NO_SPACE) if drops is None else (drops[0], OK)
        return replan

    # 판 1 에 배열된 주문(word + digit)의 큐브를 상자 1 로 되돌린다. 뒤에서부터: 숫자 → 끝 글자 → 첫 글자.
    # 자리 번호는 배열(letter_arrange)과 같다: 0 부터, 숫자가 마지막 번호.
    # only: 되돌릴 자리 번호만 골라 준다 (배열이 중간에 멈췄을 때 놓인 자리만). 없으면 전부.
    # occupied: 상자 1 에 지금 있는 큐브 중심 [(x, y)] (스캔 결과). 주면 놓을 자리를 골라서 놓고,
    #           자리가 모자라면 움직이지 않고 NO_SPACE 로 끝낸다. 없으면 고정 자리에 확인 없이 놓는다.
    # picked  : {자리 번호: (x, y, rz)} 나열 때 그 큐브를 상자 1 에서 집었던 자리와 손목 각도 (rz 는 모르면 None).
    #           넓은 빈 곳이 모자랄 때 여기에 되돌린다.
    # rescan  : () -> [(x, y)] 또는 None. 주면 큐브를 들고 상자 1 스캔 자세에 올 때마다 다시 찍어 그 큐브의 자리를
    #           새로 정한다. 자리가 없으면 판의 제자리에 도로 내려놓고 멈춘다.
    # 전부 되돌리면 P_HOME 으로 가서 끝난다.
    def return_letters(self, word, digit='', only=None, occupied=None, picked=None, rescan=None):
        self._placed = []
        slots = layout(self.pts, word, digit)       # 움직이기 전에 계산 (티칭·글자 수가 틀리면 여기서 멈춘다)
        home = self.pts.pose('P_BOX1_DROP')
        chosen = [i for i in reversed(range(len(slots))) if only is None or i in only]
        if occupied is None:
            offsets = self.pts.get('BOX1_DROP_OFFSETS', BOX1_DROP_OFFSETS)
            drops = [offset_pose(home, dx=offsets[n % len(offsets)][0], dy=offsets[n % len(offsets)][1])
                     for n in range(len(chosen))]
        else:
            drops = self.choose_drops(chosen, occupied, picked or {})
            if drops is None:
                return Result(status=NO_SPACE)
        items = []
        for n, i in enumerate(chosen):
            label, x, y, z = slots[i]
            # 놓는 높이는 손끝이 큐브 위쪽에 걸린다. 집을 때는 더 내려간다.
            z = float(self.pts.get('RETURN_PICK_Z', z))
            above, pick = self.letter_poses(x, y, z)
            replan = None if rescan is None else self._replanner(
                rescan, lambda cubes, k=i: self.choose_drops([k], cubes, picked or {}))
            items.append(Item(f'{label} (자리 {i})', above, pick, drops[n],
                              via_pick='P_SCAN_PLATE1', via_drop='P_SCAN_BOX1_0', key=i, replan=replan,
                              open_pct=float(self.pts.get('RETURN_OPEN_PCT', RETURN_OPEN_PCT))))
        result = self.return_items(items)
        if result.ok:
            self.robot.move_point('P_HOME', vel=self._v('VEL_RETURN'))      # 못 잡았거나 멈췄으면 그 자리에 서 있는다 (어디서 멈췄는지 보려고)
        return result

    # 글자 회수: 되돌릴 자리 번호 chosen 마다 상자 1 에 놓을 자세를 정한다. 자리가 모자라면 None.
    def choose_drops(self, chosen, occupied, picked):
        home = self.pts.pose('P_BOX1_DROP')
        offsets = self.pts.get('BOX1_DROP_OFFSETS', BOX1_DROP_OFFSETS)
        fixed = [(home[0] + dx, home[1] + dy) for dx, dy in offsets]
        spots = self.choose_spots(chosen, occupied, self.pts.get('BOX1_CORNER_CUBES'), fixed, picked, '자리', rz=home[5])
        if spots is None:
            return None
        drops = []
        for x, y, rz, _ in spots:
            pose = list(home)
            pose[0], pose[1] = x, y
            if rz is not None:
                pose[5] = near_rz(rz, home[5])
            drops.append(pose)
        return drops

    # 되돌릴 큐브(keys)마다 상자에 놓을 (x, y, 손목 rz 또는 None, 종류) 를 정한다. 자리가 모자라면 None.
    #   1) 상자 전체에서 큐브와 DROP_CLEAR_MM 넘게 떨어진 넓은 곳 (다음 주문 때 밀지 않고 집을 수 있다)
    #   2) 모자라면 DROP_CLEAR_MIN_MM 넘게 떨어진 좁은 곳. 손가락이 내려갈 쪽은 DROP_CLEAR_MM 이 비어 있어야 한다 (12/02)
    #   3) 그래도 모자라면 놓지 않는다
    #   집었던 자리(back)에는 되돌리지 않는다 (12/02). 누가 상자를 휘저으면 그 자리 주변이 달라져
    #   집었던 손목 각도로 내려가도 손가락이 옆 큐브에 닿을 수 있다. back 은 부르는 쪽을 그대로 두려고 받기만 한다.
    #   rz      : 놓을 때의 손목 각도. 손가락이 닫히는 축을 구하는 데 쓴다. GRIP_AXIS_DEG 가 없으면 2) 는 건너뛴다
    #   corners : 상자 모서리에 붙인 큐브 중심 4곳. 없으면 1) 대신 고정 자리 fixed [(x, y)] 중 빈 곳을 쓴다
    #   unit    : 로그에 쓸 이름 ('자리' 또는 '층')
    # 종류는 'WIDE'(넓은 곳), 'TIGHT'(좁은 곳), 'FIXED'(고정 자리). 손목 rz 는 늘 None (기본 각도)이다.
    def choose_spots(self, keys, occupied, corners, fixed, back, unit, rz=None):
        clear = float(self.pts.get('DROP_CLEAR_MM', DROP_CLEAR_MM))
        if corners:
            wide = [(p, 'WIDE') for p in widest_spots(corners, occupied, len(keys), clear)]
            wide += [(p, 'TIGHT') for p in self.tight_spots(corners, list(occupied) + [p for p, _ in wide],
                                                            len(keys) - len(wide), clear, rz)]
        else:
            wide = [(fixed[n], 'FIXED') for n in free_spots(fixed, occupied, clear)]
            self.log('상자 모서리 실측값이 없어 고정 자리 중 빈 곳만 쓴다')
        taken, out = list(occupied), []
        for key in keys:
            if not wide:
                self.log(f'{unit} {key} 큐브를 놓을 곳이 없음 → 회수하지 않음. 상자를 정리하고 다시 한다')
                return None
            (x, y), how = wide.pop(0)
            name = {'WIDE': '넓은 빈 곳', 'TIGHT': '좁은 빈 곳', 'FIXED': '빈 고정 자리'}[how]
            self.log(f'{unit} {key} 큐브 → {name} ({x:.0f}, {y:.0f}), {gap_text(x, y, taken)}')
            taken.append((x, y))
            out.append((x, y, None, how))
        return out

    # 넓은 곳이 모자랄 때 쓰는 좁은 곳을 count 곳까지 고른다 (12/02).
    # 큐브와 DROP_CLEAR_MIN_MM 넘게 떨어져 있고, 손가락이 닫히는 축 방향으로는 clear [mm] 이 비어 있는 곳이다.
    # 손목은 돌리지 않는다 (rz 그대로). 손가락 방향 실측값(GRIP_AXIS_DEG)이 없으면 고르지 않는다.
    def tight_spots(self, corners, occupied, count, clear, rz):
        low = float(self.pts.get('DROP_CLEAR_MIN_MM', DROP_CLEAR_MIN_MM))
        grip_axis = self.pts.get('GRIP_AXIS_DEG')
        if count <= 0 or low >= clear or grip_axis is None or rz is None:
            return []
        ref = self.pts.pose('P_BOX2_DROP')[5]
        axis = finger_axis_deg(float(rz), float(grip_axis), ref, float(self.pts.get('GRIP_TURN_SIGN', 1)))
        return widest_spots(corners, occupied, count, low,
                            ok=lambda p, taken: finger_free(p, taken, axis, along=clear))

    # 목록의 큐브를 차례로 집어 놓는다. 하나라도 못 잡으면 거기서 멈춘다.
    def return_items(self, items, t0=None):
        t0 = time.monotonic() if t0 is None else t0
        result = Result(status=OK)
        for n, item in enumerate(items):
            if self.confirm is not None and not self.confirm(item.key):
                result.status = STOPPED
                break
            if item.via_pick is not None:
                # 상자 → 판의 큰 이동은 직선으로 가면 관절 한계(err 185)에 걸린다 (11/26 배열 실물)
                self.robot.movej_to_pose(item.above, self.pts.joints(item.via_pick), vel=self._v('VEL_RETURN'),
                                         what=f'{item.name} 위')
            gripped, retries = self._pick(item)
            result.retries += retries
            if not gripped:
                self.log(f'{item.name}을 못 잡음 → 회수 중단')
                result.status = GRIP_FAILED
                result.failed_layer = item.key
                break
            status = self._drop(item, n, last=(n == len(items) - 1))
            if status != OK:
                self.log(f'{item.name}을 놓을 수 없어 제자리에 도로 놓음 ({status}) → 회수 중단')
                result.status = status
                result.failed_layer = item.key
                break
            result.returned.append(item.key)
            self.log(f'{item.name} 회수 완료')

        result.duration_s = time.monotonic() - t0
        return result

    # 큐브를 집어 접근 자세까지 올린다. 반환: (잡았는지, 다시 잡은 횟수).
    def _pick(self, item):
        max_retry = int(self.pts.get('MAX_GRIP_RETRY', 2))
        for attempt in range(max_retry + 1):
            if item.open_pct is None:
                self.robot.open()
            else:
                self.robot.gripper(item.open_pct, what='gripper open')
            self.robot.movel(item.pick, vel=self._v_return('VEL_RETURN_PICK_DOWN', 'VEL_PICK_DOWN', slow=True),
                             what=f'{item.name} (집기)')
            self.robot.close_grip()
            self.robot.movel(item.above, vel=self._v('VEL_LIFT', slow=True), what=f'{item.name} 위 (들기)')
            if self.robot.grip_ok():
                return True, attempt
            self.log(f'{item.name} 파지 실패 ({attempt + 1}/{max_retry + 1})')
        self.robot.open()
        return False, max_retry

    # 들고 있는 큐브를 놓고 올라온다. 거칠 점이 없으면 집었던 접근 자세로 직선으로 돌아온다.
    # P_STACK2_PICKUP 과 P_BOX2_DROP 은 손목 방향이 거의 같아서 (rz -177°, -179°) 직선으로 오간다.
    # item.replan 이 있으면 놓기 전에 상자를 다시 찍어 자리를 새로 정한다. 자리가 없으면 제자리에 도로 놓는다.
    # 반환: OK, NO_SPACE, NO_VISION.
    def _drop(self, item, n, last=False):
        if item.via_drop is not None:
            self.robot.move_point(item.via_drop, vel=self._v('VEL_CARRY'))
        drop = item.drop
        if item.replan is not None:
            drop, status = item.replan()
            if drop is None:
                self._put_back(item)
                return status
        above = offset_pose(drop, dz=DROP_APPROACH_DZ)
        self.robot.movel(above, vel=self._v('VEL_CARRY'), what=f'놓을 자리 {n + 1} 위')
        self.robot.movel(drop, vel=self._v_return('VEL_RETURN_PLACE_DOWN', 'VEL_PLACE_DOWN', slow=True),
                         what=f'놓을 자리 {n + 1}')
        self.robot.open(speed=self.pts.get('PLACE_OPEN_SPEED_PCT', 10))
        self._placed.append((drop[0], drop[1]))
        self.robot.movel(above, vel=self._v('VEL_PLACE_UP'), what=f'놓을 자리 {n + 1} 위 (후퇴)')
        if item.via_pick is None and not last:   # 마지막 큐브면 탑 위로 돌아가지 않는다 (12/01)
            self.robot.movel(item.above, vel=self._v('VEL_RETURN'), what=f'{item.name} 위 (복귀)')
        return OK

    # 든 큐브를 집었던 자리(판 또는 탑)에 도로 내려놓고 위로 올라온다.
    def _put_back(self, item):
        carry = self._v('VEL_CARRY')
        if item.via_pick is not None:
            self.robot.movej_to_pose(item.above, self.pts.joints(item.via_pick), vel=carry,
                                     what=f'{item.name} 위 (도로 놓기)')
        else:
            if item.via_back is not None:
                self.robot.move_point(item.via_back, vel=carry)
            self.robot.movel(item.above, vel=carry, what=f'{item.name} 위 (도로 놓기)')
        self.robot.movel(item.pick, vel=self._v_return('VEL_RETURN_PLACE_DOWN', 'VEL_PLACE_DOWN', slow=True),
                         what=f'{item.name} (도로 놓기)')
        self.robot.open(speed=self.pts.get('PLACE_OPEN_SPEED_PCT', 10))
        self.robot.movel(item.above, vel=self._v('VEL_PLACE_UP'), what=f'{item.name} 위 (도로 놓고 후퇴)')
