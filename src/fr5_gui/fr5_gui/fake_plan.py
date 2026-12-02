# 가짜 주문 순서 (권오민). 로봇 없이 GUI 를 시험할 때 fake_task 가 따라 할 단계 목록을 만든다.
# 로봇·카메라·ROS 를 쓰지 않는 계산만 있다 (시험: test_fake_plan.py).
#
# 주문 한 건의 순서는 실제(order_flow)와 같다:
#   상자 1 스캔 → 글자 나열(판 1) → 상자 2 스캔 → 쌓기(판 2) → 모자라면 벨트에서 받기
#   → 홈에서 잠시 보여 주기 → 탑 회수 → 글자 회수 → 홈
# 벨트에서 주문 색이 아닌 큐브가 오면 집어서 상자 2 의 넓은 빈 곳에 두고 다음 큐브를 기다린다.
# 벨트에 올 큐브가 떨어졌는데 탑이 덜 쌓였으면 ERROR 를 알리고, 쌓은 것을 되돌린 뒤 홈으로 간다.
# 실제와 같은 계산을 그대로 불러 쓰는 것: 판 1 의 글자 자리(letter_layout.layout),
#   회수 때 상자의 넓은 빈 곳(return_tray.widest_spots).
# 실제와 다른 것 (화면용으로 단순하게 만든 것):
#   - 상자 안 큐브의 자리와 방향은 정해 둔 가짜 값이다.
#   - 관절 각도는 구역마다 티칭된 스캔 자세에서 출발해 직접 푼 것이라 실제 로봇이 가는 길과 다르다.
#   - 글자가 거의 거꾸로면(REGRASP_OVER 초과) 판 1 의 P_REORIENT 에 내려놓고 다시 잡는다.
#     실제 판단(letter_pick._choose_plan)을 흉내만 낸 것이다.
#
# 단계 목록의 항목 (dict, 'kind' 로 가린다):
#   state : 상태를 바꾼다                      {'state', 'warning'}
#   move  : 관절 각도 q [deg] 로 간다           {'q'}
#   grip  : 그리퍼를 pct [%] 로 움직인다        {'pct', 'result', 'count'}
#           result 가 True/False 면 다 움직인 뒤 잡힘 판정으로 알린다. count 는 그때 늘어날 끝낸 큐브 수
#   scan  : 스캔 결과를 알린다                  {'area', 'cubes'}   (cubes 는 cube_tracker.parse_scan 의 목록)
#   wait  : sec 초 기다린다                     {'sec'}
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from fr5_gui.cube_tracker import COLOR_NAMES, pose
from fr5_gui.robot_view import CUBE, TOOL_Z
from fr5_gui.scene_layout import TABLE_Z

Z_BOX = TABLE_Z + CUBE / 2                  # 상자 바닥에 놓인 큐브 중심 높이
Z_PLATE = TABLE_Z + 6.0 + CUBE / 2          # 판(두께 6) 위에 놓인 큐브 중심 높이
Z_BELT = TABLE_Z + 82.0 + CUBE / 2          # 컨베이어(높이 82) 위의 큐브 중심 높이
Z_UP = 200.0                                # 집기·놓기 전후에 올라가 있는 높이
OPEN_PCT, HOLD_PCT, MISS_PCT = 100.0, 57.0, 53.0    # 그리퍼: 벌림, 큐브를 문 값, 못 잡고 끝까지 닫힌 값
# 사용자는 판 1 의 +Y 쪽에 서서 -Y 쪽을 본다 (letter_layout: 판 y = 사람 쪽).
# 그 눈에 글자가 바로 보이려면 글자 위가 -Y 를 향해야 한다 (큐브 +Y 가 글자 위이므로 yaw 180).
LETTER_YAW = 180.0
REGRASP_OVER = 135.0                        # 돌려야 할 각 [deg] 이 이보다 크면 내려놓고 다시 잡는다
FREE_YAWS = [float(a) for a in range(0, 360, 10)]       # 방향을 따지지 않고 놓을 때 고를 수 있는 각
SQUARE_YAWS = [0.0, 90.0, 180.0, 270.0]                 # 판에 반듯하게 놓을 때 고를 수 있는 각
WRIST_LIMIT = 170.0                         # 손목(J6)이 갈 수 있는 각의 한도 [deg]
# 구역 → 그 구역에서 자세를 풀 때 출발점으로 삼는 티칭 점 (관절값)
ZONE_POINT = {'box1': 'P_SCAN_BOX1_0', 'box2': 'P_SCAN_BOX2_0', 'plate1': 'P_SCAN_PLATE1',
              'plate2': 'P_STACK2_VIA', 'belt': 'P_CONV_END_WAIT'}
# 상자 안 가짜 큐브의 자리 (x, y, yaw). 상자 1 은 9개, 상자 2 는 8개까지.
BOX1_SPOTS = [(310, -430, 165), (106, -549, -25), (70, -660, 200), (250, -560, 120), (261, -484, 10),
              (196, -639, 40), (300, -600, 95), (80, -450, 60), (150, -470, -15)]
BOX2_SPOTS = [(-200, -520, 45), (-310, -540, 5), (-120, -450, 15), (-300, -640, -30), (-90, -620, 0),
              (-330, -440, 25), (-250, -430, -10), (-160, -670, 35)]
FILLER_LETTERS = 'ABCGHIKN'                 # 상자 1 의 남는 자리를 채울 글자


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def yaw_of(T):
    return math.degrees(math.atan2(T[1, 0], T[0, 0]))


# 'RED2' → ('RED', '2')
def split_letters(letters):
    letters = (letters or '').strip().upper()
    word = letters.rstrip('0123456789')
    return word, letters[len(word):]


# 주문에 맞는 가짜 상자 내용을 만든다. [{'label', 'T', 'area'}].
#   상자 1: 주문 글자 + 숫자 + 남는 자리를 채우는 글자
#   상자 2: 주문 색 in_box 개 + 나머지 색 하나씩
def make_world(letters, color, in_box):
    word, digit = split_letters(letters)
    names = (list(word) + list(digit) + list(FILLER_LETTERS))[:len(BOX1_SPOTS)]
    world = [{'label': n, 'T': pose(x, y, Z_BOX, yaw), 'area': 'box1'}
             for n, (x, y, yaw) in zip(names, BOX1_SPOTS)]
    colors = ([color] * in_box + [c for c in COLOR_NAMES if c != color])[:len(BOX2_SPOTS)]
    world += [{'label': c, 'T': pose(x, y, Z_BOX, yaw), 'area': 'box2'}
              for c, (x, y, yaw) in zip(colors, BOX2_SPOTS)]
    return world


class Planner:
    # model: robot_model.RobotModel, pts: fr5_task.points.Points
    def __init__(self, model, pts):
        self.model, self.pts = model, pts
        self.seed = {zone: pts.joints(name) for zone, name in ZONE_POINT.items()}
        self.home = pts.joints('P_HOME')
        # 다 만든 뒤 "정리하기" 를 기다리며 서 있는 자리 (12/02). 티칭점이 없으면 홈에서 기다린다
        self.end_wait = pts.joints('P_END_WAIT') if pts.get('P_END_WAIT') is not None else list(self.home)
        self.steps = []
        self.world = []
        # 손목(J6)을 1도 돌릴 때 손끝이 z 축으로 도는 각 (아래를 보는 그리퍼라 -1 에 가깝다)
        q = list(self.seed['box1'])
        q[5] += 10.0
        self.wrist_sign = 1.0 if wrap(yaw_of(self.tcp(q)) - yaw_of(self.tcp(self.seed['box1']))) > 0 else -1.0
        self.wrist = self.home[5]           # 순서를 짜는 동안의 손목 각 (마지막으로 간 자세의 J6)

    # ------------------------------------------------------------------ 자세 풀기
    def tcp(self, q):
        return self.model.tcp(list(q), TOOL_Z)

    # 손끝이 goal (4x4) 이 되는 관절 각도를 찾는다. start 를 주면 거기서 출발한다 (바로 위 자세에서 내려갈 때).
    # 주지 않으면 구역의 티칭 자세에서 손목(J6)만 wrist [deg] 로 미리 돌려 놓고 출발한다.
    # 출발점에서 멀어지지 않게 풀기 때문에, 같은 손끝 자세라도 손목이 한 바퀴 더 돈 답으로 가지 않는다.
    def solve(self, zone, goal, start=None, wrist=None):
        if start is None:
            start = np.array(self.seed[zone], dtype=float)
            start[5] = wrist
        q0 = np.array(start, dtype=float)

        def err(q):
            T = self.tcp(q)
            rot = Rotation.from_matrix(T[:3, :3] @ goal[:3, :3].T).as_rotvec()
            return np.concatenate([T[:3, 3] - goal[:3, 3], rot * 200.0, (q - q0) * 0.02])

        return [float(v) for v in least_squares(err, q0, max_nfev=200).x]

    # ------------------------------------------------------------------ 단계 더하기
    def add(self, kind, **kw):
        if kind == 'move':
            self.wrist = kw['q'][5]
        self.steps.append(dict(kind=kind, **kw))

    def state(self, name, warning=''):
        self.add('state', state=name, warning=warning)

    # area 구역을 찍는 자세로 가서 그 구역에 지금 있는 큐브를 스캔 결과로 알린다.
    def scan(self, area):
        self.add('move', q=self.seed[area])
        self.emit_scan(area)
        self.add('wait', sec=0.6)

    def emit_scan(self, area):
        cubes = [{'label': c['label'], 'x': float(c['T'][0, 3]), 'y': float(c['T'][1, 3]),
                  'z': float(c['T'][2, 3]), 'yaw': yaw_of(c['T'])} for c in self.world if c['area'] == area]
        self.add('scan', area=area, cubes=cubes)

    # 큐브 하나를 지금 자리(zone_a)에서 집어 zone_b 의 (xy, z) 에 놓는 단계들을 더한다.
    # 그리퍼는 큐브 면에 맞춰 돌려 잡고, 놓을 때 큐브가 yaws 중 하나의 방향이 되도록 손목을 돌린다.
    # 큐브의 네 면 중 어느 쪽으로 잡을지와 놓는 방향은, 지금 손목 각에서 집는 자세를 거쳐 놓는 자세까지
    # 손목(J6)이 도는 양이 가장 적은 것으로 고른다. miss 면 처음 한 번은 못 잡고 다시 잡는다.
    def pick_place(self, cube, zone_a, zone_b, xy, z, yaws, pick_state, place_state, area=None, count=0, miss=False):
        T_c = cube['T']
        R_a = self.tcp(self.seed[zone_a])[:3, :3]
        psi_a, psi_b = yaw_of(R_a), yaw_of(self.tcp(self.seed[zone_b]))
        yaw_c = yaw_of(T_c)
        best = None
        for k in range(4):
            d_pick = wrap(yaw_c + 90.0 * k - psi_a)
            for yaw_t in yaws:
                d_place = wrap(psi_a + d_pick + wrap(yaw_t - yaw_c) - psi_b)
                # 그때의 손목 각. 같은 손끝 방향이라도 손목은 한 바퀴 차이로 여러 값이 될 수 있다
                for j_pick in (self.seed[zone_a][5] + self.wrist_sign * d_pick + turn for turn in (-360.0, 0.0, 360.0)):
                    for j_place in (self.seed[zone_b][5] + self.wrist_sign * d_place + turn
                                    for turn in (-360.0, 0.0, 360.0)):
                        cost = abs(j_pick - self.wrist) + abs(j_place - j_pick)
                        if max(abs(j_pick), abs(j_place)) > WRIST_LIMIT:
                            cost += 1000.0          # 한도를 넘는 자세는 다른 길이 없을 때만 쓴다
                        if best is None or cost < best[0]:
                            best = (cost, d_pick, yaw_t, j_pick, j_place)
        _, d_pick, yaw_t, j_pick, j_place = best
        tcp_a = np.eye(4)
        tcp_a[:3, :3] = pose(0, 0, 0, d_pick)[:3, :3] @ R_a
        tcp_a[:3, 3] = T_c[:3, 3]
        T_t = pose(xy[0], xy[1], z, yaw_t)
        tcp_b = T_t @ np.linalg.inv(np.linalg.inv(tcp_a) @ T_c)     # 큐브가 T_t 가 될 때의 손끝

        def above(T):
            U = T.copy()
            U[2, 3] = Z_UP
            return U

        up_a = self.solve(zone_a, above(tcp_a), wrist=j_pick)
        dn_a = self.solve(zone_a, tcp_a, start=up_a)
        up_b = self.solve(zone_b, above(tcp_b), wrist=j_place)
        dn_b = self.solve(zone_b, tcp_b, start=up_b)
        self.state(pick_state)
        self.add('move', q=up_a)
        self.add('move', q=dn_a)
        if miss:
            self.add('grip', pct=MISS_PCT, result=False, count=0)
            self.add('grip', pct=OPEN_PCT, result=None, count=0)
        self.add('grip', pct=HOLD_PCT, result=True, count=0)
        self.add('move', q=up_a)
        self.state(place_state)
        self.add('move', q=up_b)
        self.add('move', q=dn_b)
        self.add('grip', pct=OPEN_PCT, result=None, count=count)
        self.add('move', q=up_b)
        cube['T'], cube['area'] = T_t, area

    # 글자 큐브를 판 1 의 자리에 사용자가 바로 읽는 방향으로 놓는다. 거의 거꾸로면 판 위에 내려놓고 다시 잡는다.
    def place_letter(self, cube, xy, miss=False):
        turn = wrap(LETTER_YAW - yaw_of(cube['T']))
        zone = 'box1'
        if abs(turn) > REGRASP_OVER:
            mid = yaw_of(cube['T']) + turn / 2.0
            self.pick_place(cube, 'box1', 'plate1', self.pts.pose('P_REORIENT')[:2], Z_PLATE, [mid],
                            'M1_PICK', 'M1_FIX', miss=miss)
            zone, miss = 'plate1', False
        self.pick_place(cube, zone, 'plate1', xy, Z_PLATE, [LETTER_YAW], 'M1_PICK', 'M1_PLACE', count=1, miss=miss)

    # 판 위의 큐브들을 area 상자의 넓은 빈 곳으로 되돌린다 (실제와 같은 계산). 빈 곳이 모자라면 처음 자리로 보낸다.
    def give_back(self, cubes, zone_a, area, corners_key, state, homes):
        from fr5_task.return_tray import DROP_CLEAR_MM, widest_spots
        self.state(state)
        self.scan(area)
        occupied = [tuple(c['T'][:2, 3]) for c in self.world if c['area'] == area]
        spots = widest_spots(self.pts[corners_key], occupied, len(cubes), DROP_CLEAR_MM)
        for i, cube in enumerate(cubes):
            xy = spots[i] if i < len(spots) else homes[id(cube)]
            self.pick_place(cube, zone_a, area, xy, Z_BOX, FREE_YAWS, state, state, area=area)

    # ------------------------------------------------------------------ 주문 한 건
    # letters: 'RED2', stack_colors: ['red', 'red'].
    # shortage: 상자 2 에 모자라 벨트에서 받을 개수. miss: 처음 몇 번의 집기를 한 번씩 못 잡게 할지.
    # box: 상자 2 에 있는 주문 색 큐브 수 (주면 shortage 대신 쓴다).
    # belt: 벨트에 오는 색 순서 (예: ['red', 'green', 'red']). None 이면 주문 색만 모자란 만큼 온다.
    # 반환: 단계 목록. 큐브가 끝에 어디 있는지는 self.world 에 남는다.
    def plan(self, letters, stack_colors, shortage=0, miss=0, box=None, belt=None):
        from fr5_task.letter_layout import layout
        from fr5_task.return_tray import DROP_CLEAR_MM, widest_spots
        word, digit = split_letters(letters)
        color = (stack_colors[0] if stack_colors else '').lower()
        layers = len(stack_colors)
        in_box = layers - int(shortage) if box is None else int(box)
        in_box = min(max(in_box, 0), layers)
        coming = None if belt is None else [c.strip().lower() for c in belt if c.strip()]
        self.steps = []
        self.wrist = self.home[5]
        self.world = make_world(letters, color or COLOR_NAMES[0], in_box)
        homes = {id(c): tuple(c['T'][:2, 3]) for c in self.world}
        misses = int(miss)

        self.add('grip', pct=OPEN_PCT, result=None, count=0)
        placed = []
        if word:
            self.state('M1_SCAN')
            self.scan('box1')
            used = set()
            for ch, x, y, _ in layout(self.pts, word, digit):
                cube = next(c for c in self.world if c['area'] == 'box1' and c['label'] == ch and id(c) not in used)
                used.add(id(cube))
                self.place_letter(cube, (x, y), miss=misses > 0)
                misses -= 1
                placed.append(cube)
        stack, failed = [], ''
        if layers:
            stack_xy = self.pts.pose('P_STACK2')[:2]
            pitch = float(self.pts['STACK_PITCH'])
            self.state('M2_COUNT')
            self.scan('box2')
            for k in range(in_box):
                cube = next(c for c in self.world if c['area'] == 'box2' and c['label'] == color)
                self.pick_place(cube, 'box2', 'plate2', stack_xy, Z_PLATE + pitch * k, SQUARE_YAWS,
                                'M2_PICK', 'M2_STACK', count=1, miss=misses > 0)
                misses -= 1
                stack.append(cube)
            warn = f'{color} {layers - in_box}개 부족. 벨트에서 받는 중'
            bx, by = self.pts.pose('P_CONV_END_PICK')[:2]
            while len(stack) < layers:
                self.state('M2_WAIT_END', warn)
                self.add('move', q=self.seed['belt'])
                self.add('wait', sec=1.0)
                if coming is not None and not coming:
                    failed = f'벨트에 큐브가 없음 ({color} {layers - len(stack)}개 부족)'
                    break
                arrived = color if coming is None else coming.pop(0)
                cube = {'label': arrived, 'T': pose(bx, by, Z_BELT, 0.0), 'area': 'belt'}
                self.world.append(cube)
                homes[id(cube)] = BOX2_SPOTS[len(stack)][:2]
                self.emit_scan('belt')
                if arrived == color:
                    self.pick_place(cube, 'belt', 'plate2', stack_xy, Z_PLATE + pitch * len(stack), SQUARE_YAWS,
                                    'M2_PICK_END', 'M2_STACK', count=1, miss=misses > 0)
                    misses -= 1
                    stack.append(cube)
                else:                               # 다른 색: 상자 2 의 넓은 빈 곳에 둔다
                    occupied = [tuple(c['T'][:2, 3]) for c in self.world if c['area'] == 'box2']
                    spots = widest_spots(self.pts['BOX2_CORNER_CUBES'], occupied, 1, DROP_CLEAR_MM)
                    self.pick_place(cube, 'belt', 'box2', spots[0] if spots else homes[id(cube)], Z_BOX,
                                    FREE_YAWS, 'M2_PICK_END', 'M2_PICK_END', area='box2')
        if failed:
            self.state('ERROR', failed)
        else:                       # 다 만듦: 대기 자리에 서서 GUI 의 "정리하기" 를 기다린다 (12/02. 전에는 홈에서 3초)
            self.add('move', q=self.end_wait)
            self.state('WAIT_CLEAR')
            self.add('wait_clear')
        if stack:
            self.give_back(stack[::-1], 'plate2', 'box2', 'BOX2_CORNER_CUBES', 'M2_RETURN', homes)
        if placed:
            self.give_back(placed[::-1], 'plate1', 'box1', 'BOX1_CORNER_CUBES', 'M1_RETURN', homes)
        self.state('HOME')
        self.add('move', q=self.home)
        self.state('IDLE')
        return self.steps
