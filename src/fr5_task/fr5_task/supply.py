# 권오민 파트: 공급 (설계서 3장, 9장). 상자 2 에서 주문한 색 큐브를 하나씩 집어 쌓기 함수에 넘긴다.
#
# 큐브 하나의 흐름 (스캔 → 1개 집기 → 쌓기 → 다시 스캔, 11/24):
#   P_SCAN_BOX2_0 에서 촬영 → 로봇 좌표로 변환 → 잡을 수 있는 큐브 고르기
#   → 80 mm 위로 접근 → Z_TRAY_PICK 으로 내려가 집기 → 파지 확인 (실패하면 다시 스캔, 최대 2회)
#   → 큐브를 쥔 채 P_STACK2_PICKUP 으로 → 쌓기 함수(층 번호) 호출 (김찬중 파트가 놓고 올라온다)
# 상자에서 더 찾지 못하면 끝내지 않고 모자란 개수를 돌려준다. 그만큼 김찬중 파트가 벨트에서 받는다.
#
# 이 파일은 ROS 를 모른다 (conv_arrange.py 와 같은 모양). 비전과 쌓기는 함수로 받는다.
#   detect() -> 큐브 목록 또는 None : 지금 카메라에 보이는 큐브. 항목은 Cube.msg 와 같다
#                                     (label, x, y, z, yaw 는 카메라 기준, grip_ok_0, grip_ok_90)
#   stack(layer)                    : 쥐고 있는 큐브를 탑의 layer 층에 놓는다 (없으면 그 자리에서 놓지 않고 끝)
#
# 밀기 (11/27): pusher 를 주면 주문 색이 전부 막혀 있을 때 밀고 다시 스캔해서 집는다 (supply_push.py, 최대 PUSH_MAX 번).
#               안 주면 막힌 큐브는 세기만 하고 집지 않는다.
# 아직 없는 것: 접근 높이에서 다시 찍는 보정.
import math
import time
from dataclasses import dataclass, field

from . import cam_map, gui_report
from .return_tray import speed
from .robot_io import offset_pose

OK = 'OK'
GRIP_FAILED = 'GRIP_FAILED'     # 다시 스캔해 가며 재시도했지만 못 잡음
NO_VISION = 'NO_VISION'         # 카메라에서 답이 없음

SCAN_POINTS = ['P_SCAN_BOX2_0']
# 상자 2 테두리: 모서리 큐브 중심(BOX2_CORNER_CUBES) 범위에서 이만큼 [mm] 밖까지를 상자 안으로 본다.
# 벽에 붙은 큐브가 측정 오차로 빠지지 않게 하는 여유다. 상자 1 의 큐브는 120 mm 넘게 떨어져 있어 걸러진다.
BOX_EDGE_TOL_MM = 15.0
SETTLE_S = 1.0                  # 로봇이 멈춘 뒤 찍기 전 기다리는 시간 [s] (12/02: 0.5 → 1.0, 이동 속도를 올린 뒤 흔들림 여유)
CUBE_CENTER_Z = 11.3            # 상자 바닥에 놓인 큐브 중심 높이: Z_TRAY_PICK(바닥 위 1.2 mm) 에서 이만큼 위 [mm]. GUI 표시용


# 로봇 좌표로 바꾼 큐브 하나. turns 는 잡을 수 있는 축마다 손목을 돌릴 각도 [deg] (작은 것부터).
# yaw 는 큐브 0° 축이 base 에서 향하는 각도 [deg] (밀기 정책이 쓴다).
@dataclass
class Target:
    label: str
    x: float
    y: float
    turns: list = field(default_factory=list)
    yaw: float = 0.0

    @property
    def graspable(self):
        return bool(self.turns)


@dataclass
class Result:
    status: str
    placed: int = 0                 # 쌓기 함수에 넘긴 개수
    shortage: int = 0               # 모자란 개수 (주문한 수 - 넘긴 수). 벨트에서 받을 개수다
    found: int = 0                  # 처음 스캔에서 센 주문 색 큐브 수 (막힌 것 포함)
    blocked: int = 0                # 마지막 스캔에서 막혀서 못 집은 주문 색 큐브 수
    retries: int = 0
    pushes: int = 0                 # 막힌 큐브를 열려고 민 횟수
    pick_history: list = field(default_factory=list)    # 집은 자리 (x, y). 회수 때 놓을 자리다
    duration_s: float = 0.0

    @property
    def ok(self):
        return self.status == OK


# 각도를 -90 초과 90 이하로 접는다 (그리퍼는 180° 돌려도 같다).
def wrap180(angle):
    return (angle + 90.0) % 180.0 - 90.0


# 카메라가 본 큐브를 로봇 좌표의 Target 으로 바꾼다.
#   tcp_xy : 찍는 순간의 TCP (x, y)
#   A, T   : 카메라 → 로봇 변환 (cam_map)
#   grip_axis : 스캔 자세 방향에서 손가락이 벌어지는 방향 [deg, base 기준]
#   turn_sign : 손목 rz 를 + 로 돌릴 때 base 기준 회전 방향 (1 또는 -1)
def to_target(cube, tcp_xy, A, T, grip_axis, turn_sign):
    x, y = cam_map.to_base((cube.x, cube.y), tcp_xy, A, T)
    turns = []
    for axis, ok in ((0.0, cube.grip_ok_0), (90.0, cube.grip_ok_90)):
        if ok:
            side = cam_map.angle_to_base(cube.yaw + axis, A)    # 이 축이 base 에서 향하는 방향
            turns.append(turn_sign * wrap180(side - grip_axis))
    return Target(cube.label, x, y, sorted(turns, key=abs), yaw=cam_map.angle_to_base(cube.yaw, A))


# 두 각도 사이의 차이 [deg, 0~180].
def angle_gap(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


# 손목 각도 후보 중 스캔 자세 → 집기 → 탑 위 자세로 가며 손목이 가장 덜 도는 것을 고른다 (12/01).
#   turns    : 잡을 수 있는 축마다의 손목 각도 [deg] (Target.turns). 기준은 ref_rz
#   ref_rz   : 집는 기준 자세의 rz (P_BOX2_DROP)
#   scan_rz  : 찍을 때 TCP rz. 모르면(None) 예전처럼 turns 의 첫 번째(가장 작은 각도)를 쓴다
#   stack_rz : 집은 뒤 갈 자세의 rz (P_STACK2_PICKUP)
# 그리퍼는 반 바퀴 돌려도 같으므로 후보마다 turn 과 turn + 180° 를 같이 본다.
# 11/30 부터 스캔(rz 90°)과 집는 기준(rz -179°)이 91° 달라서, 작은 각도만 고르면 손목이 갔다가 되돌아온다.
# 스캔 자세에서 반 바퀴 가까이 도는 각도는 직선 이동이 J6 한계에 걸리는데 (err 185), 이렇게 고르면 그 각도가 안 나온다.
def least_turn(turns, ref_rz, scan_rz, stack_rz):
    if scan_rz is None:
        return turns[0]
    best, best_cost = turns[0], None
    for turn in turns:
        for cand in (turn, turn + 180.0):
            cand = (cand + 180.0) % 360.0 - 180.0
            rz = ref_rz + cand
            cost = angle_gap(rz, scan_rz) + angle_gap(rz, stack_rz)
            if best_cost is None or cost < best_cost - 1e-9:
                best, best_cost = cand, cost
    return best


# (x, y) 가 상자 안인가. corners: 모서리 큐브 중심 네 점 (BOX2_CORNER_CUBES). 값이 없으면 걸러낼 기준이 없어 True.
def inside_box(x, y, corners, tol=BOX_EDGE_TOL_MM):
    if not corners:
        return True
    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
    return min(xs) - tol <= x <= max(xs) + tol and min(ys) - tol <= y <= max(ys) + tol


# 여러 스캔 자세에서 본 큐브를 합친다. 같은 색이고 dedup_mm 안이면 같은 큐브로 보고,
# 잡을 수 있다고 본 쪽을 남긴다.
def merge_targets(old, new, dedup_mm):
    merged = list(old)
    for t in new:
        same = [i for i, o in enumerate(merged)
                if o.label == t.label and math.hypot(o.x - t.x, o.y - t.y) <= dedup_mm]
        if not same:
            merged.append(t)
        elif t.graspable and not merged[same[0]].graspable:
            merged[same[0]] = t
    return merged


# 주문 색 큐브 중 집을 것을 고른다. 잡을 수 있는 것 중 다른 큐브에서 가장 먼 것 (옆 큐브를 덜 건드린다).
# 잡을 수 있는 것이 없으면 None.
def choose(targets, color):
    best, best_gap = None, -1.0
    for t in targets:
        if t.label != color or not t.graspable:
            continue
        gap = min((math.hypot(o.x - t.x, o.y - t.y) for o in targets if o is not t), default=1e9)
        if gap > best_gap:
            best, best_gap = t, gap
    return best


class Supply:
    # pusher: 막힌 큐브를 미는 것 (supply_push.SupplyPush). push(targets, color, pushes, ref_rz) -> 밀었는지
    def __init__(self, robot, points, detect, stack=None, log=print, pusher=None):
        self.robot = robot
        self.pts = points
        self.detect = detect
        self.stack = stack
        self.log = log
        self.pusher = pusher
        self.scan_rz = None     # 마지막으로 찍은 스캔 자세의 TCP rz (밀 때 손목이 덜 도는 쪽을 고른다)
        # 상자 2 테두리 밖의 큐브를 뺄지. dry_run 은 로봇 위치가 가짜(0, 0)라 좌표가 뜻이 없어서 끈다
        self.box_filter = not robot.dry_run
        # 손목이 덜 도는 각도를 고를지 (least_turn). dry_run 은 스캔 때의 rz 가 가짜라 끈다 (가장 작은 각도를 쓴다)
        self.turn_by_path = not robot.dry_run
        gui_report.start()      # GUI 에 스캔 결과를 알릴 준비 (12/01). rclpy 가 꺼져 있으면 아무 일도 하지 않는다

    # 구간 속도 [%]. 모드 1 의 속도표(VEL_*)를 같이 쓴다 (return_tray.speed).
    def _v(self, key, slow=False):
        return speed(self.robot, self.pts, key, slow)

    # 한 스캔 자세에서 찍어 Target 목록을 만든다. 카메라에서 답이 없으면 None.
    # 상자 2 테두리 밖에서 보인 큐브(화면 가장자리에 걸린 상자 1 의 큐브 등)는 뺀다 (11/27 실물: 상자 1 의 큐브를 집으러 감).
    def scan(self, point='P_SCAN_BOX2_0'):
        self.robot.move_point(point, vel=self._v('VEL_RETURN'))
        time.sleep(0 if self.robot.dry_run else SETTLE_S)
        tcp = self.robot.tcp_pose()
        self.scan_rz = tcp[5]
        cubes = self.detect()
        if cubes is None:
            return None
        A, T = self.pts['BOX2_CAM_A'], self.pts['BOX2_CAM_T']
        axis = float(self.pts['GRIP_AXIS_DEG'])
        sign = float(self.pts['GRIP_TURN_SIGN'])
        targets = [to_target(c, tcp[:2], A, T, axis, sign) for c in cubes]
        corners = self.pts.get('BOX2_CORNER_CUBES') if self.box_filter else None
        inside = [t for t in targets if inside_box(t.x, t.y, corners)]
        if len(inside) < len(targets):
            self.log(f'[상자 2] 상자 밖의 큐브 {len(targets) - len(inside)}개는 무시함')
        if not self.robot.dry_run:      # dry_run 은 좌표가 가짜라 화면에 그리지 않는다
            gui_report.scan('box2', inside, z=float(self.pts['Z_TRAY_PICK']) + CUBE_CENTER_Z)
        return inside

    # 주문 색 큐브를 찾는다. 스캔 자세는 SCAN_POINTS (11/30 부터 하나).
    # 반환: (Target 목록, 다시 본 횟수). 카메라에서 답이 없으면 (None, 횟수).
    def find(self, color):
        targets = self.scan(SCAN_POINTS[0])
        if targets is None:
            return None, 0
        rescans = 0
        dedup = float(self.pts.get('DEDUP_DIST', 15.0))
        for point in SCAN_POINTS[1:]:
            if choose(targets, color) is not None:
                break
            more = self.scan(point)
            rescans += 1
            if more is not None:
                targets = merge_targets(targets, more, dedup)
        return targets, rescans

    # 주문을 채운다. colors: 탑에 쌓을 색 목록 (같은 색을 층 수만큼, 예: ['yellow', 'yellow']).
    # first_layer: 첫 큐브를 놓을 층 (탑이 비어 있으면 1).
    # 큐브를 더 찾지 못하면 거기서 멈추고 모자란 개수를 돌려준다 (오류가 아니다).
    def supply(self, colors, first_layer=1):
        t0 = time.monotonic()
        result = Result(status=OK, shortage=len(colors))
        for n, color in enumerate(colors):
            if not self._supply_one(color, first_layer + n, result, first=(n == 0), total=len(colors)):
                break
            result.placed += 1
            result.shortage = len(colors) - result.placed
        if result.status == OK and result.shortage:
            self.log(f'[상자 2] {result.shortage}개 모자람 → 벨트에서 받을 개수')
        result.duration_s = time.monotonic() - t0
        return result

    # 큐브 하나를 찾아 집어서 넘긴다. 반환: 넘겼는지. 오류면 result.status 를 바꾼다.
    # 주문 색이 보이는데 전부 막혀 있으면: pusher 가 있을 때 한 번 밀고 다시 스캔한다 (큐브 하나당 최대 PUSH_MAX 번).
    def _supply_one(self, color, layer, result, first, total):
        max_retry = int(self.pts.get('MAX_GRIP_RETRY', 2))
        max_push = int(self.pts.get('PUSH_MAX', 3))
        attempt = pushes = 0
        counted = False
        while attempt <= max_retry:
            targets, _ = self.find(color)
            if targets is None:
                self.log('카메라에서 답이 없음')
                result.status = NO_VISION
                return False
            mine = [t for t in targets if t.label == color]
            if first and not counted:       # M2_COUNT: 처음 한 번, 막힌 것까지 센다
                counted = True
                result.found = len(mine)
                self.log(f'[상자 2] {color} 큐브 {len(mine)}개 (주문 {total}개)')
            result.blocked = sum(1 for t in mine if not t.graspable)
            target = choose(targets, color)
            if target is None:
                if not mine:
                    return False
                if self.pusher is None:
                    self.log(f'[상자 2] {color} {len(mine)}개가 막혀 있어 집지 못함 (밀기 필요)')
                    return False
                if pushes >= max_push:
                    self.log(f'[상자 2] {color} {len(mine)}개가 {pushes}번 밀어도 열리지 않음 → 집지 못함')
                    return False
                if not self.pusher.push(targets, color, pushes, self.scan_rz):
                    return False
                pushes += 1
                result.pushes += 1
                continue                    # 밀었으니 다시 스캔한다
            if self._pick(target):
                result.pick_history.append((target.x, target.y))
                self._hand_over(layer)
                return True
            result.retries += 1
            attempt += 1
            self.log(f'파지 실패 ({attempt}/{max_retry + 1}) → 다시 스캔')
        result.status = GRIP_FAILED
        return False

    # 집을 자세. 방향은 상자 2 에서 티칭한 P_BOX2_DROP 의 것을 쓰고 손목만 turn 만큼 돌린다.
    # x, y 에는 미세 보정값 BOX2_GRIP_FIX 를 더한다 (12/01). 지금은 [0, 0] 이라 더해지는 것이 없다:
    # 손목을 돌리면 집는 중심이 어긋나는지 쟀더니 0.25 mm 로 작았다 (tools/calib/measure_grip_offset.py). 그리퍼를 다시 달면 다시 잰다.
    def pick_pose(self, target, turn):
        pose = self.pts.pose('P_BOX2_DROP')
        fix = self.pts.get('BOX2_GRIP_FIX') or (0.0, 0.0)
        pose[0], pose[1], pose[2] = target.x + float(fix[0]), target.y + float(fix[1]), float(self.pts['Z_TRAY_PICK'])
        pose[5] = (pose[5] + turn + 180.0) % 360.0 - 180.0      # rz 는 -180~180 안으로
        return pose

    # 큐브 하나를 집어 접근 높이까지 올린다. 반환: 잡았는지.
    def _pick(self, target):
        stack = self.pts.get('P_STACK2_PICKUP')
        turn = least_turn(target.turns, self.pts.pose('P_BOX2_DROP')[5],
                          self.scan_rz if self.turn_by_path else None,
                          float(stack['p'][5]) if stack else self.pts.pose('P_BOX2_DROP')[5])
        pick = self.pick_pose(target, turn)
        above = offset_pose(pick, dz=float(self.pts.get('APPROACH_OFFSET', 80.0)))
        self.log(f'{target.label} 집기: ({target.x:.1f}, {target.y:.1f}), 손목 {turn:+.1f}°')
        self.robot.open()
        self.robot.movel(above, vel=self._v('VEL_APPROACH'), what='상자 2 집을 자리 위')
        self.robot.movel(pick, vel=self._v('VEL_PICK_DOWN', slow=True), what='상자 2 집기')
        self.robot.close_grip()
        self.robot.movel(above, vel=self._v('VEL_LIFT', slow=True), what='상자 2 집을 자리 위 (들기)')
        if self.robot.grip_ok():
            return True
        self.robot.open()
        return False

    # 큐브를 쥔 채 상자 밖 높이로 올라가 P_STACK2_PICKUP 으로 간 뒤 쌓기 함수를 부른다 (설계서 9.2).
    def _hand_over(self, layer):
        here = self.robot.tcp_pose()
        carry_z = float(self.pts['Z_TRAY_PICK']) + float(self.pts.get('CARRY_OFFSET', 150.0))
        if any(here):                       # dry_run 처음에는 현재 자세가 비어 있다
            here[2] = carry_z
            self.robot.movel(here, vel=self._v('VEL_LIFT', slow=True), what='상자 2 위로')
        self.robot.movel(self.pts.pose('P_STACK2_PICKUP'), vel=self._v('VEL_CARRY'), what='P_STACK2_PICKUP (큐브 쥔 채)')
        if self.stack is not None:
            self.stack(layer)
