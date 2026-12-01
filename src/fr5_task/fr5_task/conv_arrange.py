"""김찬중 파트: 벨트 끝 집기 + 판 2 탑 쌓기 (설계서 2장).

한 번 부를 때마다 큐브 1개를 처리한다.
  P_CONV_END_WAIT 에서 대기 → 센서 도착 → (D435 보정) → 집기 → 파지 확인
  → 판 2 탑의 layer 층에 놓기 → (상자 스캔 자세로 가서 차례 반환)

이 파일은 ROS를 모른다. 컨베이어와 비전은 함수로 받는다.
  wait_arrived(timeout) -> bool   : 끝단 센서에 큐브가 도착할 때까지 기다림
  stop_conveyor()                 : 벨트 정지
  correct_pick() -> (dx, dy, drz) : 멈춘 큐브가 기준점에서 어긋난 양 [mm, mm, deg], 못 찾으면 None
  correct_stack(layer) -> (dx, dy, drz) : 아래 큐브 윗면 기준 보정, 못 찾으면 None
  measure_stack() -> 탑 높이 [mm] 또는 None : 놓고 물러난 자리에서 depth 로 잰 높이 (11/30).
      주면 다음 층을 P_STACK2 z + 잰 높이 + STACK_DEPTH_DZ 에 놓는다. 예상(층 x 25 mm)에서 STACK_DEPTH_TOL
      넘게 벗어나거나 못 재면 예전처럼 STACK_PITCH 간격으로 놓는다.
비전 함수는 없어도 된다 (None). 그러면 티칭값만으로 움직인다.
"""
import time
from dataclasses import dataclass

from .return_tray import DROP_APPROACH_DZ, DROP_OFFSETS, speed
from .robot_io import offset_pose

OK = 'OK'
LOST = 'LOST'                 # 제한 시간 안에 큐브가 끝단에 오지 않음
GRIP_FAILED = 'GRIP_FAILED'   # 재시도까지 했지만 못 잡음
OTHER = 'OTHER'               # 주문한 색이 아니라 상자 2 에 넣음 (11/25)


@dataclass
class Result:
    status: str
    layer: int
    retries: int = 0
    duration_s: float = 0.0
    arrive_s: float = 0.0     # 대기 시작부터 도착까지 걸린 시간
    color: str = ''           # 벨트 끝에서 판정한 색 (판정하지 않았으면 빈 값)

    @property
    def ok(self):
        return self.status == OK


CUBE_MM = 25.0                    # 큐브 한 변 [mm]


class ConvArrange:
    def __init__(self, robot, points, wait_arrived, stop_conveyor=None,
                 correct_pick=None, correct_stack=None, read_color=None, log=print, measure_stack=None):
        self.robot = robot
        self.pts = points
        self.wait_arrived = wait_arrived
        self.stop_conveyor = stop_conveyor or (lambda: None)
        self.correct_pick = correct_pick
        self.correct_stack = correct_stack
        self.measure_stack = measure_stack
        self.tower_mm = {}                # 층 수 → 그 층을 놓은 뒤 잰 탑 높이 [mm] (못 쟀거나 이상하면 없음)
        self.read_color = read_color      # () -> 방금 찍은 큐브의 색 이름 또는 None
        self._dropped = 0                 # 상자 2 에 넣은 개수 (놓는 자리 돌려 쓰기)
        self.log = log

    # 구간 속도 [%]. 글자·공급·회수와 같은 속도표(VEL_*)를 쓴다 (return_tray.speed, 12/1)
    def _v(self, key, slow=False):
        return speed(self.robot, self.pts, key, slow)

    # ---------------------------------------------------------------- 전체
    def pick_and_stack(self, layer, end_at_box=True, want=None):
        """큐브 1개를 벨트 끝에서 집어 탑의 layer 층(1~3)에 놓는다.

        want 에 색 이름을 주면 그 색일 때만 쌓고, 다른 색이면 상자 2 에 넣고 OTHER 를 돌려준다.
        색을 판정하지 못한 큐브도 쌓지 않는다. read_color 가 없으면 색을 보지 않고 쌓는다.
        """
        if not 1 <= layer <= 3:
            raise ValueError('layer는 1~3')
        t0 = time.monotonic()
        result = Result(status=OK, layer=layer)

        # M2_WAIT_END: 대기 자세에서 도착을 기다린다
        self.robot.move_point('P_CONV_END_WAIT', vel=self._v('VEL_CARRY'))
        self.robot.gripper(self.pts.get('GRIP_OPEN_CONV_PCT', self.pts['GRIP_OPEN_PCT']), what='gripper open (벨트 끝)')
        arrived = self.wait_arrived(float(self.pts.get('ARRIVE_TIMEOUT', 15.0)))
        result.arrive_s = time.monotonic() - t0
        if not arrived:
            self.log('도착 신호 없음 → 벨트 정지, 벨트 전체 확인 자세로')
            self.stop_conveyor()
            self.robot.move_point('P_CONV_CHECK', vel=self._v('VEL_CARRY'))
            result.status = LOST
            result.duration_s = time.monotonic() - t0
            return result

        # M2_PICK_END: 집기 (실패하면 다시 잡기)
        max_retry = int(self.pts.get('MAX_GRIP_RETRY', 2))
        gripped = False
        for attempt in range(max_retry + 1):
            result.retries = attempt
            if self._pick_at_end():
                gripped = True
                break
            self.log(f'파지 실패 ({attempt + 1}/{max_retry + 1})')
            self.robot.gripper(self.pts.get('GRIP_OPEN_CONV_PCT', self.pts['GRIP_OPEN_PCT']), what='gripper open (벨트 끝)')
        if not gripped:
            self.robot.move_point('P_CONV_END_WAIT', vel=self._v('VEL_CARRY'))
            result.status = GRIP_FAILED
            result.duration_s = time.monotonic() - t0
            return result

        # 색 확인: 주문한 색이 아니면 쌓지 않고 상자 2 에 넣는다 (11/25)
        if self.read_color is not None:
            result.color = self.read_color() or ''
            if want and result.color != want:
                self.log(f'벨트 끝 색 {result.color or "판정 못 함"} ≠ 주문 색 {want} → 상자 2 에 넣기')
                self._drop_in_box()
                result.status = OTHER
                result.duration_s = time.monotonic() - t0
                return result

        # M2_STACK: 탑에 놓기
        self._place_on_stack(layer)

        if end_at_box:
            self.robot.move_point('P_SCAN_BOX2_0', vel=self._v('VEL_RETURN'))   # 여기서 권오민 파트에 차례를 넘김
        result.duration_s = time.monotonic() - t0
        return result

    # ---------------------------------------------------------------- 집기
    def _pick_at_end(self):
        """멈춘 큐브를 집고, 접근점까지 들어 올린 뒤 파지 여부를 돌려준다."""
        dx = dy = drz = 0.0
        if self.correct_pick is not None:
            self.robot.move_point('P_CONV_END_WAIT', vel=self._v('VEL_CARRY'))   # 카메라가 큐브를 보는 자세
            fix = self.correct_pick()
            if fix is not None:
                dx, dy, drz = fix
                self.log(f'벨트 끝 보정: dx {dx:.1f} mm, dy {dy:.1f} mm, 회전 {drz:.1f}°')
            else:
                self.log('벨트 끝 보정 실패 → 티칭값 그대로 사용')

        above = offset_pose(self.pts.pose('P_CONV_PICKUP'), dx, dy, 0.0, drz)
        pick = offset_pose(self.pts.pose('P_CONV_END_PICK'), dx, dy, 0.0, drz)

        self.robot.movel(above, vel=self._v('VEL_APPROACH'), what='P_CONV_PICKUP')
        self.robot.movel(pick, vel=self._v('VEL_PICK_DOWN', slow=True), what='P_CONV_END_PICK')
        self.robot.close_grip()
        self.robot.movel(above, vel=self._v('VEL_LIFT', slow=True), what='P_CONV_PICKUP (들기)')
        return self.robot.grip_ok()

    # ---------------------------------------------------------------- 상자 2 에 넣기
    def _drop_in_box(self):
        """들고 있는 큐브를 상자 2 에 떨어뜨린다 (주문한 색이 아닌 큐브).

        놓는 자리는 회수(return_tray)와 같은 세 점을 돌려 쓴다. 상자에 이미 큐브가 누워 있을 수 있어
        P_BOX2_DROP 보다 BOX2_DROP_RAISE 만큼 높은 데서 놓는다 (큐브 바닥이 누운 큐브 윗면보다 위).
        11/27 에 P_BOX2_DROP 의 z 가 18.8 → 8.0 으로 내려가서 30 으로 올렸다 (TCP z 38.0, 전과 거의 같은 높이).
        벨트 끝과 상자 2 는 손목 방향이 약 177° 달라 직선으로 못 간다. 판 2 위(P_STACK2_VIA)까지
        관절 이동한 뒤, 회수가 쓰는 길 그대로 상자 2 위로 직선 이동한다.
        """
        offsets = self.pts.get('RETURN_DROP_OFFSETS', DROP_OFFSETS)
        dx, dy = offsets[self._dropped % len(offsets)]
        self._dropped += 1
        base = self.pts.pose('P_BOX2_DROP')
        above = offset_pose(base, dx, dy, DROP_APPROACH_DZ)
        drop = offset_pose(base, dx, dy, float(self.pts.get('BOX2_DROP_RAISE', 30.0)))

        if self.pts.get('P_STACK2_VIA') is not None:
            self.robot.move_point('P_STACK2_VIA', vel=self._v('VEL_CARRY'))
        self.robot.movel(above, vel=self._v('VEL_CARRY'), what='상자 2 위')
        self.robot.movel(drop, vel=self._v('VEL_PLACE_DOWN', slow=True), what='상자 2 놓는 높이')
        self.robot.open()
        self.robot.movel(above, vel=self._v('VEL_PLACE_UP', slow=True), what='상자 2 위 (후퇴)')

    # ---------------------------------------------------------------- 쌓기
    def stack_pose(self, layer):
        """layer 층에 놓는 자세.

        아래 탑 높이를 depth 로 쟀으면 P_STACK2 + 잰 높이 + STACK_DEPTH_DZ (11/30),
        아니면 P_STACK2 + (layer - 1) x STACK_PITCH.
        STACK_DEPTH_DZ(-1 mm)는 고정 간격(24 = 큐브 25 - 1)으로 맞춰 둔 누르는 양을 그대로 둔 것이다.
        """
        base = self.pts.pose('P_STACK2')
        below = self.tower_mm.get(layer - 1)
        if layer >= 2 and below is not None:
            return offset_pose(base, dz=below + float(self.pts.get('STACK_DEPTH_DZ', -1.0)))
        pitch = float(self.pts.get('STACK_PITCH', 25.0))
        return offset_pose(base, dz=(layer - 1) * pitch)

    def _measure_tower(self, layer):
        """layer 층을 놓고 물러난 뒤 탑 높이를 재서 tower_mm 에 적는다. 이상하면 적지 않는다."""
        self.tower_mm.pop(layer, None)
        if self.measure_stack is None:
            return
        point = self.pts.get('STACK_DEPTH_POINT')        # 없으면 지금 자리(P_STACK2_PICKUP)에서 찍는다
        if point:
            self.robot.move_point(point)
        height = self.measure_stack()
        expect = layer * CUBE_MM
        if height is None:
            self.log(f'{layer}층 탑 높이를 못 잼 → 다음 층은 고정 간격')
            return
        tol = float(self.pts.get('STACK_DEPTH_TOL', 8.0))
        if abs(height - expect) > tol:
            why = '탑이 쓰러졌거나 덜 놓였을 수 있음' if height < expect else '큐브가 비스듬히 얹혔을 수 있음'
            self.log(f'!! {layer}층 탑 높이 {height:.0f} mm (예상 {expect:.0f}) → {why}. 다음 층은 고정 간격')
            return
        self.tower_mm[layer] = height
        self.log(f'{layer}층 탑 높이 {height:.0f} mm (예상 {expect:.0f})')

    def _place_on_stack(self, layer):
        above = self.pts.pose('P_STACK2_PICKUP')
        place = self.stack_pose(layer)

        # 벨트 끝에서 판 2 까지는 손목이 크게 돌아서 직선 이동(MoveL)이 관절 한계에 걸린다 (11/24)
        if self.pts.get('P_STACK2_VIA') is not None:
            self.robot.move_point('P_STACK2_VIA', vel=self._v('VEL_CARRY'))
        self.robot.movel(above, vel=self._v('VEL_CARRY'), what='P_STACK2_PICKUP')

        # 2층부터는 아래 큐브 윗면을 다시 찍어 중심과 회전을 맞춘다
        if layer >= 2 and self.correct_stack is not None:
            fix = self.correct_stack(layer)
            if fix is not None:
                dx, dy, drz = fix
                self.log(f'{layer}층 정렬 보정: dx {dx:.1f}, dy {dy:.1f}, 회전 {drz:.1f}°')
                above = offset_pose(above, dx, dy, 0.0, drz)
                place = offset_pose(place, dx, dy, 0.0, drz)
                self.robot.movel(above, vel=self._v('VEL_APPROACH'), what='P_STACK2_PICKUP (보정)')

        self.robot.movel(place, vel=self._v('VEL_PLACE_DOWN', slow=True), what=f'P_STACK2 {layer}층')
        self.robot.open(speed=self.pts.get('PLACE_OPEN_SPEED_PCT', 10))   # 천천히 연다
        self.robot.movel(above, vel=self._v('VEL_PLACE_UP', slow=True), what='P_STACK2_PICKUP (후퇴)')
        self._measure_tower(layer)

    # ---------------------------------------------------------------- 검증
    def verify(self, stack_colors):
        """층 수와 색 순서 검증. D435 색 검출(/detect_cubes, area=STACK2)이 붙은 뒤 구현한다."""
        self.robot.move_point('P_SCAN_PLATE2')
        raise NotImplementedError('탑 검증은 비전 연결 후 구현')
