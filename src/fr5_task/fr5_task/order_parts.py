"""주문 흐름(order_flow)이 부르는 실제 동작 묶음 (김찬중). 세 사람의 파트를 한 로봇·한 카메라로 잇는다.

  글자 배열  : letter_arrange.arrange + LetterPick(+밀기) + LetterPlace   (김예은)
  상자 2 공급: supply.Supply(+밀기 supply_push) → 쌓기는 ConvArrange._place_on_stack (권오민 → 김찬중)
  벨트 보충  : ConvArrange.pick_and_stack(want=색)                          (김찬중)
  회수       : return_tray.ReturnTray 의 return_stack, return_letters         (권오민)

회수는 권오민의 한 바퀴(stack_cycle, letter_cycle)와 같은 방법을 쓴다:
큐브를 든 채 상자를 다시 찍어 넓은 빈 곳에 놓고, 모자라면 집었던 자리에 놓는다.
벨트에서 걸러낸 큐브도 같은 방법으로 상자 2 의 빈 곳에 놓는다 (안 되면 예전처럼 고정 자리).

이 파일은 ROS 를 모른다. 카메라와 벨트는 함수로 받는다.
  picker            : pick(needed) 와 carry_pose 가 있는 것 (LetterPick 또는 밀기까지 하는 PickWithPush)
  letter_scan()     : 상자 1 을 찍어 큐브 목록(.x, .y 로봇 좌표) 또는 None (LetterPick.scan)
  box_detect()      : 상자 2 큐브 목록(카메라 좌표) 또는 None (Supply 의 detect)
  pusher            : 상자 2 밀기 (supply_push.SupplyPush). 없으면 막힌 큐브는 집지 않는다
  belt_fix()        : 벨트 끝 보정 (dx, dy, drz) 또는 None. belt_fix.last_color 에 방금 본 색이 있다
  start_belt()      : 도착 신호를 지우고 벨트를 돌린다
  stop_belt()       : 벨트 정지
  wait_arrived(sec) : 끝단 센서에 큐브가 올 때까지 기다린다 -> bool
  measure_stack()   : 판 2 탑 높이 [mm] 또는 None. 주면 다음 층 높이를 잰 값으로 정한다 (conv_arrange)
  marker_gate       : go(box) -> bool. 글자·공급을 시작하기 전에 마커를 확인한다 (marker_gate.MarkerGate). 없으면 확인 안 함
"""
from . import gui_report
from .conv_arrange import ConvArrange
from .letter_arrange import arrange
from .letter_cycle import PickLog
from .letter_place import LetterPlace
from .marker_gate import NO_MARKER
from .return_tray import OK, ReturnTray
from .return_tray import Result as ReturnResult
from .return_tray import speed
from .supply import Result as SupplyResult
from .supply import Supply


# picker 를 감싸 집기 전에 상태를 알린다.
class _PickSteps:
    def __init__(self, picker, step):
        self.picker, self.step = picker, step

    @property
    def carry_pose(self):
        return self.picker.carry_pose

    def pick(self, needed):
        self.step('M1_PICK')
        return self.picker.pick(needed)


# 밀기 실행(push_policy.PushRunner.execute)을 감싸 밀기 전에 상태를 알린다 (12/01 권오민). after 를 주면 민 뒤 그 상태로 되돌린다.
# pusher: 밀기를 가진 것 (PickWithPush, SupplyPush). 밀기가 없으면(runner 없음) 아무 일도 하지 않는다.
# 주문마다 다시 불러도 겹쳐 감기지 않게 처음의 execute 를 적어 둔다.
def _push_steps(pusher, step, state, after=None):
    runner = getattr(pusher, 'runner', None)
    if runner is None:
        return
    execute = getattr(runner, '_plain_execute', None) or runner.execute
    runner._plain_execute = execute

    def execute_with_step(plan):
        step(state)
        out = execute(plan)
        if after:
            step(after)
        return out
    runner.execute = execute_with_step


# placer 를 감싸 놓기 전에 상태를 알리고, 놓은 뒤 개수를 올린다.
class _PlaceSteps:
    def __init__(self, placer, step):
        self.placer, self.step = placer, step

    def place(self, *args, **kw):
        self.step('M1_PLACE')
        out = self.placer.place(*args, **kw)
        self.step('M1_PLACE', add=1)
        return out


class Parts:
    def __init__(self, robot, points, picker=None, letter_scan=None, box_detect=None, pusher=None,
                 belt_fix=None, start_belt=None, stop_belt=None, wait_arrived=None, marker_gate=None, log=print,
                 measure_stack=None, correct_stack=None):
        self.robot = robot
        self.pts = points
        self.picker = picker
        self.letter_scan = letter_scan
        self.marker_gate = marker_gate
        self.start_belt = start_belt or (lambda: None)
        self.log = log
        self._step = lambda state, add=0, warning=None: None
        self._order = None          # (word, digit, ArrangeResult, [PickResult]) 판 1 에 놓은 것
        self._pick_history = []     # 상자 2 에서 집은 자리 (탑 회수 때 자리가 모자라면 여기에 놓는다)
        self._scanning = True       # 상자 2 를 찍을 때 M2_SCAN 을 알릴지

        # 벨트 끝에서 큐브를 찍을 때마다 GUI 3D 화면에 그 큐브를 띄운다 (12/01 권오민). 보정값과 색은 그대로 돌려준다
        belt_fix = gui_report.belt_reporter(belt_fix, points)
        self.conv = ConvArrange(robot, points, wait_arrived=wait_arrived or (lambda timeout: False),
                                stop_conveyor=stop_belt, correct_pick=belt_fix,
                                read_color=(lambda: belt_fix.last_color) if belt_fix is not None else None,
                                log=log, measure_stack=measure_stack, correct_stack=correct_stack)
        self.supplier = None
        if box_detect is not None:
            def detect():
                if self._scanning:          # 회수·걸러내기 중에 찍을 때는 상태를 바꾸지 않는다
                    self._step('M2_SCAN')
                return box_detect()
            self.supplier = Supply(robot, points, detect=detect, stack=lambda layer: self.conv._place_on_stack(layer), log=log,
                                   pusher=pusher)
            pick = self.supplier._pick

            def pick_with_step(target):
                self._step('M2_PICK')
                return pick(target)
            self.supplier._pick = pick_with_step
            _push_steps(pusher, lambda state: self._step(state), 'M2_PUSH')     # 민 뒤에는 다시 찍으며 M2_SCAN 이 된다

        # 쌓기와 벨트 끝 집기는 상자 2 공급과 벨트 보충이 같이 쓴다. 상태 알림을 여기서 한 번만 붙인다
        place, pick_end, drop_fixed = self.conv._place_on_stack, self.conv._pick_at_end, self.conv._drop_in_box

        def place_on_stack(layer):
            self._step('M2_STACK')
            place(layer)
            self._step('M2_STACK', add=1)

        def pick_at_end():
            self._step('M2_PICK_END')
            return pick_end()

        def drop_in_box():
            if self.supplier is None:
                return drop_fixed()
            # 벨트 끝 → 판 2 위(관절 이동) → 상자 2 스캔 자세에서 큐브를 든 채 찍고 빈 곳에 놓는다
            if self.pts.get('P_STACK2_VIA') is not None:
                self.robot.move_point('P_STACK2_VIA', vel=speed(self.robot, self.pts, 'VEL_CARRY'))
            status = ReturnTray(self.robot, self.pts, log=self.log).drop_held_in_box2(self.look_box2)
            if status != OK:
                self.log(f'상자 2 빈 곳을 못 찾음 ({status}) → 고정 자리에 놓는다')
                drop_fixed()

        self.conv._place_on_stack = place_on_stack
        self.conv._pick_at_end = pick_at_end
        self.conv._drop_in_box = drop_in_box

    # ---------------------------------------------------------------- 상자 찍기 (회수용)
    def look_box2(self):
        self._scanning = False
        try:
            cubes = self.supplier.scan('P_SCAN_BOX2_0')
        finally:
            self._scanning = True
        if cubes is None:
            return None
        self.log(f'상자 2 에 큐브 {len(cubes)}개가 보임')
        return [(c.x, c.y) for c in cubes]

    def look_box1(self):
        cubes = self.letter_scan()
        if cubes is None:
            return None
        self.log(f'상자 1 에 큐브 {len(cubes)}개가 보임')
        return [(c.x, c.y) for c in cubes]

    # ---------------------------------------------------------------- 글자 (판 1)
    def letters(self, word, digit, step):
        if self.picker is None:
            raise RuntimeError('글자 집기가 준비되지 않았다 (글자 모델 경로를 확인)')
        if self.marker_gate is not None and not self.marker_gate.go(1):
            return ReturnResult(status=NO_MARKER)
        _push_steps(self.picker, step, 'M1_PUSH', after='M1_PICK')
        picks = PickLog(self.picker)         # 집은 자리를 적어 둔다 (회수 때 자리가 모자라면 거기에 놓는다)
        res = arrange(_PickSteps(picks, step), _PlaceSteps(LetterPlace(self.robot, self.pts, log=self.log), step),
                      self.pts, word, digit, log=self.log)
        self._order = (word, digit, res, picks.done)
        return res

    # ---------------------------------------------------------------- 상자 2 → 탑
    def supply(self, color, count, step):
        if self.supplier is None:
            raise RuntimeError('상자 2 카메라가 준비되지 않았다')
        self._step = step
        if self.marker_gate is not None and not self.marker_gate.go(2):
            return SupplyResult(NO_MARKER, shortage=count)
        res = self.supplier.supply([color] * count, first_layer=1)
        self._pick_history = list(res.pick_history)
        return res

    # ---------------------------------------------------------------- 벨트 → 탑 (큐브 1개)
    def belt(self, color, layer, step):
        self._step = step
        self.start_belt()
        return self.conv.pick_and_stack(layer, end_at_box=False, want=color)

    # ---------------------------------------------------------------- 회수
    def return_stack(self, layers):
        """판 2 의 탑을 상자 2 의 빈 곳으로 (stack_cycle 과 같은 방법)."""
        tray = ReturnTray(self.robot, self.pts, log=self.log)
        rescan = self.look_box2 if self.supplier is not None else None
        return tray.return_stack(layers, drop_xy=self._pick_history, rescan=rescan)

    def return_letters(self):
        """판 1 에 놓은 글자만 상자 1 의 빈 곳으로 (letter_cycle 과 같은 방법). 끝나면 P_HOME 에 선다."""
        if self._order is None or not self._order[2].placed:
            return ReturnResult(status=OK)
        word, digit, arranged, picks = self._order
        tray = ReturnTray(self.robot, self.pts, log=self.log)
        if self.letter_scan is None:
            return tray.return_letters(word, digit, only=[slot for _, slot in arranged.placed])
        # 놓은 순서와 집은 순서가 같다. 재잡기한 큐브는 상자에서 집은 각도를 모른다 (letter_cycle 과 같음)
        picked = {slot: (r.x, r.y, None if r.regrasped else r.final_rz)
                  for (_, slot), r in zip(arranged.placed, picks)}
        return tray.return_letters(word, digit, only=[slot for _, slot in arranged.placed], picked=picked, rescan=self.look_box1)

    def home(self):
        self.robot.move_point('P_HOME')

    # 다 만든 뒤 사람이 결과를 보는 동안 서 있을 자리로 간다 (12/02 권오민). 티칭점이 없으면 움직이지 않고 그 자리에 선다.
    def end_wait(self):
        if self.pts.get('P_END_WAIT') is not None:
            self.robot.move_point('P_END_WAIT')
