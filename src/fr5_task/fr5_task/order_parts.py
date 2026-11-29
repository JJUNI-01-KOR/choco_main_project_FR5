"""주문 흐름(order_flow)이 부르는 실제 동작 묶음 (김찬중). 세 사람의 파트를 한 로봇·한 카메라로 잇는다.

  글자 배열  : letter_arrange.arrange + LetterPick(+밀기) + LetterPlace   (김예은)
  상자 2 공급: supply.Supply → 쌓기는 ConvArrange._place_on_stack         (권오민 → 김찬중)
  벨트 보충  : ConvArrange.pick_and_stack(want=색)                          (김찬중)
  회수       : return_tray.ReturnTray                                       (권오민)

이 파일은 ROS 를 모른다. 카메라와 벨트는 함수로 받는다.
  picker            : pick(needed) 와 carry_pose 가 있는 것 (LetterPick 또는 밀기까지 하는 PickWithPush)
  box_detect()      : 상자 2 큐브 목록 또는 None (Supply 의 detect)
  belt_fix()        : 벨트 끝 보정 (dx, dy, drz) 또는 None. belt_fix.last_color 에 방금 본 색이 있다
  start_belt()      : 도착 신호를 지우고 벨트를 돌린다
  stop_belt()       : 벨트 정지
  wait_arrived(sec) : 끝단 센서에 큐브가 올 때까지 기다린다 -> bool
"""
from .conv_arrange import ConvArrange
from .letter_arrange import arrange
from .letter_place import LetterPlace
from .return_tray import ReturnTray
from .robot_io import offset_pose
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
    def __init__(self, robot, points, picker=None, box_detect=None, belt_fix=None,
                 start_belt=None, stop_belt=None, wait_arrived=None, log=print):
        self.robot = robot
        self.pts = points
        self.picker = picker
        self.box_detect = box_detect
        self.start_belt = start_belt or (lambda: None)
        self.log = log
        self._step = lambda state, add=0, warning=None: None

        self.conv = ConvArrange(robot, points, wait_arrived=wait_arrived or (lambda timeout: False),
                                stop_conveyor=stop_belt, correct_pick=belt_fix,
                                read_color=(lambda: belt_fix.last_color) if belt_fix is not None else None,
                                log=log)
        # 쌓기와 벨트 끝 집기는 상자 2 공급과 벨트 보충이 같이 쓴다. 상태 알림을 여기서 한 번만 붙인다
        place, pick_end = self.conv._place_on_stack, self.conv._pick_at_end

        def place_on_stack(layer):
            self._step('M2_STACK')
            place(layer)
            self._step('M2_STACK', add=1)

        def pick_at_end():
            self._step('M2_PICK_END')
            return pick_end()

        self.conv._place_on_stack, self.conv._pick_at_end = place_on_stack, pick_at_end

    # ---------------------------------------------------------------- 글자 (판 1)
    def letters(self, word, digit, step):
        if self.picker is None:
            raise RuntimeError('글자 집기가 준비되지 않았다 (글자 모델 경로를 확인)')
        return arrange(_PickSteps(self.picker, step), _PlaceSteps(LetterPlace(self.robot, self.pts, log=self.log), step),
                       self.pts, word, digit, log=self.log)

    # ---------------------------------------------------------------- 상자 2 → 탑
    def supply(self, color, count, step):
        if self.box_detect is None:
            raise RuntimeError('상자 2 카메라가 준비되지 않았다')
        self._step = step

        def detect():
            step('M2_SCAN')
            return self.box_detect()

        supply = Supply(self.robot, self.pts, detect=detect, stack=self.conv._place_on_stack, log=self.log)
        pick = supply._pick

        def pick_with_step(target):
            step('M2_PICK')
            return pick(target)

        supply._pick = pick_with_step
        return supply.supply([color] * count, first_layer=1)

    # ---------------------------------------------------------------- 벨트 → 탑 (큐브 1개)
    def belt(self, color, layer, step):
        self._step = step
        self.start_belt()
        return self.conv.pick_and_stack(layer, end_at_box=False, want=color)

    # ---------------------------------------------------------------- 회수, 홈
    def return_stack(self, layers):
        # 상자 2 에는 벨트에서 걸러낸 큐브가 이미 누워 있을 수 있다. 그 자리를 건너뛰고,
        # 걸러낼 때와 같은 높이(BOX2_DROP_RAISE)에서 놓는다 (P_BOX2_DROP 높이까지 내리면 누운 큐브를 누른다)
        tray = ReturnTray(self.robot, self.pts, log=self.log)
        base, skip = tray.drop_pose, self.conv._dropped
        rise = float(self.pts.get('BOX2_DROP_RAISE', 20.0))
        tray.drop_pose = lambda n: offset_pose(base(n + skip), dz=rise)
        return tray.return_stack(layers)

    def home(self):
        self.robot.move_point('P_HOME')
