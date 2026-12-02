# 권오민 파트: 모드 1 한 바퀴. 글자 집기 → 판 1 에 나열 (김예은 letter_arrange) → 상자 1 로 회수 (return_tray).
#
# 흐름:
#   나열 → 사람이 판을 보고 Enter → 빈손으로 상자 1 을 한 번 스캔 (자리가 아예 모자라면 여기서 멈춤)
#   → 큐브를 들고 스캔 자세를 지날 때마다 다시 찍어 그 큐브의 빈 자리를 골라 회수 → P_HOME
# 놓을 자리는 넓은 빈 곳(45 mm)이 먼저고, 모자라면 좁은 빈 곳(35 mm)이다 (12/02 부터 집었던 자리는 안 쓴다).
# 집은 자리와 손목 각도는 전처럼 받아 적지만 회수에서는 쓰지 않는다.
#
# 나열이 중간에 멈췄으면(글자를 못 찾음 등) 놓인 큐브만 회수할지 묻는다.
# 로봇 오류·비상 정지는 예외로 올라가므로 여기서 회수하지 않는다 (호출한 쪽이 멈춘다).
# 이 파일은 ROS 와 카메라를 모른다. 스캔은 함수(scan)로 받는다.
from dataclasses import dataclass

from .letter_arrange import arrange


@dataclass
class CycleResult:
    arranged: object            # letter_arrange.ArrangeResult
    returned: object = None     # return_tray.Result. 회수를 하지 않았으면 None
    note: str = ''              # 회수를 하지 않은 이유

    @property
    def ok(self):
        return self.arranged.ok and self.returned is not None and self.returned.ok


# 집기를 그대로 부르면서 성공한 결과만 차례로 적어 둔다 (나열 코드는 고치지 않는다).
class PickLog:
    def __init__(self, picker):
        self.picker = picker
        self.done = []

    @property
    def carry_pose(self):
        return self.picker.carry_pose

    def pick(self, needed):
        res = self.picker.pick(needed)
        if res.ok:
            self.done.append(res)
        return res


# 나열하고 회수까지 한 바퀴 돈다.
#   picker, placer : 나열에 쓰는 것 그대로 (LetterPick 또는 밀기를 붙인 것, LetterPlace)
#   tray  : ReturnTray
#   scan  : 상자 1 을 찍어 큐브 목록(.x, .y 가 로봇 좌표)을 돌려주는 함수. 답이 없으면 None (LetterPick.scan)
#   ask   : 물어볼 글을 받아 사람의 답을 돌려주는 함수. 'q' 면 회수하지 않는다
def run_cycle(picker, placer, tray, points, word, digit='', scan=None, ask=input, log=print):
    picker = PickLog(picker)
    arranged = arrange(picker, placer, points, word, digit, log=log)
    if not arranged.placed:
        log(f'판 1 에 놓인 큐브가 없다 ({arranged.status}) → 회수할 것이 없음')
        return CycleResult(arranged, note='놓인 큐브 없음')

    count = len(arranged.placed)
    if arranged.ok:
        question = f'\n나열 끝 ({count}개). 판을 확인하고 회수하려면 Enter, 그대로 두려면 q + Enter: '
    else:
        question = (f'\n나열이 {arranged.status} 로 멈췄다. 놓인 {count}개만 회수하려면 Enter, '
                    f'그대로 두려면 q + Enter: ')
    if ask(question).strip().lower() == 'q':
        return CycleResult(arranged, note='사람이 회수를 건너뜀')

    # 상자 1 을 찍어 큐브 중심 [(x, y)] 를 돌려준다. 카메라에서 답이 없으면 None.
    def look():
        cubes = scan()
        if cubes is None:
            return None
        log(f'상자 1 에 큐브 {len(cubes)}개가 보임')
        return [(c.x, c.y) for c in cubes]

    occupied = None
    if scan is not None:
        occupied = look()
        if occupied is None:
            log('카메라에서 답이 없어 상자 1 의 빈 자리를 확인하지 못함 → 회수하지 않음')
            return CycleResult(arranged, note='스캔 실패')

    only = [slot for _, slot in arranged.placed]
    # 놓은 순서와 집은 순서가 같다. 재잡기한 큐브는 상자에서 집은 각도가 결과에 없어 각도를 넘기지 않는다
    picked = {slot: (res.x, res.y, None if getattr(res, 'regrasped', False) else getattr(res, 'final_rz', None))
              for (_, slot), res in zip(arranged.placed, picker.done) if getattr(res, 'x', None) is not None}
    returned = tray.return_letters(word, digit, only=only, occupied=occupied, picked=picked,
                                   rescan=look if scan is not None else None)
    return CycleResult(arranged, returned, note='' if returned.ok else returned.status)
