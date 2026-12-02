# 권오민 파트: 모드 2 한 바퀴 (벨트 없이). 상자 2 에서 색 큐브를 집어 판 2 에 쌓고 (supply + 김찬중 쌓기 함수),
# 다시 상자 2 로 회수한다 (return_tray). 글자 쪽 letter_cycle 과 같은 모양이다.
#
# 흐름:
#   공급·쌓기 → 사람이 탑을 보고 Enter
#   → 위층부터 하나씩: 탑에서 집기 → 큐브를 든 채 상자 2 를 찍어 빈 자리를 골라 놓기 → P_HOME
# 회수를 시작하면 바로 탑을 집으러 간다 (11/27: 시작 전에 상자를 먼저 보러 가지 않는다).
# 든 채로 보니 자리가 없거나 카메라에서 답이 없으면 탑에 도로 올려놓고 멈춘다.
# 놓을 자리는 넓은 빈 곳(45 mm)이 먼저고, 모자라면 좁은 빈 곳(35 mm)이다. 그것도 없으면 멈춘다 (12/02 부터 집었던 자리는 안 쓴다).
#
# 공급이 중간에 멈췄으면(큐브가 모자람, 못 잡음) 쌓인 층만 회수할지 묻는다.
# 로봇 오류·비상 정지는 예외로 올라가므로 여기서 회수하지 않는다 (호출한 쪽이 멈춘다).
# 모자란 큐브를 벨트에서 받는 것(김찬중 파트)은 여기 없다. 그 연결은 task_manager 가 맡는다.
# 이 파일은 ROS 와 카메라를 모른다.
from dataclasses import dataclass


@dataclass
class CycleResult:
    supplied: object            # supply.Result
    returned: object = None     # return_tray.Result. 회수를 하지 않았으면 None
    layers: int = 0             # 회수를 시작할 때 탑의 층 수
    note: str = ''              # 회수를 하지 않은 이유

    @property
    def ok(self):
        return (self.supplied.ok and not self.supplied.shortage
                and self.returned is not None and self.returned.ok)


# 쌓고 회수까지 한 바퀴 돈다.
#   supply : Supply (stack 에 쌓기 함수가 연결된 것). 상자 2 스캔도 이것으로 한다
#   tray   : ReturnTray
#   colors : 탑에 쌓을 색 목록 (예: ['yellow', 'yellow', 'red'])
#   first_layer : 첫 큐브를 놓을 층. 탑이 비어 있으면 1. 이미 쌓여 있던 층도 같이 회수한다
#   ask    : 물어볼 글을 받아 사람의 답을 돌려주는 함수. 'q' 면 회수하지 않는다
#   home   : 다 되돌린 뒤 갈 점 이름. None 이면 탑 위에서 끝난다
def run_stack_cycle(supply, tray, colors, first_layer=1, ask=input, log=print, home='P_HOME'):
    supplied = supply.supply(colors, first_layer=first_layer)
    layers = first_layer - 1 + supplied.placed
    if layers < 1:
        log(f'판 2 에 쌓인 큐브가 없다 ({supplied.status}) → 회수할 것이 없음')
        return CycleResult(supplied, note='쌓인 큐브 없음')

    if supplied.ok and not supplied.shortage:
        question = f'\n쌓기 끝 ({layers}층). 탑을 확인하고 회수하려면 Enter, 그대로 두려면 q + Enter: '
    else:
        why = supplied.status if not supplied.ok else f'{supplied.shortage}개 모자람'
        question = f'\n쌓기가 멈췄다 ({why}). 쌓인 {layers}층만 회수하려면 Enter, 그대로 두려면 q + Enter: '
    if ask(question).strip().lower() == 'q':
        return CycleResult(supplied, layers=layers, note='사람이 회수를 건너뜀')

    # 상자 2 스캔 자세로 가서 찍고 큐브 중심 [(x, y)] 를 돌려준다. 카메라에서 답이 없으면 None.
    def look():
        cubes = supply.scan('P_SCAN_BOX2_0')
        if cubes is None:
            return None
        log(f'상자 2 에 큐브 {len(cubes)}개가 보임')
        return [(c.x, c.y) for c in cubes]

    # 집었던 자리는 뒤에서부터 쓴다 (맨 위층 = 마지막에 집은 큐브)
    returned = tray.return_stack(layers, drop_xy=supplied.pick_history, rescan=look)
    if returned.ok and home is not None:
        tray.robot.move_point(home)         # 못 잡았거나 멈췄으면 그 자리에 서 있는다 (어디서 멈췄는지 보려고)
    return CycleResult(supplied, returned, layers=layers, note='' if returned.ok else returned.status)
