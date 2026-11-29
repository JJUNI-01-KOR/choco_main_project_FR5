"""주문 한 건의 순서 (김찬중, 통합설계 11/24). 글자 배열 → 상자 2 에서 쌓기 → 모자라면 벨트에서 받기 → 회수 → 홈.

이 파일은 ROS·로봇·카메라를 모른다. 실제 동작은 parts(order_parts.Parts 와 같은 모양)가 한다.
  parts.letters(word, digit, step)   -> .ok, .status           글자를 판 1 에 배열 (김예은 파트)
  parts.supply(color, count, step)   -> .ok, .status, .placed  상자 2 에서 집어 탑에 쌓기 (권오민 파트)
  parts.belt(color, layer, step)     -> .status (OK/OTHER/LOST/GRIP_FAILED)  벨트 큐브 1개 처리 (김찬중 파트)
  parts.return_stack(layers)         -> .ok                    탑을 상자 2 로 회수 (권오민 파트)
  parts.home()
step(state, add=0) 은 parts 가 지금 무엇을 하는지 알릴 때 부른다. add 는 방금 끝낸 큐브 수.

오류 처리 (통합설계): 하나라도 실패하면 쌓아 둔 탑을 상자 2 로 되돌리고 홈으로 간다.
글자 큐브 회수는 아직 없다. 판 1 의 글자는 사람이 치운다.
비상 정지(EStop)와 로봇 오류(RobotError)는 여기서 잡지 않는다. 그때는 로봇을 더 움직이지 않는다.
"""
import time
from dataclasses import dataclass

OK = 'OK'
ERROR = 'ERROR'
COLORS = ('red', 'orange', 'yellow', 'green', 'blue', 'purple')


@dataclass
class Order:
    word: str = ''          # 판 1 에 놓을 글자 (예: YELLOW). 비면 글자 배열을 건너뛴다
    digit: str = ''         # 판 1 맨 끝 숫자 (예: 2)
    color: str = ''         # 판 2 에 쌓을 색 (예: yellow). 비면 쌓기를 건너뛴다
    count: int = 0          # 쌓을 층 수 (1~3)

    @property
    def total(self):
        return len(self.word) + len(self.digit) + self.count


@dataclass
class Result:
    status: str = OK
    letters: int = 0        # 판 1 에 놓은 글자 수
    stacked: int = 0        # 탑에 쌓은 층 수 (회수 전)
    from_belt: int = 0      # 그중 벨트에서 받은 수
    rejected: int = 0       # 벨트에서 다른 색이라 상자 2 로 보낸 수
    returned: bool = False  # 탑을 상자 2 로 되돌렸는지
    message: str = ''
    duration_s: float = 0.0

    @property
    def ok(self):
        return self.status == OK


def parse_order(letters, stack_colors):
    """GUI 가 보내는 값(letters 'YELLOW2', stack_colors ['yellow', 'yellow'])을 Order 로 바꾼다.

    잘못된 주문이면 ValueError. 통합 주문은 색 한 가지만 쌓는다.
    """
    letters = (letters or '').strip().upper()
    word = letters.rstrip('0123456789')
    digit = letters[len(word):]
    colors = [c.strip().lower() for c in stack_colors or [] if c.strip()]
    if not word and not colors:
        raise ValueError('주문이 비어 있다')
    if len(digit) > 1:
        raise ValueError(f'숫자는 한 자리만: {letters}')
    if colors:
        if len(set(colors)) != 1:
            raise ValueError(f'쌓는 색은 한 가지만: {colors}')
        if colors[0] not in COLORS:
            raise ValueError(f'모르는 색: {colors[0]}')
        if not 1 <= len(colors) <= 3:
            raise ValueError('층 수는 1~3')
    return Order(word, digit, colors[0] if colors else '', len(colors))


class OrderFlow:
    def __init__(self, parts, report=None, log=print, max_other=6, hold_s=0.0, sleep=time.sleep):
        """report(state, done, total, warning): 상태가 바뀔 때마다 부른다 (/task/status 로 나간다).

        max_other: 벨트에서 주문 색이 아닌 큐브를 이만큼 넘게 걸러내면 포기한다.
        hold_s: 다 만든 뒤 회수하기 전에 결과를 보여 주는 시간.
        """
        self.parts = parts
        self.report = report or (lambda state, done, total, warning: None)
        self.log = log
        self.max_other = max_other
        self.hold_s = hold_s
        self.sleep = sleep
        self.state, self.done, self.total, self.warning = 'IDLE', 0, 0, ''

    def step(self, state, add=0, warning=None):
        self.state = state
        self.done += add
        if warning is not None:
            self.warning = warning
        self.report(self.state, self.done, self.total, self.warning)

    def run(self, order, do_return=True):
        t0 = time.monotonic()
        result = Result()
        self.done, self.total, self.warning = 0, order.total, ''
        self.log(f'주문 시작: 글자 {order.word}{order.digit or ""} / {order.color or "-"} {order.count}층')

        problem = self._make(order, result)
        if problem:
            self.log(f'오류: {problem} → 탑을 되돌리고 홈으로')
            result.status, result.message = ERROR, problem
            if result.letters:
                problem += '. 판 1 의 글자는 손으로 상자 1 에 넣어 주세요'
            self.step('ERROR', warning=problem)
        elif self.hold_s > 0 and do_return:
            self.sleep(self.hold_s)

        if result.stacked and (problem or do_return):
            self.step('M2_RETURN')
            back = self.parts.return_stack(result.stacked)
            result.returned = back.ok
            if not back.ok:
                result.status = ERROR
                result.message = (result.message + '. ' if result.message else '') + '탑 회수 실패'
                self.warning = (self.warning + '. ' if self.warning else '') + '탑 회수 실패. 판 2 를 손으로 치워 주세요'
        self.step('HOME')
        self.parts.home()
        self.step('IDLE')           # 경고는 다음 주문 전까지 남겨 둔다
        result.duration_s = time.monotonic() - t0
        self.log(f'주문 끝: {result.status}, 글자 {result.letters}개, 탑 {result.stacked}층 '
                 f'(벨트 {result.from_belt}, 걸러냄 {result.rejected}), {result.duration_s:.0f}초')
        return result

    # 주문대로 만든다. 문제가 생기면 그 내용을 글로 돌려준다 (없으면 빈 문자열).
    def _make(self, order, result):
        if order.word:
            self.step('M1_SCAN')
            before = self.done
            res = self.parts.letters(order.word, order.digit, self.step)
            result.letters = self.done - before
            if not res.ok:
                return f'글자 배열 실패 ({res.status})'

        if order.color:
            self.step('M2_COUNT')
            res = self.parts.supply(order.color, order.count, self.step)
            result.stacked = res.placed
            if not res.ok:
                return f'상자 2 에서 집기 실패 ({res.status})'
            short = order.count - result.stacked
            if short:
                self.step('M2_WAIT_END', warning=f'{order.color} {short}개 부족. 벨트에서 받는 중')
            while result.stacked < order.count:
                self.step('M2_WAIT_END')
                res = self.parts.belt(order.color, result.stacked + 1, self.step)
                if res.status == 'OK':
                    result.stacked += 1
                    result.from_belt += 1
                elif res.status == 'OTHER':
                    result.rejected += 1
                    if result.rejected > self.max_other:
                        return f'벨트에서 {order.color} 이(가) 나오지 않음 (다른 색 {result.rejected}개)'
                elif res.status == 'LOST':
                    return f'벨트에 큐브가 없음 ({order.color} {order.count - result.stacked}개 부족)'
                else:
                    return f'벨트 끝에서 집기 실패 ({res.status})'
            self.warning = ''
        return ''
