"""상자 1 에서 집을 글자 큐브 고르기 (김예은). ROS·로봇을 모르는 순수 계산.

주문 글자는 순서대로 집지 않는다 (설계서 1.1): 아직 필요한 글자 중 지금 잡을 수 있는 큐브를 집고,
놓는 자리만 주문 순서를 따른다.

큐브마다 세 가지 중 하나다.
  DIRECT : 글자 위·아래 면 사이가 열려 있다 → 바로 집어서 놓으면 글자가 선다
  REGRASP: 좌·우 면 쪽만 열려 있다 → 집어서 빈 자리에 내려놓고 위·아래 면으로 다시 잡는다
  BLOCKED: 두 축 모두 막혔다 → 먼저 밀어서 틈을 만들어야 한다 (강화학습 밀기)
"""
import math
from collections import Counter
from dataclasses import dataclass

DIRECT, REGRASP, BLOCKED = 'DIRECT', 'REGRASP', 'BLOCKED'


@dataclass
class Candidate:
    label: str
    x: float                # 큐브 중심 (거리 비교용이라 어느 평면 좌표든 같은 단위면 된다)
    y: float
    open_up_down: bool      # 글자 위·아래 면 사이가 열림
    open_left_right: bool   # 글자 좌·우 면 사이가 열림
    ref: object = None      # 호출한 쪽이 붙이는 꼬리표 (검출 결과 등)

    @property
    def kind(self):
        if self.open_up_down:
            return DIRECT
        return REGRASP if self.open_left_right else BLOCKED


def open_faces(up_deg, yaw_deg, grip_ok_0, grip_ok_90):
    """글자 위쪽 방향과 큐브 축에서 (위·아래 면 열림, 좌·우 면 열림)을 구한다.

    up_deg, yaw_deg 는 같은 좌표(사진)의 각도다. 큐브의 0° 축(손가락이 yaw 방향으로 닫힘)과
    글자 위쪽이 나란하면(차이가 0° 또는 180° 근처) 위·아래 면이 0° 축 면이다.
    """
    rel = (up_deg - yaw_deg) % 180.0
    along_axis0 = rel < 45.0 or rel > 135.0
    return (grip_ok_0, grip_ok_90) if along_axis0 else (grip_ok_90, grip_ok_0)


def clearance(c, others):
    """다른 큐브까지 가장 가까운 거리. 클수록 옆 큐브를 덜 건드린다."""
    return min((math.hypot(o.x - c.x, o.y - c.y) for o in others if o is not c), default=1e9)


def choose(cands, needed):
    """필요한 글자(Counter 또는 {글자: 개수}) 중 지금 집을 큐브 하나. 없으면 None.

    DIRECT 를 먼저, 없으면 REGRASP. 같은 종류끼리는 다른 큐브에서 가장 먼 것.
    """
    need = Counter(needed)
    pool = [c for c in cands if need.get(c.label, 0) > 0 and c.kind != BLOCKED]
    if not pool:
        return None
    rank = {DIRECT: 0, REGRASP: 1}
    return min(pool, key=lambda c: (rank[c.kind], -clearance(c, cands)))


def summarize(cands, needed):
    """주문 글자별로 {글자: {'need': 필요 개수, DIRECT: n, REGRASP: n, BLOCKED: n}}."""
    need = Counter(needed)
    out = {}
    for label, n in need.items():
        kinds = Counter(c.kind for c in cands if c.label == label)
        out[label] = {'need': n, DIRECT: kinds[DIRECT], REGRASP: kinds[REGRASP], BLOCKED: kinds[BLOCKED]}
    return out


def can_finish(cands, needed):
    """지금 장면에서 밀지 않고 주문을 다 채울 수 있는가. 못 채우면 부족한 {글자: 개수}."""
    short = {}
    for label, s in summarize(cands, needed).items():
        free = s[DIRECT] + s[REGRASP]
        if free < s['need']:
            short[label] = s['need'] - free
    return short
