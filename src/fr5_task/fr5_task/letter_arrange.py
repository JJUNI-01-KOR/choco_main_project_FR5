"""김예은 파트: 주문(단어 + 숫자)의 글자를 하나씩 집어 판 1 에 놓기. letter_layout + letter_pick + letter_place.

집는 순서는 잡기 쉬운 순서이고 놓는 자리만 주문 순서를 따른다 (설계서 1.1).
같은 글자가 두 번이면 앞 자리부터 채운다. 하나라도 못 집으면 거기서 멈추고 남은 자리를 돌려준다.
"""
from collections import Counter
from dataclasses import dataclass, field

from .letter_layout import layout
from .letter_pick import OK


@dataclass
class ArrangeResult:
    status: str
    placed: list = field(default_factory=list)      # [(글자, 자리 번호)] 놓은 순서
    remaining: list = field(default_factory=list)   # 못 채운 [(글자, 자리 번호)]

    @property
    def ok(self):
        return self.status == OK


def arrange(picker, placer, points, word, digit='', log=print):
    """자리 번호는 0 부터, 숫자는 마지막 번호."""
    slots = layout(points, word, digit)             # 움직이기 전에 계산 (티칭이 틀리면 여기서 멈춘다)
    free = {}
    for i, (label, x, y, z) in enumerate(slots):
        free.setdefault(label, []).append((i, x, y, z))
        log(f'자리 {i}: {label} → ({x:.1f}, {y:.1f}, z {z:.1f})')
    needed = Counter(s[0] for s in slots)
    result = ArrangeResult(OK)
    while sum(needed.values()):
        res = picker.pick(+needed)
        if not res.ok:
            result.status = res.status
            break
        i, x, y, z = free[res.label].pop(0)
        log(f'{res.label} → 자리 {i}')
        placer.place(x, y, z, res.place_rz, here=picker.carry_pose, back_to='P_SCAN_BOX1_0')
        needed[res.label] -= 1
        result.placed.append((res.label, i))
    result.remaining = sorted(((label, s[0]) for label, left in free.items() for s in left), key=lambda r: r[1])
    return result
