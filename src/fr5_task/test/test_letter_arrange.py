# letter_arrange 시험: 집기·놓기를 가짜로 두고 자리 배정과 중단만 본다.
# 실행: python3 -m pytest src/fr5_task/test/test_letter_arrange.py
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from fr5_task.letter_arrange import arrange                  # noqa: E402
from fr5_task.letter_layout import layout                    # noqa: E402
from fr5_task.points import Points                           # noqa: E402

PTS = Points(os.path.join(HERE, '..', 'config', 'points.yaml'))


class Picker:
    carry_pose = [0.0] * 6

    def __init__(self, order):
        self.order, self.asked = list(order), []

    def pick(self, needed):
        self.asked.append(dict(needed))
        if not self.order:
            return SimpleNamespace(ok=False, status='NOT_FOUND')
        return SimpleNamespace(ok=True, status='OK', label=self.order.pop(0), place_rz=91.15)


class Placer:
    def __init__(self):
        self.done = []

    def place(self, x, y, z, rz, here=None, back_to=None):
        self.done.append((x, y, z))


def run(order, word='GREEN', digit='2'):
    picker, placer = Picker(order), Placer()
    return arrange(picker, placer, PTS, word, digit, log=lambda *_: None), picker, placer


def test_any_pick_order_goes_to_word_slots_and_duplicates_fill_front_first():
    res, picker, placer = run(['E', '2', 'N', 'E', 'G', 'R'])
    assert res.ok and not res.remaining
    assert res.placed == [('E', 2), ('2', 5), ('N', 4), ('E', 3), ('G', 0), ('R', 1)]
    slots = layout(PTS, 'GREEN', '2')
    assert placer.done == [slots[i][1:] for _, i in res.placed]
    assert 'E' not in picker.asked[-1]                  # 다 채운 글자는 더 찾지 않는다


def test_stops_and_reports_remaining_when_a_cube_cannot_be_picked():
    res, _, placer = run(['R'], word='RED', digit='1')
    assert res.status == 'NOT_FOUND' and not res.ok
    assert res.placed == [('R', 0)] and len(placer.done) == 1
    assert res.remaining == [('E', 1), ('D', 2), ('1', 3)]
