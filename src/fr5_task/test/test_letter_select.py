# letter_select 시험. 실행: python3 -m pytest src/fr5_task/test/test_letter_select.py
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_task.letter_select import (BLOCKED, DIRECT, REGRASP, Candidate, can_finish,   # noqa: E402
                                    choose, open_faces, summarize)


def cube(label, x, y, ud=True, lr=True):
    return Candidate(label, x, y, ud, lr)


def test_kind():
    assert cube('A', 0, 0, True, False).kind == DIRECT
    assert cube('A', 0, 0, True, True).kind == DIRECT
    assert cube('A', 0, 0, False, True).kind == REGRASP
    assert cube('A', 0, 0, False, False).kind == BLOCKED


def test_open_faces_up_along_axis0():
    # 글자 위쪽이 큐브 0° 축 방향(차이 0° 또는 180°)이면 위·아래 면 = 0° 축 면
    assert open_faces(-90, -90, True, False) == (True, False)
    assert open_faces(90, -90, True, False) == (True, False)      # 180° 차이
    assert open_faces(0, -90, True, False) == (False, True)       # 90° 차이 → 위·아래 면 = 90° 축 면


def test_choose_prefers_direct_over_regrasp_and_ignores_blocked_and_unneeded():
    cands = [cube('E', 0, 0, False, True), cube('E', 100, 0, True, True),
             cube('E', 200, 0, False, False), cube('Z', 300, 0)]
    pick = choose(cands, {'E': 1})
    assert pick.x == 100 and pick.kind == DIRECT
    assert choose(cands, {'Q': 1}) is None                  # 필요한 글자가 상자에 없다
    assert choose([cube('E', 0, 0, False, False)], {'E': 1}) is None   # 막혀서 못 집는다


def test_choose_regrasp_when_no_direct():
    cands = [cube('L', 0, 0, False, True), cube('L', 50, 0, False, False)]
    assert choose(cands, {'L': 2}).kind == REGRASP


def test_choose_takes_the_one_farthest_from_others():
    cands = [cube('L', 0, 0), cube('L', 100, 0), cube('P', 110, 0), cube('P', 400, 400)]
    assert choose(cands, {'L': 1}).x == 0          # (0,0) 은 가장 가까운 이웃이 100, (100,0)은 10


def test_choose_respects_count_zero():
    assert choose([cube('E', 0, 0)], Counter({'E': 0})) is None


def test_summarize_and_can_finish():
    cands = [cube('L', 0, 0), cube('L', 80, 0, False, True), cube('L', 160, 0, False, False),
             cube('E', 0, 90, False, False)]
    s = summarize(cands, {'L': 2, 'E': 1})
    assert s['L'] == {'need': 2, DIRECT: 1, REGRASP: 1, BLOCKED: 1}
    assert s['E'][BLOCKED] == 1
    assert can_finish(cands, {'L': 2}) == {}
    assert can_finish(cands, {'L': 2, 'E': 1}) == {'E': 1}      # E 는 막혀서 밀어야 한다
    assert can_finish(cands, {'L': 3}) == {'L': 1}
