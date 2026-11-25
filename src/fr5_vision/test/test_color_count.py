# color_count 시험. 검출 결과 대신 label 만 가진 가짜를 쓴다.
# 실행: python3 -m pytest src/fr5_vision/test/test_color_count.py
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_vision.color_count import (box_log, check_refill, conv_log,      # noqa: E402
                                    count_colors, find_shortage)

LABELS = ['red', 'orange', 'yellow', 'green', 'blue', 'purple']


# {색: 개수} 만큼 가짜 검출 결과를 만든다.
def fake(**n):
    return [SimpleNamespace(label=label) for label, k in n.items() for _ in range(k)]


# 빨강만 2개이고 나머지는 3개인 상자.
def box_missing_one_red():
    return count_colors(fake(red=2, orange=3, yellow=3, green=3, blue=3, purple=3), LABELS)


def test_count_includes_colors_with_zero():
    counts = count_colors(fake(red=2, blue=1), LABELS)
    assert counts == {'red': 2, 'orange': 0, 'yellow': 0, 'green': 0, 'blue': 1, 'purple': 0}


def test_shortage_lists_only_missing_colors():
    assert find_shortage(box_missing_one_red()) == {'red': 1}
    assert find_shortage(count_colors(fake(red=3), ['red'])) == {}


def test_shortage_with_need_per_color():
    counts = count_colors(fake(red=2, blue=1), ['red', 'blue'])
    assert find_shortage(counts, {'red': 2, 'blue': 3}) == {'blue': 2}


def test_box_log_reports_total_colors_and_shortage():
    counts = box_missing_one_red()
    assert box_log(counts, find_shortage(counts)) == [
        '[상자 2] 색상 큐브 17개 인식',
        '[상자 2] 빨강 2, 주황 3, 노랑 3, 초록 3, 파랑 3, 보라 3',
        '[상자 2] 빨강 부족 (1개), 컨베이어에서 확인 필요',
    ]


def test_box_log_when_nothing_missing():
    counts = count_colors(fake(red=3), ['red'])
    assert box_log(counts, {})[-1] == '[상자 2] 부족한 색상 없음'


def test_conv_log_sum_matches():
    box = box_missing_one_red()
    conv = count_colors(fake(red=1), LABELS)
    refill = check_refill(find_shortage(box), box, conv)
    assert refill == {'red': (2, 1, 0)}
    assert conv_log(conv, refill) == [
        '[컨베이어] 색상 큐브 1개 인식: 빨강 1',
        '[컨베이어] 부족한 색상 발견: 빨강 2 + 1 = 3개, 합 맞음',
    ]


def test_conv_log_still_missing():
    box = box_missing_one_red()
    conv = count_colors(fake(blue=1), LABELS)        # 벨트에 다른 색만 있음
    lines = conv_log(conv, check_refill(find_shortage(box), box, conv))
    assert lines == [
        '[컨베이어] 색상 큐브 1개 인식: 파랑 1',
        '[컨베이어] 빨강 2 + 0 = 2개, 아직 1개 부족',
    ]


def test_conv_log_more_than_needed():
    box = box_missing_one_red()
    conv = count_colors(fake(red=2), LABELS)
    lines = conv_log(conv, check_refill(find_shortage(box), box, conv))
    assert lines[-1] == '[컨베이어] 빨강 2 + 2 = 4개, 기준보다 1개 많음'


def test_conv_log_empty_belt():
    box = box_missing_one_red()
    conv = count_colors([], LABELS)
    lines = conv_log(conv, check_refill(find_shortage(box), box, conv))
    assert lines[0] == '[컨베이어] 색상 큐브 0개 인식'
