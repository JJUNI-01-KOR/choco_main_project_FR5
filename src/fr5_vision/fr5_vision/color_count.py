# 색별 개수 세기와 부족 판정 (권오민). ROS 와 카메라를 모르는 순수 함수다.
#
# 흐름: 상자 2 검출 결과 → 색별 개수 → 기준보다 모자란 색과 개수 (shortage)
#       → 벨트 검출 결과의 개수를 더해 합이 기준과 맞는지 확인
# 로그 문장도 여기서 만든다. 찍는 쪽(tools/vision/count_check.py, 나중에 supply.py)은 그대로 출력만 한다.

NEED_PER_COLOR = 3      # 색마다 있어야 하는 개수 (6색 × 3 = 18개)
KOR = {'red': '빨강', 'orange': '주황', 'yellow': '노랑',
       'green': '초록', 'blue': '파랑', 'purple': '보라'}


# 색 이름을 로그에 쓸 한글로 바꾼다. 모르는 이름은 그대로 둔다.
def kor(label):
    return KOR.get(label, label)


# 검출 결과(label 을 가진 것들)를 색별 개수로 센다. labels 에 있는 색은 0개여도 넣는다.
def count_colors(found, labels):
    counts = {label: 0 for label in labels}
    for d in found:
        counts[d.label] = counts.get(d.label, 0) + 1
    return counts


# 기준보다 모자란 색만 {색: 모자란 개수} 로 돌려준다. need 는 숫자 하나거나 {색: 개수}.
def find_shortage(counts, need=NEED_PER_COLOR):
    shortage = {}
    for label, n in counts.items():
        want = need.get(label, 0) if isinstance(need, dict) else need
        if n < want:
            shortage[label] = want - n
    return shortage


# 모자랐던 색마다 (상자 개수, 벨트 개수, 아직 모자란 개수) 를 돌려준다.
# 아직 모자란 개수가 0 이면 합이 맞은 것이고, 음수면 기준보다 많은 것이다.
def check_refill(shortage, box_counts, conv_counts):
    result = {}
    for label, missing in shortage.items():
        on_conv = conv_counts.get(label, 0)
        result[label] = (box_counts.get(label, 0), on_conv, missing - on_conv)
    return result


# '빨강 2, 주황 3' 같은 개수 나열.
def _list_counts(counts, skip_zero=False):
    return ', '.join(f'{kor(k)} {v}' for k, v in counts.items() if v or not skip_zero)


# 상자 2 를 찍은 뒤 보여줄 로그 줄들.
def box_log(counts, shortage):
    lines = [f'[상자 2] 색상 큐브 {sum(counts.values())}개 인식',
             f'[상자 2] {_list_counts(counts)}']
    for label, missing in shortage.items():
        lines.append(f'[상자 2] {kor(label)} 부족 ({missing}개), 컨베이어에서 확인 필요')
    if not shortage:
        lines.append('[상자 2] 부족한 색상 없음')
    return lines


# 벨트를 찍은 뒤 보여줄 로그 줄들. refill 은 check_refill() 의 결과다.
def conv_log(conv_counts, refill):
    total = sum(conv_counts.values())
    seen = _list_counts(conv_counts, skip_zero=True)
    lines = [f'[컨베이어] 색상 큐브 {total}개 인식' + (f': {seen}' if seen else '')]
    for label, (in_box, on_conv, left) in refill.items():
        math = f'{kor(label)} {in_box} + {on_conv} = {in_box + on_conv}개'
        if left == 0:
            lines.append(f'[컨베이어] 부족한 색상 발견: {math}, 합 맞음')
        elif left > 0:
            lines.append(f'[컨베이어] {math}, 아직 {left}개 부족')
        else:
            lines.append(f'[컨베이어] {math}, 기준보다 {-left}개 많음')
    if not refill:
        lines.append('[컨베이어] 확인할 부족 색상 없음')
    return lines
