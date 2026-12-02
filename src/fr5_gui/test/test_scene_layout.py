# scene_layout 시험. 배치도 치수와 실제 티칭값(points.yaml)이 서로 맞는지 본다.
# 실행: python3 -m pytest src/fr5_gui/test/test_scene_layout.py
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'fr5_task'))
from fr5_gui.robot_model import RobotModel, find_description              # noqa: E402
from fr5_gui.scene_layout import (OBJECTS, TABLES, misplaced_points,       # noqa: E402
                                  object_rect, taught_points)
from fr5_task.points import Points                                         # noqa: E402

POINTS_YAML = os.path.join(HERE, '..', '..', 'fr5_task', 'config', 'points.yaml')


@pytest.fixture(scope='module')
def pts():
    return Points(POINTS_YAML)


def test_object_sizes_match_layout_drawing():
    size = {name: (round(x1 - x0), round(y1 - y0)) for name, x0, x1, y0, y1, _ in OBJECTS}
    assert size['판 1 (글자)'] == (334, 234)
    assert size['판 2 (탑)'] == (334, 234)
    assert size['상자 1 (글자)'] == (300, 300)
    assert size['상자 2 (색)'] == (300, 300)
    assert size['컨베이어'] == (300, 60)


# 모든 물체는 어느 한 테이블 위에 온전히 올라가 있어야 한다.
def test_every_object_sits_on_a_table():
    for name, x0, x1, y0, y1, _ in OBJECTS:
        on = [t for t, tx0, tx1, ty0, ty1 in TABLES
              if tx0 <= x0 and x1 <= tx1 and ty0 <= y0 and y1 <= ty1]
        assert on, f'{name} 이(가) 테이블 밖으로 나간다'


def test_objects_do_not_overlap():
    for i, (a, ax0, ax1, ay0, ay1, _) in enumerate(OBJECTS):
        for b, bx0, bx1, by0, by1, _ in OBJECTS[i + 1:]:
            apart = ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0
            assert apart, f'{a} 와(과) {b} 이(가) 겹친다'


# 티칭한 점은 자기 물체 안에 있어야 한다. 물체를 옮기고 배치를 안 고쳤으면 여기서 걸린다.
def test_taught_points_fall_on_their_objects(pts):
    assert len(taught_points(pts)) >= 3
    assert misplaced_points(pts) == []


# 상자 스캔 자세의 손끝은 그 상자 위에 있어야 한다 (카메라가 손끝 옆에 달려 있어 가운데는 아니다).
@pytest.mark.skipif(find_description() is None, reason='fairino_description 패키지가 없다')
def test_scan_poses_are_above_their_boxes(pts):
    model = RobotModel(find_description())
    for scan, box in (('P_SCAN_BOX1_0', '상자 1 (글자)'), ('P_SCAN_BOX2_0', '상자 2 (색)')):
        x, y = model.tcp(pts.joints(scan))[:2, 3]
        x0, x1, y0, y1 = object_rect(box)
        assert x0 <= x <= x1 and y0 <= y <= y1, f'{scan} 손끝 ({x:.0f}, {y:.0f}) 이 {box} 밖이다'


# 스캔 구역(상자 1·2, 벨트 끝)마다 화면의 물체가 있고, 벨트 끝 집는 점이 벨트 구역 안이다 (12/01 벨트 추가).
def test_scan_areas_have_objects():
    from fr5_gui.scene_layout import SCAN_AREAS, object_rect
    assert set(SCAN_AREAS) == {'box1', 'box2', 'conv'}
    for _, obj in SCAN_AREAS.values():
        object_rect(obj)                                    # 없으면 KeyError
    x0, x1, y0, y1 = object_rect(SCAN_AREAS['conv'][1])
    x, y = Points(POINTS_YAML).pose('P_CONV_END_PICK')[:2]
    assert x0 <= x <= x1 and y0 <= y <= y1


# 물체 이름은 물체 테두리 바깥에 쓴다 (12/02). 상자는 로봇에서 먼 쪽(-y), 가운데 맞춤.
def test_label_pos_is_outside_its_object():
    from fr5_gui.scene_layout import OBJECTS, label_pos
    for name, x0, x1, y0, y1, _ in OBJECTS:
        (x, y, _), _ = label_pos(name)
        assert not (x0 <= x <= x1 and y0 <= y <= y1), name
    x0, x1, y0, _ = object_rect('상자 1 (글자)')
    (x, y, _), centered = label_pos('상자 1 (글자)')
    assert centered and y < y0 and x == (x0 + x1) / 2
    assert not label_pos('판 1 (글자)')[1]
