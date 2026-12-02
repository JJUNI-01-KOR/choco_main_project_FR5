# 작업대 배치 (권오민). 3D 화면에 그릴 테이블과 물체의 자리. 화면 부품과 무관한 숫자와 계산만 있다.
#
# 숫자는 팀의 치수 정리 파일(FR5_작업셀_치수정리.xlsx, '로봇좌표_mm' 시트, 11/25)을 그대로 옮긴 것이다.
# 단위 mm, 로봇 base 좌표계 (펜던트 Base 좌표와 같은 방향):
#   원점 = 베이스 중심, +X = 뒤(케이블 쪽), -X = 나무판 쪽, +Y = 컨베이어 쪽, -Y = 트레이 쪽,
#   Z = 0 은 로봇 플레이트 윗면. 테이블 상판은 모두 같은 높이로 z = -15 (플레이트 두께 15).
# 높이: 트레이 벽 30, 나무판 두께 6, 컨베이어 82.
#
# 물체를 옮기면 엑셀의 입력값을 고쳐 나온 숫자로 이 파일을 고친다. 티칭값(points.yaml)은 taught_points 로
# 따로 읽어 화면에 점으로 찍으므로, 그림과 티칭값이 어긋나면 눈에 보인다 (test_scene_layout.py 도 같이 본다).
TABLE_Z = -15.0

# 테이블: (이름, x0, x1, y0, y1)
TABLES = [
    ('베이스', -417.5, 392.5, -300.0, 300.0),
    ('나무판 테이블', -1217.5, -417.5, -300.0, 200.0),
    ('트레이 테이블', -412.5, 387.5, -800.0, -300.0),
    ('컨베이어 테이블', -412.5, 387.5, 300.0, 800.0),
]

# 물체: (이름, x0, x1, y0, y1, 높이). 바닥은 테이블 윗면이다.
OBJECTS = [
    ('판 1 (글자)', -823.5, -489.5, -34.0, 200.0, 6.0),
    ('판 2 (탑)', -823.5, -489.5, -300.0, -66.0, 6.0),
    ('상자 2 (색)', -362.5, -62.5, -700.0, -400.0, 30.0),
    ('상자 1 (글자)', 37.5, 337.5, -700.0, -400.0, 30.0),
    ('컨베이어', -142.5, 157.5, 300.0, 360.0, 82.0),
]

# 스캔 구역 이름(/task/scan 의 area) → (화면에 보일 말, 위 OBJECTS 의 물체 이름).
# 'conv' 는 벨트 끝에 멈춘 큐브 하나다 (12/01). P_CONV_END_WAIT 에서 찍은 결과를 task 쪽 gui_report 가 보낸다.
SCAN_AREAS = {'box1': ('상자 1', '상자 1 (글자)'), 'box2': ('상자 2', '상자 2 (색)'), 'conv': ('벨트 끝', '컨베이어')}

# 티칭 점 이름 → 그 점이 놓여 있어야 할 물체 이름. 배치와 티칭값이 맞는지 확인하는 데 쓴다.
TAUGHT_ON = {
    'P_SLOT1_1': '판 1 (글자)',
    'P_STACK2': '판 2 (탑)',
    'P_BOX2_DROP': '상자 2 (색)',
    'P_CONV_END_PICK': '컨베이어',
}


# points.yaml 에서 화면에 점으로 찍을 티칭 점을 읽는다. [(이름, (x, y, z))]. 없는 점은 건너뛴다.
def taught_points(pts):
    out = []
    for name in TAUGHT_ON:
        try:
            out.append((name, tuple(pts.pose(name)[:3])))
        except KeyError:
            pass
    return out


# 이름으로 물체의 (x0, x1, y0, y1) 을 찾는다.
def object_rect(name):
    for label, x0, x1, y0, y1, _ in OBJECTS:
        if label == name:
            return x0, x1, y0, y1
    raise KeyError(name)


# 티칭 점이 자기 물체 밖에 있으면 그 목록을 돌려준다. [(점 이름, 물체 이름, (x, y))]. 비어 있으면 모두 맞는 것이다.
def misplaced_points(pts):
    out = []
    for name, (x, y, _) in taught_points(pts):
        x0, x1, y0, y1 = object_rect(TAUGHT_ON[name])
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            out.append((name, TAUGHT_ON[name], (x, y)))
    return out


LABEL_GAP = 45.0        # 물체 이름을 물체 테두리에서 띄우는 거리 [mm]


# 물체 이름을 쓸 자리 (12/02). 반환: ((x, y, z), 그 점이 글자의 가로 가운데인지).
# 물체 위에 띄우면 큐브나 로봇 팔과 겹쳐서, 판처럼 로봇에서 먼 쪽 테두리 바깥에 쓴다.
#   판(로봇 앞, -x)  : 먼 쪽 테두리 밖 (-x). 그 점에서 오른쪽으로 쓴다
#   상자(-y)         : 로봇에서 먼 쪽 테두리 밖 (-y). 상자를 마주 보면(로봇 쪽에서 상자를 보면) 상자 위쪽에 가로로 놓인다.
#                      상자 가운데에 맞춰 쓴다
#   컨베이어(+y)     : 오른쪽 테두리 밖 (+y). 그 점에서 오른쪽으로 쓴다
def label_pos(name):
    x0, x1, y0, y1 = object_rect(name)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if abs(cx) > abs(cy):
        return (x0 - LABEL_GAP, cy, TABLE_Z), False
    if cy < 0:
        return (cx, y0 - LABEL_GAP, TABLE_Z), True
    return (cx, y1 + LABEL_GAP, TABLE_Z), False
