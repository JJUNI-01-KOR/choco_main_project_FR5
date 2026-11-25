# color_detector 시험. 프로그램으로 그린 그림을 쓴다.
# 실행: python3 -m pytest src/fr5_vision/test/test_color_detector.py
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_vision.color_detector import DEFAULT_HSV, detect_colors      # noqa: E402

W, H = 848, 480
SIDE = 44                       # 스캔 높이에서 25 mm 큐브가 보이는 크기와 비슷한 픽셀 수
BGR = {'red': (0, 0, 255), 'orange': (0, 68, 255), 'yellow': (0, 200, 255),
       'green': (0, 255, 0), 'blue': (255, 136, 0), 'purple': (255, 0, 128)}
K = np.array([[600.0, 0, 424.0], [0, 600.0, 240.0], [0, 0, 1]])


# 흰 바탕 그림.
def blank():
    return np.full((H, W, 3), 255, np.uint8)


# 중심 (u, v) 에 한 변 side 인 정사각형을 angle 도 돌려 그린다.
def draw_cube(img, u, v, color, angle=0.0, side=SIDE):
    box = cv2.boxPoints(((u, v), (side, side), angle))
    cv2.fillPoly(img, [np.round(box).astype(np.int32)], BGR[color])


def test_finds_each_of_six_colors_once():
    img = blank()
    for i, color in enumerate(BGR):
        draw_cube(img, 100 + 120 * i, 200, color)
    found = detect_colors(img, DEFAULT_HSV)
    assert sorted(d.label for d in found) == sorted(BGR)
    for d in found:
        i = list(BGR).index(d.label)
        assert abs(d.u - (100 + 120 * i)) < 1.5 and abs(d.v - 200) < 1.5


def test_counts_same_color_cubes_separately():
    img = blank()
    for u in (150, 400, 650):
        draw_cube(img, u, 240, 'purple')
    assert [d.label for d in detect_colors(img, DEFAULT_HSV)] == ['purple'] * 3


# 같은 색 큐브가 맞붙으면 한 덩어리로 보인다. 개수만큼 나눠 각각의 중심을 돌려줘야 한다.
def test_splits_touching_same_color_cubes_in_a_row():
    img = blank()
    for i in range(3):
        draw_cube(img, 300 + SIDE * i, 240, 'green')
    found = sorted(detect_colors(img, DEFAULT_HSV), key=lambda d: d.u)
    assert [d.label for d in found] == ['green'] * 3
    for i, d in enumerate(found):
        assert abs(d.u - (300 + SIDE * i)) < 2.0 and abs(d.v - 240) < 2.0


def test_splits_touching_cubes_when_rotated():
    img = blank()
    box = cv2.boxPoints(((400, 240), (SIDE * 2, SIDE), 30.0))         # 30° 돌아간 두 개
    cv2.fillPoly(img, [np.round(box).astype(np.int32)], BGR['red'])
    found = detect_colors(img, DEFAULT_HSV)
    assert len(found) == 2
    assert abs(np.mean([d.u for d in found]) - 400) < 2.0
    assert all(abs(d.yaw - 30.0) < 3.0 for d in found)


def test_splits_two_by_two_block():
    img = blank()
    cv2.rectangle(img, (300, 200), (300 + 2 * SIDE - 1, 200 + 2 * SIDE - 1), BGR['blue'], -1)
    assert len(detect_colors(img, DEFAULT_HSV)) == 4


# ㄱ자로 붙은 세 개: 사각형의 빈 칸은 큐브로 세지 않는다.
def test_split_skips_empty_cell_of_l_shape():
    img = blank()
    for u, v in ((300, 200), (300 + SIDE, 200), (300, 200 + SIDE)):
        draw_cube(img, u, v, 'purple')
    assert len(detect_colors(img, DEFAULT_HSV)) == 3


# 계단 모양으로 붙은 세 개 (11/25 실제 사진에서 통째로 빠졌던 배치).
def test_splits_staircase_of_three():
    img = blank()
    centers = [(300 + SIDE, 200), (300, 200 + SIDE), (300, 200 + 2 * SIDE)]
    for u, v in centers:
        draw_cube(img, u, v, 'orange')
    found = detect_colors(img, DEFAULT_HSV)
    assert len(found) == 3
    for u, v in centers:
        assert any(abs(d.u - u) < 3.0 and abs(d.v - v) < 3.0 for d in found)


# 깊이가 있으면 큐브 한 변의 픽셀 수를 거리로 계산한다 (25 mm × fx ÷ z). 더 높이서 찍어 작게 보여도 나뉜다.
def test_split_uses_depth_for_cube_size():
    img = blank()
    side = 30                                           # z = 500 mm 에서 25 mm 큐브
    cv2.rectangle(img, (300, 200), (300 + 2 * side - 1, 200 + side - 1), BGR['orange'], -1)
    depth = np.full((H, W), 525, np.uint16)
    depth[200:200 + side, 300:300 + 2 * side] = 500
    assert len(detect_colors(img, DEFAULT_HSV, depth=depth, K=K)) == 2


# 빨강은 색상값이 0 근처와 180 근처로 나뉜다. 둘 다 빨강이어야 한다.
def test_red_on_both_sides_of_hue_wrap():
    img = blank()
    cv2.rectangle(img, (100, 100), (144, 144), (0, 20, 255), -1)       # 색상값 2 쯤
    cv2.rectangle(img, (300, 100), (344, 144), (40, 0, 255), -1)       # 색상값 175 쯤
    assert [d.label for d in detect_colors(img, DEFAULT_HSV)] == ['red', 'red']


def test_yaw_is_folded_into_plus_minus_45():
    for angle, expected in ((20.0, 20.0), (70.0, -20.0), (0.0, 0.0)):
        img = blank()
        draw_cube(img, 400, 240, 'blue', angle, side=80)
        (d,) = detect_colors(img, DEFAULT_HSV, max_area=20000, cube_px=80)
        assert abs(d.yaw - expected) < 2.0


def test_ignores_blobs_outside_area_limits():
    img = blank()
    draw_cube(img, 100, 100, 'green', side=6)          # 너무 작음 (잡티)
    draw_cube(img, 500, 250, 'green', side=200)        # 너무 큼
    draw_cube(img, 250, 100, 'green')
    (d,) = detect_colors(img, DEFAULT_HSV)
    assert abs(d.u - 250) < 1.5


# roi 밖은 보지 않는다. 좌표는 잘라낸 그림이 아니라 원본 그림 기준이다.
def test_roi_limits_search_and_keeps_full_image_pixels():
    img = blank()
    draw_cube(img, 100, 100, 'yellow')
    draw_cube(img, 600, 300, 'yellow')
    (d,) = detect_colors(img, DEFAULT_HSV, roi=(400, 200, 300, 200))
    assert abs(d.u - 600) < 1.5 and abs(d.v - 300) < 1.5


def test_camera_coordinates_from_depth():
    img = blank()
    draw_cube(img, 524, 240, 'red')                    # 화면 중심에서 오른쪽으로 100 px
    depth = np.full((H, W), 400, np.uint16)
    cv2.rectangle(depth, (500, 216), (548, 264), 375, -1)      # 큐브 윗면은 25 mm 가까움
    (d,) = detect_colors(img, DEFAULT_HSV, depth=depth, K=K)
    assert abs(d.z - 375) < 1.0
    assert abs(d.x - 100 * 375 / 600) < 1.5            # 62.5 mm
    assert abs(d.y) < 1.5


# 비스듬히 보면 큐브 옆면도 같은 색으로 찍힌다. 윗면(가까운 쪽)만으로 중심을 잡아야 한다.
def test_center_uses_top_face_only_when_depth_given():
    img = blank()
    cv2.rectangle(img, (300, 200), (343, 243), BGR['orange'], -1)      # 윗면
    cv2.rectangle(img, (344, 200), (363, 243), BGR['orange'], -1)      # 옆면
    depth = np.full((H, W), 400, np.uint16)
    depth[200:244, 300:344] = 375
    depth[200:244, 344:364] = 392
    (d,) = detect_colors(img, DEFAULT_HSV, depth=depth, K=K)
    assert abs(d.u - 321.5) < 2.0
    (d2,) = detect_colors(img, DEFAULT_HSV)            # depth 없으면 덩어리 전체의 중심
    assert d2.u > 328


# 상자 밖 먼 곳의 물체는 색이 맞아도 큐브가 아니다. 그 거리에서 큐브가 보일 크기보다 훨씬 크면 버린다.
def test_ignores_far_object_too_big_to_be_a_cube():
    img = blank()
    cv2.rectangle(img, (600, 400), (625, 425), BGR['green'], -1)       # 26 px 정사각형
    depth = np.full((H, W), 975, np.uint16)
    depth[400:426, 600:626] = 950                       # 950 mm 에서 25 mm 큐브는 16 px
    assert detect_colors(img, DEFAULT_HSV, depth=depth, K=K) == []
    assert len(detect_colors(img, DEFAULT_HSV)) == 1    # 깊이가 없으면 구분할 수 없다 (roi 로 막는다)


# 깊이 영상을 줬는데 그 자리에서 깊이를 못 읽으면 (0) 큐브로 보지 않는다.
def test_ignores_blob_without_depth_reading():
    img = blank()
    draw_cube(img, 300, 200, 'green')
    depth = np.full((H, W), 400, np.uint16)
    depth[150:250, 250:350] = 0
    assert detect_colors(img, DEFAULT_HSV, depth=depth, K=K) == []


def test_no_depth_means_no_camera_coordinates():
    img = blank()
    draw_cube(img, 300, 200, 'blue')
    (d,) = detect_colors(img, DEFAULT_HSV)
    assert d.x is None and d.y is None and d.z is None
