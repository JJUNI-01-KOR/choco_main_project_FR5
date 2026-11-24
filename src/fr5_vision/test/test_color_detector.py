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
        (d,) = detect_colors(img, DEFAULT_HSV, max_area=20000)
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


def test_no_depth_means_no_camera_coordinates():
    img = blank()
    draw_cube(img, 300, 200, 'blue')
    (d,) = detect_colors(img, DEFAULT_HSV)
    assert d.x is None and d.y is None and d.z is None
