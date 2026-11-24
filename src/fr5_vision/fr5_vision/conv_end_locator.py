"""벨트 끝 보정 (김찬중): 멈춘 큐브가 기준점에서 얼마나 어긋났는지 구한다.

벨트가 연두색이고 채도가 높아서 "색이 진한 것 = 큐브"로는 못 찾는다.
벨트 영역을 먼저 찾고, 그 안에서 벨트색이 아닌 덩어리를 큐브로 본다.
큐브 그림자는 벨트색이면서 어둡기만 하므로 벨트로 본다 (V 하한을 낮게 잡는다).

기준 픽셀과 mm/px 는 tools/calib/measure_conv_end.py 로 재서 points.yaml 에 적는다.
"""
import cv2
import numpy as np

# 벨트(연두색) HSV 범위. 11/23 D435 사진 기준: H 34~43, S 207~251, V 70~134(그림자 포함)
BELT_HSV_LOW = (30, 150, 60)
BELT_HSV_HIGH = (45, 255, 255)


def find_cube(bgr, min_area=1500, max_area=12000, belt_low=BELT_HSV_LOW, belt_high=BELT_HSV_HIGH, near=None):
    """벨트 위 큐브 하나를 찾는다. 돌려주는 값: (cx, cy, yaw_deg, side_px) 또는 None."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    belt = cv2.inRange(hsv, belt_low, belt_high)
    belt = cv2.morphologyEx(belt, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(belt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # 벨트 영역 = 벨트색 덩어리의 볼록 껍질
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    region = np.zeros(belt.shape, np.uint8)
    cv2.fillConvexPoly(region, hull, 255)
    region = cv2.erode(region, np.ones((9, 9), np.uint8))

    not_belt = cv2.bitwise_and(region, cv2.bitwise_not(belt))
    not_belt = cv2.morphologyEx(not_belt, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(not_belt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # near=(u, v) 를 주면 그 픽셀에 가장 가까운 덩어리를 고른다 (벨트 위에 큐브가 여러 개이거나
    # 벨트 이음매 같은 다른 덩어리가 보일 때). 없으면 가장 큰 덩어리를 고른다 (11/24).
    best, best_score = None, None
    for contour in contours:
        area = cv2.contourArea(contour)
        if not min_area <= area <= max_area:
            continue
        (u, v), (w, h), _ = cv2.minAreaRect(contour)
        if min(w, h) < 0.6 * max(w, h):          # 길쭉한 것은 큐브가 아니다
            continue
        score = -area if near is None else (u - near[0]) ** 2 + (v - near[1]) ** 2
        if best_score is None or score < best_score:
            best, best_score = contour, score
    if best is None:
        return None

    (cx, cy), (w, h), angle = cv2.minAreaRect(best)
    yaw = ((angle + 45.0) % 90.0) - 45.0
    return cx, cy, yaw, (w + h) / 2.0


def pixel_offset_mm(cx, cy, target_px, mm_per_px):
    """기준 픽셀에서 벗어난 양을 mm로 (영상 좌표 기준)."""
    return (cx - target_px[0]) * mm_per_px, (cy - target_px[1]) * mm_per_px


def image_to_base(dx_img, dy_img, yaw_img, sign_x=1.0, sign_y=1.0, swap_xy=False):
    """영상 기준 어긋남을 로봇 base 기준 (dx, dy, drz) 로 바꾼다. 부호는 실물에서 맞춘다."""
    if swap_xy:
        dx_img, dy_img = dy_img, dx_img
    return sign_x * dx_img, sign_y * dy_img, -yaw_img


def correct(bgr, target_px, mm_per_px, **mapping):
    """영상 → (dx, dy, drz) [mm, mm, deg]. 큐브를 못 찾으면 None."""
    found = find_cube(bgr, near=target_px)
    if found is None:
        return None
    cx, cy, yaw, _ = found
    dx, dy = pixel_offset_mm(cx, cy, target_px, mm_per_px)
    return image_to_base(dx, dy, yaw, **mapping)


def cube_color(bgr, found, hsv_ranges, min_frac=0.5):
    """find_cube 가 찾은 큐브의 색 이름을 돌려준다. 못 정하면 None (11/24).

    found: find_cube 의 반환값 (cx, cy, yaw, side). 큐브 가운데 (한 변의 45%) 정사각형만 본다.
    hsv_ranges: color_detector.HSV_SETS['conv'] 같은 {색: [[h, s, v, h, s, v], ...]}.
    색마다 범위에 드는 픽셀 비율을 세어 가장 높은 색을 고르고, 그 비율이 min_frac 미만이면 None.
    """
    cx, cy, _, side = found
    half = max(3, int(side * 0.225))
    h, w = bgr.shape[:2]
    x0, x1 = max(0, int(cx) - half), min(w, int(cx) + half)
    y0, y1 = max(0, int(cy) - half), min(h, int(cy) + half)
    if x1 <= x0 or y1 <= y0:
        return None
    hsv = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    best, best_frac = None, 0.0
    for label, ranges in hsv_ranges.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for r in ranges:
            mask |= cv2.inRange(hsv, np.array(r[:3], np.uint8), np.array(r[3:], np.uint8))
        frac = float(np.count_nonzero(mask)) / mask.size
        if frac > best_frac:
            best, best_frac = label, frac
    return best if best_frac >= min_frac else None
