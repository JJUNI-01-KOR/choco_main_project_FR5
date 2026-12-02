# 색 큐브 검출 (권오민). ROS 와 카메라를 모르는 순수 함수라 저장한 사진으로 시험할 수 있다.
#
# 흐름: 영역 자르기 → HSV 로 색별 마스크 → 면적 필터 → minAreaRect 로 중심과 회전각
#       → (depth 가 있으면) 큐브 윗면만 골라 중심을 다시 잡고 카메라 기준 mm 좌표 계산
#
# 같은 색 큐브가 맞붙으면 한 덩어리로 보인다. 덩어리의 가로·세로를 큐브 한 변으로 나눠
# 몇 개가 붙었는지 세고 그만큼 칸으로 나눈다 (11/25). 면끼리 붙은 경우(일렬, ㄱ자, 계단)에 맞는다.
# 나눈 뒤에는 큐브마다 픽셀을 따로 묶어 중심과 회전각을 구하므로, 붙은 큐브끼리 각도가 달라도 된다.
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

# 색별 HSV 범위 [h_lo, s_lo, v_lo, h_hi, s_hi, v_hi]. OpenCV 기준 (H 0~180).
# 11/24 실측: P_SCAN_BOX2_0, 노출 65, 화이트밸런스 5500, 사진 5장(큐브 90개) 기준. 팀과 맞춘 뒤 points.yaml 로 옮긴다.
# 실제 색상값(H): 빨강 0~1·178, 주황 6~8, 노랑 15~20, 초록 49~82, 파랑 101~111, 보라 130~144.
# 초록과 보라는 물감이 탁해 채도가 41~90 까지 내려가므로 채도 하한을 따로 낮췄다 (바닥은 31 이하).
# 형광등 반사 (상자 오른쪽 위 구역): 노랑 윗면이 H 11~13, S 108~120 으로 뜨므로 노랑을 H 10, S 90 부터 받는다.
#   초록은 줄무늬로 씻겨 H 16~66, S 12~66 이 되므로 "어둡고 탁한" 범위를 하나 더 둔다.
#   이 범위는 V 135 이하만 받아 밝은 바닥(V 156 이상)은 걸리지 않는다. 진한 그림자가 지면 다시 확인한다.
#   주황도 이 구역에서 H 2~7, S 109~208 로 바랜다 (11/25 사진 2장). 빨강(H -3~2)과의 경계를 2/3 으로 두고
#   주황의 채도 하한을 100 으로 낮췄다. 빨강과 여유가 1 뿐이라 빨강이 이 구역에서 주황으로 넘어가면 다시 맞춘다.
# 상자용: 흰 상자 바닥 위의 큐브 (상자 2 스캔).
HSV_BOX = {
    'red': [[0, 120, 60, 2, 255, 255], [170, 120, 60, 180, 255, 255]],
    'orange': [[3, 100, 60, 9, 255, 255]],
    'yellow': [[10, 90, 60, 35, 255, 255]],
    'green': [[40, 35, 30, 95, 255, 255], [14, 10, 30, 95, 90, 135]],
    'blue': [[96, 70, 40, 118, 255, 255]],
    'purple': [[119, 45, 40, 150, 255, 255]],
}
# 벨트용: 연두색 벨트 위의 큐브. 배경이 달라 상자용 값을 그대로 쓰면 안 된다.
# 11/24 화면 녹화에서 대략 잰 값이라 임시다. P_CONV_END_WAIT 에서 찍은 사진으로 다시 맞춘다.
#   벨트 자체가 H 26~40, S 168 이상이다. 노랑(18~19)과 초록(65~) 사이를 비워 벨트가 어느 색에도 안 걸리게 했다.
#   "어둡고 탁한 초록" 범위는 뺐다. 벨트 아래 회색 프레임(S 16~46, V 68~86)이 초록으로 잡혔기 때문이다.
#   벨트 쪽은 어둡게 찍혀 보라가 V 34~38 까지 내려가므로 밝기 하한을 낮췄다. 주황은 H 5 까지 내려와 빨강과의 경계를 3/4 로 옮겼다.
HSV_CONV = {
    'red': [[0, 120, 50, 3, 255, 255], [170, 120, 50, 180, 255, 255]],
    'orange': [[4, 120, 50, 12, 255, 255]],
    'yellow': [[13, 120, 60, 25, 255, 255]],
    'green': [[45, 55, 30, 95, 255, 255]],
    'blue': [[96, 70, 25, 118, 255, 255]],
    'purple': [[119, 45, 25, 150, 255, 255]],
}
# 영역 이름 → 색 범위. 검출을 부르는 쪽이 어디를 찍었는지에 맞춰 고른다 (DetectCubes.srv 의 area).
HSV_SETS = {'box': HSV_BOX, 'conv': HSV_CONV}
DEFAULT_HSV = HSV_BOX
MIN_AREA = 600          # px. 스캔 높이에서 큐브 윗면은 대략 2000 px
MAX_AREA = 6000
CUBE_MM = 25.0          # 큐브 한 변
CUBE_PX = 42.0          # P_SCAN_BOX2_0 높이에서 큐브 한 변 [px] (11/25 실측). depth 가 없을 때만 쓴다
SPLIT_FRAC = 0.6        # 한 변의 이 비율 이상 남아야 큐브 하나를 더 센다 (옆면이 같이 찍혀 길어진 것과 구분)
MAX_SPLIT = 4           # 한 덩어리에서 나온 큐브가 이보다 많으면 큐브가 아닌 것으로 보고 버린다
MAX_GRID = 9            # 나눌 칸(빈칸 포함)이 이보다 많아도 버린다 (3×3 까지)
TOP_TOL_MM = 8.0        # 덩어리에서 가장 가까운 면보다 이만큼 안쪽까지를 윗면으로 본다
MIN_TOP_PX = 50
SIZE_MAX_RATIO = 2.0    # 덩어리 픽셀 수가 큐브 수 × (한 변 px)² 의 이 배수를 넘으면 큐브가 아닌 것으로 본다


# 검출한 큐브 하나. u, v 는 원본 그림의 픽셀, yaw 는 그림 기준 회전각 [deg, -45~45],
# x, y, z 는 카메라 기준 mm (depth 를 주지 않았으면 None).
@dataclass
class Detection:
    label: str
    u: float
    v: float
    yaw: float
    area: float
    x: Optional[float] = None
    y: Optional[float] = None
    z: Optional[float] = None


# 정육면체는 90° 돌려도 같으므로 각도를 -45~45 로 접는다.
def fold_yaw(angle):
    return (angle + 45.0) % 90.0 - 45.0


# bgr: 컬러 영상. hsv_ranges: DEFAULT_HSV 와 같은 모양. roi: (x, y, w, h), 없으면 전체.
# depth: 컬러에 맞춘 깊이 영상 [mm], K: 3x3 카메라 행렬. 둘 다 주면 x, y, z 를 채운다.
# min_area, max_area 는 나눈 뒤 큐브 하나의 면적에 건다.
# cube_px: 큐브 한 변 [px]. depth 와 K 가 있으면 거리로 직접 계산하므로 쓰지 않는다.
def detect_colors(bgr, hsv_ranges, roi=None, depth=None, K=None,
                  min_area=MIN_AREA, max_area=MAX_AREA, cube_px=CUBE_PX):
    x0, y0, w, h = roi if roi is not None else (0, 0, bgr.shape[1], bgr.shape[0])
    hsv = cv2.cvtColor(bgr[y0:y0 + h, x0:x0 + w], cv2.COLOR_BGR2HSV)
    depth_roi = None if depth is None else depth[y0:y0 + h, x0:x0 + w]
    kernel = np.ones((3, 3), np.uint8)
    found = []
    for label, ranges in hsv_ranges.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for r in ranges:
            mask |= cv2.inRange(hsv, np.array(r[:3], np.uint8), np.array(r[3:], np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            blob = np.zeros_like(mask)
            cv2.drawContours(blob, [contour], -1, 255, -1)
            outline = cv2.findNonZero(blob).reshape(-1, 2).astype(float)      # 색으로 본 덩어리 전체 (테두리가 깨끗하다)
            z = None
            if depth_roi is not None:
                blob, z = _top_face(blob, depth_roi)
                if z is None:           # 깊이를 못 읽는 덩어리는 큐브로 보지 않는다 (먼 곳의 어두운 물체는 깊이가 절반쯤 비어 있다)
                    continue
            side = CUBE_MM * K[0, 0] / z if z is not None and K is not None else cube_px
            cells = _split_blob(blob, side, outline)
            if not cells or not min_area <= area / len(cells) <= max_area:
                continue
            # 깊이를 알면 큐브가 몇 픽셀로 보여야 하는지 안다. 색으로 본 덩어리가 그보다 훨씬 넓으면 큐브가 아니다.
            # (상자 밖 먼 곳의 어두운 물체가 초록으로 잡히던 것, 11/25. 거리 950 mm 에서 큐브는 16 px 인데 덩어리는 600 px 이상)
            if z is not None and K is not None and len(outline) > SIZE_MAX_RATIO * len(cells) * side * side:
                continue
            for u, v, angle in cells:
                det = Detection(label, u + x0, v + y0, fold_yaw(angle), area / len(cells))
                if z is not None and K is not None:
                    det.z = z
                    det.x = (det.u - K[0, 2]) * z / K[0, 0]
                    det.y = (det.v - K[1, 2]) * z / K[1, 1]
                found.append(det)
    return found


# 길이 length 안에 한 변 side 인 큐브가 몇 개 나란히 들어가는지. 최소 1.
def _count_along(length, side):
    return max(1, int(length / side + 1.0 - SPLIT_FRAC))


# 덩어리 테두리 변들의 방향 [deg, 0~90]. 붙어 있는 큐브들이 놓인 방향이다.
# 변마다 방향을 구해 길이로 가중 평균한다. 정사각형은 90° 마다 같으므로 각도를 4배 해서 평균한 뒤 되돌린다.
# 가장 긴 변 하나만 쓰면 프레임마다 다른 변이 뽑혀 흔들린다 (11/25).
# 감싼 사각형(minAreaRect)의 각도는 계단 모양으로 붙으면 비스듬해져서 쓰지 않는다.
def _edge_angle(blob):
    contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    poly = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True).reshape(-1, 2).astype(float)
    edges = np.roll(poly, -1, axis=0) - poly
    length = np.linalg.norm(edges, axis=1)
    quad = 4.0 * np.arctan2(edges[:, 1], edges[:, 0])
    mean = np.arctan2((length * np.sin(quad)).sum(), (length * np.cos(quad)).sum()) / 4.0
    return float(np.degrees(mean) % 90.0)


# 덩어리를 큐브 칸으로 나눈다. 반환: [(u, v, 회전각), ...]. 큐브 하나면 덩어리의 중심 그대로다.
# blob 은 중심을 잡을 마스크(깊이가 있으면 윗면만), outline 은 색으로 본 덩어리 전체의 픽셀 좌표다.
# 회전각은 outline 으로 구한다. 깊이로 고른 윗면은 테두리가 프레임마다 들쭉날쭉해서 각이 ±20° 까지 튄다 (11/25 실측).
# 큐브가 놓인 방향으로 덩어리를 감싸는 사각형을 잡아 가로 nx, 세로 ny 칸으로 등분하고,
# 절반 이상 채워진 칸만 큐브로 본다 (ㄱ자, 계단 모양의 빈칸 제외).
def _split_blob(blob, side, outline):
    points = cv2.findNonZero(blob)
    pts = points.reshape(-1, 2).astype(float)
    (cu, cv_), (w, h), _ = cv2.minAreaRect(points)
    if _count_along(w, side) * _count_along(h, side) == 1:
        return [(cu, cv_, _cube_angle(outline))]
    angle = _edge_angle(blob)
    rad = np.deg2rad(angle)
    along_w = np.array([np.cos(rad), np.sin(rad)])
    along_h = np.array([-np.sin(rad), np.cos(rad)])
    a, b = pts @ along_w, pts @ along_h          # 큐브 방향 좌표로 옮긴 덩어리
    w, h = a.max() - a.min(), b.max() - b.min()
    nx, ny = _count_along(w, side), _count_along(h, side)
    if nx * ny > MAX_GRID:
        return []
    cells = []
    for i in range(nx):
        for j in range(ny):
            u, v = ((a.min() + (i + 0.5) * w / nx) * along_w
                    + (b.min() + (j + 0.5) * h / ny) * along_h)
            cell = np.zeros_like(blob)
            box = cv2.boxPoints(((u, v), (w / nx, h / ny), angle))
            cv2.fillPoly(cell, [np.round(box).astype(np.int32)], 255)
            if np.count_nonzero(cell & blob) >= 0.5 * np.count_nonzero(cell):
                cells.append((float(u), float(v)))
    if not 0 < len(cells) <= MAX_SPLIT:
        return []
    return _refine_cells(pts, np.array(cells), outline)


# 칸 중심을 출발점으로 덩어리의 픽셀을 가까운 큐브끼리 묶어, 큐브마다 중심과 회전각을 따로 구한다.
# 칸은 덩어리 전체에 방향 하나를 쓰므로, 붙은 큐브들의 각도가 서로 다르면 칸 방향이 프레임마다 흔들린다 (11/25).
# 묶음의 중심은 픽셀 평균이라 테두리 잡음에 덜 흔들린다. 회전각은 outline 을 같은 중심들로 나눠서 구한다.
# 반환: [(u, v, 회전각), ...]
def _refine_cells(pts, centers, outline):
    for _ in range(5):
        owner = np.argmin(((pts[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2), axis=1)
        centers = np.array([pts[owner == k].mean(axis=0) if np.any(owner == k) else centers[k]
                            for k in range(len(centers))])
    shape_owner = np.argmin(((outline[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2), axis=1)
    cubes = []
    for k, (u, v) in enumerate(centers):
        if np.count_nonzero(owner == k) < MIN_TOP_PX or np.count_nonzero(shape_owner == k) < MIN_TOP_PX:
            continue
        cubes.append((float(u), float(v), _cube_angle(outline[shape_owner == k])))
    return cubes


# 큐브 하나의 픽셀 묶음에서 회전각 [deg] 을 구한다.
def _cube_angle(pts):
    return cv2.minAreaRect(pts.astype(np.float32))[2]


# 덩어리에서 카메라에 가장 가까운 면(큐브 윗면)만 남긴다. 반환: (윗면 마스크, 윗면 깊이 mm).
# 깊이가 없는 픽셀(0)은 뺀다. 윗면 픽셀이 너무 적으면 덩어리를 그대로 돌려준다.
def _top_face(blob, depth):
    valid = (blob > 0) & (depth > 0)
    if valid.sum() < MIN_TOP_PX:
        return blob, None
    near = np.percentile(depth[valid], 10)
    top = valid & (depth <= near + TOP_TOL_MM)
    if top.sum() < MIN_TOP_PX:
        return blob, None
    return top.astype(np.uint8) * 255, float(np.median(depth[top]))
