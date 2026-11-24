# 색 큐브 검출 (권오민). ROS 와 카메라를 모르는 순수 함수라 저장한 사진으로 시험할 수 있다.
#
# 흐름: 영역 자르기 → HSV 로 색별 마스크 → 면적 필터 → minAreaRect 로 중심과 회전각
#       → (depth 가 있으면) 큐브 윗면만 골라 중심을 다시 잡고 카메라 기준 mm 좌표 계산
#
# 알려진 한계: 같은 색 큐브 둘이 맞붙으면 한 덩어리로 보여 면적 상한에 걸려 빠진다.
#              실제 사진에서 자주 생기면 덩어리 나누기를 넣는다.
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
# 상자용: 흰 상자 바닥 위의 큐브 (상자 2 스캔).
HSV_BOX = {
    'red': [[0, 120, 60, 4, 255, 255], [170, 120, 60, 180, 255, 255]],
    'orange': [[5, 120, 60, 9, 255, 255]],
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
TOP_TOL_MM = 8.0        # 덩어리에서 가장 가까운 면보다 이만큼 안쪽까지를 윗면으로 본다
MIN_TOP_PX = 50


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
def detect_colors(bgr, hsv_ranges, roi=None, depth=None, K=None,
                  min_area=MIN_AREA, max_area=MAX_AREA):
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
            if not min_area <= area <= max_area:
                continue
            blob = np.zeros_like(mask)
            cv2.drawContours(blob, [contour], -1, 255, -1)
            z = None
            if depth_roi is not None:
                blob, z = _top_face(blob, depth_roi)
            points = cv2.findNonZero(blob)
            (u, v), _, angle = cv2.minAreaRect(points)
            det = Detection(label, u + x0, v + y0, fold_yaw(angle), area)
            if z is not None and K is not None:
                det.z = z
                det.x = (det.u - K[0, 2]) * z / K[0, 0]
                det.y = (det.v - K[1, 2]) * z / K[1, 1]
            found.append(det)
    return found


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
