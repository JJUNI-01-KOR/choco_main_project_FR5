"""큐브 잡기 판정 (김예은, 팀 공용). 설계서 5.3.

큐브 사방 면 바깥에 손가락이 들어갈 자리가 비었는지 depth 로 본다. ROS 를 모른다.

판정 영역: 큐브 면에서 바깥으로 GAP_MIN(18 mm), 면을 따라 FINGER_WIDTH(20 mm). 큐브마다 4곳.
  축 0  : 큐브의 x 방향(박스 w 방향, (cos r, sin r)). 영역 "0+", "0-" 가 양쪽 x 면
  축 90 : 큐브의 y 방향(h 방향, (-sin r, cos r)). 영역 "90+", "90-" 가 양쪽 y 면
  손가락은 축 방향으로 닫힌다. 한 축의 두 영역이 모두 비어야 그 축으로 잡을 수 있다
  (Cube.msg 의 grip_ok_0, grip_ok_90, blocked = [0+, 0-, 90+, 90-]).
막힘: 영역 안에서 바닥보다 HEIGHT_MM(10) 이상 솟은 픽셀이 BLOCK_FRAC(5 %) 이상, 또는 depth 가
  없거나 영상 밖인 픽셀이 ZERO_FRAC(50 %) 이상. 상자 벽(높이 30 mm)도 같은 식으로 막힘이 된다.
바닥: 스캔 자세가 2.5~4° 기울어 상자 안에서 바닥 깊이가 10~20 mm 달라지므로, 상자 바닥을 평면
  (z = a·u + b·v + c)으로 맞춰서 쓴다 (fit_floor).

각도 r 은 크롭 방향과 같은 약속이다 (letter_orient.crop_cube). YOLO-OBB 의 xywhr 를 그대로 넣는다.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

CUBE_MM = 25.0
GAP_MIN_MM = 18.0          # points.yaml GAP_MIN
FINGER_WIDTH_MM = 20.0     # points.yaml FINGER_WIDTH (가정값)
HEIGHT_MM = 10.0
BLOCK_FRAC = 0.05
ZERO_FRAC = 0.5

FACE_NAMES = ('0+', '0-', '90+', '90-')


@dataclass(frozen=True)
class FaceReport:
    blocked: bool
    high_frac: float       # 바닥보다 HEIGHT_MM 이상 솟은 픽셀 비율
    zero_frac: float       # depth 가 없거나 영상 밖인 비율


@dataclass(frozen=True)
class GraspCheck:
    faces: tuple           # FaceReport 4개, 순서 FACE_NAMES

    @property
    def blocked(self):
        return tuple(f.blocked for f in self.faces)

    @property
    def grip_ok_0(self):
        return not (self.faces[0].blocked or self.faces[1].blocked)

    @property
    def grip_ok_90(self):
        return not (self.faces[2].blocked or self.faces[3].blocked)

    @property
    def any_ok(self):
        return self.grip_ok_0 or self.grip_ok_90


@dataclass(frozen=True)
class FloorPlane:
    a: float
    b: float
    c: float               # 바닥 깊이 z[m] = a·u + b·v + c  (u, v 는 픽셀)

    def at(self, u, v):
        return self.a * u + self.b * v + self.c


def fit_floor(depth_m, roi_mask=None, iters=6, tol_mm=6.0, step=4):
    """상자 바닥 평면을 맞춘다. 큐브·벽처럼 바닥보다 가까운 점은 반복하며 버린다.

    roi_mask: 바닥만 있는 곳(상자 안쪽)을 알려 주면 좋다. 없으면 영상 전체를 쓴다.
    """
    h, w = depth_m.shape
    vs, us = np.mgrid[0:h:step, 0:w:step]
    d = depth_m[::step, ::step]
    ok = d > 0
    if roi_mask is not None:
        ok &= roi_mask[::step, ::step] > 0
    u, v, z = us[ok].astype(np.float64), vs[ok].astype(np.float64), d[ok].astype(np.float64)
    if len(z) < 50:
        raise ValueError('바닥을 맞출 depth 가 부족하다')
    keep = z >= np.median(z)                    # 처음에는 먼 쪽 절반(바닥일 가능성이 큼)으로 시작
    tol = tol_mm / 1000.0
    coef = None
    for _ in range(iters):
        m = np.stack([u[keep], v[keep], np.ones(keep.sum())], 1)
        coef, *_ = np.linalg.lstsq(m, z[keep], rcond=None)
        resid = z - (coef[0] * u + coef[1] * v + coef[2])
        keep = (resid >= -tol) & (resid <= 3 * tol)     # 바닥보다 가까운 점(큐브·벽)은 뺀다
        if keep.sum() < 50:
            raise ValueError('바닥으로 볼 점이 부족하다')
    return FloorPlane(*map(float, coef))


def roi_mask_from_cubes(shape, cubes_xywhr, margin_px=80):
    """큐브들을 둘러싼 영역(볼록 껍질 + 여유). fit_floor 의 roi_mask 로 쓴다."""
    pts = np.array([[c[0], c[1]] for c in cubes_xywhr], np.float32)
    mask = np.zeros(shape, np.uint8)
    if len(pts) == 0:
        mask[:] = 1
        return mask
    cv2.fillConvexPoly(mask, cv2.convexHull(pts).astype(np.int32), 1)
    k = 2 * margin_px + 1
    return cv2.dilate(mask, np.ones((k, k), np.uint8))


def _region_polygon(cx, cy, r, face, half_px, gap_px, width_px):
    ux, uy = math.cos(r), math.sin(r)
    vx, vy = -math.sin(r), math.cos(r)
    if face == 0:
        dx, dy, px_, py_ = ux, uy, vx, vy
    elif face == 1:
        dx, dy, px_, py_ = -ux, -uy, vx, vy
    elif face == 2:
        dx, dy, px_, py_ = vx, vy, ux, uy
    else:
        dx, dy, px_, py_ = -vx, -vy, ux, uy
    near, far, hw = half_px, half_px + gap_px, width_px / 2.0
    pts = [(cx + dx * near + px_ * hw, cy + dy * near + py_ * hw),
           (cx + dx * far + px_ * hw, cy + dy * far + py_ * hw),
           (cx + dx * far - px_ * hw, cy + dy * far - py_ * hw),
           (cx + dx * near - px_ * hw, cy + dy * near - py_ * hw)]
    return np.array(pts, np.float32)


def check_cube(depth_m, floor, xywhr, fx, cube_mm=CUBE_MM, gap_mm=GAP_MIN_MM, width_mm=FINGER_WIDTH_MM,
               height_mm=HEIGHT_MM, block_frac=BLOCK_FRAC, zero_frac=ZERO_FRAC):
    """큐브 하나의 잡기 판정. xywhr = (cx, cy, w, h, r[rad]) 픽셀, fx = 카메라 초점거리[px]."""
    cx, cy, _w, _h, r = xywhr
    z_top = floor.at(cx, cy) - cube_mm / 1000.0           # 큐브 윗면 깊이 [m]
    mm_per_px = z_top * 1000.0 / fx
    half_px, gap_px, width_px = (cube_mm / 2.0) / mm_per_px, gap_mm / mm_per_px, width_mm / mm_per_px
    h, w = depth_m.shape
    vs, us = np.mgrid[0:h, 0:w]
    faces = []
    for face in range(4):
        poly = _region_polygon(cx, cy, r, face, half_px, gap_px, width_px)
        area = max(gap_px * width_px, 1.0)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, np.round(poly).astype(np.int32), 1)
        inside = mask > 0
        d = depth_m[inside]
        valid = d > 0
        floor_z = floor.at(us[inside], vs[inside])
        high = valid & ((floor_z - d) * 1000.0 >= height_mm)
        n = max(int(inside.sum()), 1)
        high_f = float(high.sum()) / n
        outside = max(area - n, 0.0)                       # 영상 밖 = 모르는 곳
        zero_f = (float((~valid).sum()) + outside) / (n + outside)
        faces.append(FaceReport(blocked=high_f >= block_frac or zero_f >= zero_frac,
                                high_frac=high_f, zero_frac=zero_f))
    return GraspCheck(tuple(faces))


def check_cubes(depth_m, cubes_xywhr, fx, floor=None, **kw):
    """큐브 여러 개. floor 를 안 주면 큐브 주변에서 바닥을 맞춘다."""
    if floor is None:
        floor = fit_floor(depth_m, roi_mask_from_cubes(depth_m.shape, cubes_xywhr))
    return [check_cube(depth_m, floor, c, fx, **kw) for c in cubes_xywhr]


def axes_for_letter(check, k):
    """잡기 판정 + 글자 방향 k(letter_orient.predict_k) → (위·아래 면 열림, 좌·우 면 열림).

    k 가 짝수면 글자 위쪽이 크롭 y 축(±) 이라 위·아래 면은 축 90, 좌·우 면은 축 0 이다.
    k 가 홀수면 반대. fr5_task.letter_pose.plan_grasp 의 입력이다.
    """
    if k % 2 == 0:
        return check.grip_ok_90, check.grip_ok_0
    return check.grip_ok_0, check.grip_ok_90
