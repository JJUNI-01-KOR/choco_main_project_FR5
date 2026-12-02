"""상자 1 스캔: 사진 + depth → 글자 큐브 목록 (김예은). 카메라 기준 mm 로 돌려준다.

YOLO-OBB(글자·위치) → 글자 위쪽 방향(letter_orient) → 잡기 판정(grasp_checker, 깜빡임 방지 포함).
로봇 좌표로 바꾸는 일은 찍는 순간의 자세를 아는 task 쪽(fr5_task/letter_pick.py)이 한다 (설계서 4.2).
각도는 모두 사진 기준 [deg] (x 오른쪽 0°, 아래쪽 +90°).
"""
import math
from dataclasses import dataclass

import numpy as np

from .grasp_checker import check_cube, fit_floor, roi_mask_from_cubes
from .letter_orient import CROP, crop_cube, predict_k, up_angle_deg
from .smooth import dedup


@dataclass
class Seen:
    label: str
    x: float            # 카메라 기준 mm (x 오른쪽, y 아래), 큐브 윗면 높이
    y: float
    z: float            # 카메라에서 큐브 윗면까지 mm
    yaw: float          # 큐브 0° 축(OBB w 방향) 사진 각도
    up: float           # 글자 위쪽 사진 각도
    ok0: bool           # 0° 축(큐브 x 방향)으로 닫을 수 있다
    ok90: bool
    confidence: float = 1.0
    px: tuple = (0.0, 0.0)      # 사진 픽셀 (화면에 그릴 때 쓴다)


def depth_at(depth_m, u, v, r=4):
    """(u, v) 주변의 유효한 depth 중앙값 [m]. 없으면 0."""
    h, w = depth_m.shape
    patch = depth_m[max(0, int(v) - r):min(h, int(v) + r + 1), max(0, int(u) - r):min(w, int(u) + r + 1)]
    patch = patch[patch > 0]
    return float(np.median(patch)) if patch.size else 0.0


def to_cam_mm(u, v, z_m, fx, fy, ppx, ppy):
    """픽셀 + 깊이 → 카메라 기준 (x, y) mm."""
    return (u - ppx) * z_m * 1000.0 / fx, (v - ppy) * z_m * 1000.0 / fy


def scan_letters(bgr, depth_m, K, yolo, net, tracker=None, conf=0.4, imgsz=1024):
    """사진 한 장 → [Seen]. K = [[fx, 0, ppx], [0, fy, ppy], [0, 0, 1]]. 못 찾으면 []."""
    fx, fy, ppx, ppy = K[0][0], K[1][1], K[0][2], K[1][2]
    res = yolo(bgr, imgsz=imgsz, conf=conf, verbose=False)[0]
    found = []
    if res.obb is not None and len(res.obb):
        for (cx, cy, w, h, r), c, k in zip(res.obb.xywhr.cpu().numpy(), res.obb.conf.cpu().numpy(),
                                           res.obb.cls.cpu().numpy().astype(int)):
            found.append(((float(cx), float(cy), float(w), float(h), float(r)), yolo.names[k], float(c)))
    found = dedup(found)
    if not found:
        return []
    floor = fit_floor(depth_m, roi_mask_from_cubes(depth_m.shape, [f[0] for f in found]))
    pp = (ppx, ppy)
    if tracker is not None:
        tracker.begin()
    out = []
    for xywhr, name, c in found:
        chk = check_cube(depth_m, floor, xywhr, fx, principal=pp)
        blocked = tracker.stable(xywhr[0], xywhr[1], chk.faces) if tracker is not None else chk.blocked
        k, _ = predict_k(net, crop_cube(bgr, xywhr, size=CROP))
        z_top = floor.at(xywhr[0], xywhr[1]) - 0.025          # 큐브 윗면까지 [m]
        x, y = to_cam_mm(xywhr[0], xywhr[1], z_top, fx, fy, ppx, ppy)
        out.append(Seen(name, x, y, z_top * 1000.0, math.degrees(xywhr[4]), up_angle_deg(xywhr[4], k),
                        not (blocked[0] or blocked[1]), not (blocked[2] or blocked[3]), c,
                        (xywhr[0], xywhr[1])))
    if tracker is not None:
        tracker.end()
    return out
