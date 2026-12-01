"""탑 높이를 depth 한 장으로 잰다 (김찬중, 11/30).

판 2 위(기본 P_STACK2_PICKUP)에서 손가락을 벌린 채 찍은 depth 에서, 같은 사진 안의
탑 꼭대기와 그 둘레 판 바닥의 depth 차이 = 탑 높이. 카메라가 손목 어디에 붙어 있는지, 판이 살짝
기울었는지 몰라도 된다 (둘 다 같은 사진에서 빼므로 상쇄된다).

11/30 실측 (P_STACK2_PICKUP, 848x480): 1층 25.0, 2층 51.0, 3층 75.0 mm (판까지 304~305 mm).
"""
import numpy as np

CUBE_MM = 25.0


def stack_height(depth_mm, roi=None, min_rise=12.0, ring_px=40, top_band=6.0, min_px=150):
    """반환: dict(height, plate, top, n_top, box, center) 또는 None (탑이 안 보임). 길이는 mm, box·center 는 px.

    depth_mm : HxW [mm], 0 또는 nan 은 값 없음
    roi      : (x0, y0, x1, y1) 탑을 찾을 범위. 없으면 사진 전체
    """
    d = np.asarray(depth_mm, dtype=np.float32).copy()
    d[~np.isfinite(d) | (d <= 0)] = np.nan
    h, w = d.shape
    x0, y0, x1, y1 = roi if roi is not None else (0, 0, w, h)
    sub = d[y0:y1, x0:x1]
    plate0 = np.nanmedian(sub)                      # 범위 안 대부분은 판 바닥
    near = sub < plate0 - min_rise                  # 판보다 큐브 반 개 넘게 높은 곳
    if near.sum() < min_px:
        return None
    ys, xs = np.nonzero(near)
    # 가장 큰 덩어리만 (잡음 점 제거): 중앙값 둘레 80 px 안
    cy, cx = np.median(ys), np.median(xs)
    keep = (abs(ys - cy) < 80) & (abs(xs - cx) < 80)
    ys, xs = ys[keep], xs[keep]
    vals = sub[ys, xs]
    top_ref = np.percentile(vals, 5)                # 카메라에 가장 가까운 면 = 꼭대기
    top_sel = vals <= top_ref + top_band
    top = float(np.median(vals[top_sel]))
    bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()
    # 둘레 띠의 판 depth (탑 그림자·옆면 피해서 ring_px 밖)
    Y0, Y1 = max(0, by0 - 2 * ring_px), min(sub.shape[0], by1 + 2 * ring_px)
    X0, X1 = max(0, bx0 - 2 * ring_px), min(sub.shape[1], bx1 + 2 * ring_px)
    ring = sub[Y0:Y1, X0:X1].copy()
    ring[max(0, by0 - ring_px - Y0):by1 + ring_px - Y0, max(0, bx0 - ring_px - X0):bx1 + ring_px - X0] = np.nan
    plate = float(np.nanmedian(ring))
    return dict(height=plate - top, plate=plate, top=top, n_top=int(top_sel.sum()),
                box=(int(bx0 + x0), int(by0 + y0), int(bx1 + x0), int(by1 + y0)),
                center=(float(np.median(xs[top_sel])) + x0, float(np.median(ys[top_sel])) + y0),
                top_px=(xs[top_sel] + x0, ys[top_sel] + y0, vals[top_sel]))


MIN_CUBE_SAT = 100     # 판 2(나무) 채도는 73 이하, 큐브는 노랑도 90 넘는다 (11/30 사진)


def _rect(mask):
    """마스크에서 가장 큰 덩어리의 minAreaRect. 없으면 None."""
    import cv2
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    return cv2.minAreaRect(max(contours, key=cv2.contourArea))


def stack_top(depth_mm, K, bgr=None, roi=None, top_band=4.0, side_tol=0.25, **kw):
    """탑 꼭대기 면의 중심과 회전 (12/01, correct_stack 용).

    반환: dict(center_mm=(x, y) 카메라 기준 [mm], yaw 그림 기준 [deg, -45~45], side_mm 윗면 한 변,
    height, n, by='color'|'depth') 또는 None. 윗면을 depth 로 카메라 좌표에 옮기므로 층마다 거리가 달라도
    mm 로 비교된다.

    depth 만으로 윗면 테두리를 잡으면 옆면이 섞여 회전이 몇 도씩 튄다 (11/30 2층 사진에서 6°, 실제 0°).
    bgr 를 주면 윗면 depth 띠 안에서 채도가 높은 픽셀(= 큐브, 판은 채도가 낮다)만 써서 테두리를 잡고,
    그게 큐브 크기가 아니면 depth 만으로 잡은 값을 쓴다.
    """
    import cv2
    d = np.asarray(depth_mm, dtype=np.float32)
    res = stack_height(d, roi=roi, top_band=top_band, **kw)
    if res is None:
        return None
    xs, ys, zs = res['top_px']
    K = np.asarray(K, dtype=float)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    z = float(np.median(zs))
    side_px = CUBE_MM * fx / z                          # 이 거리에서 큐브 윗면 한 변이 보이는 크기

    def cube_like(rect):
        return rect is not None and all(abs(s - side_px) <= side_tol * side_px for s in rect[1])

    mask = np.zeros(d.shape, np.uint8)
    mask[ys, xs] = 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))     # 빈 점 메우기
    rect, by = _rect(mask), 'depth'
    if bgr is not None:
        bx0, by0, bx1, by1 = res['box']
        pad = int(side_px * 0.3)
        near = np.zeros(d.shape, np.uint8)
        y0, x0 = max(0, by0 - pad), max(0, bx0 - pad)
        near[y0:by1 + pad, x0:bx1 + pad] = 255
        top_band_px = (np.nan_to_num(d, nan=0.0) > 0) & (d < res['top'] + top_band)
        sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1] >= MIN_CUBE_SAT
        color = ((sat & top_band_px).astype(np.uint8) * 255) & near
        color = cv2.morphologyEx(color, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        color_rect = _rect(color)
        if cube_like(color_rect):
            rect, by = color_rect, 'color'
    if not cube_like(rect):
        return None
    (u, v), (w, h), angle = rect
    return dict(center_mm=((u - cx) * z / fx, (v - cy) * z / fy),
                yaw=((angle + 45.0) % 90.0) - 45.0,
                side_mm=(w + h) / 2.0 * z / fx,
                height=res['height'], n=int(len(xs)), by=by)
