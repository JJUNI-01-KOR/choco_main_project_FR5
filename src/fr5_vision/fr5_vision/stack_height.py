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
                center=(float(np.median(xs[top_sel])) + x0, float(np.median(ys[top_sel])) + y0))
