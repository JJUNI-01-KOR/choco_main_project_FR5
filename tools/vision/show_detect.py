#!/usr/bin/env python3
# 저장한 스캔 사진에 색 검출을 돌려 결과를 확인한다 (권오민). 로봇도 카메라도 쓰지 않는다.
#
# capture_scan.py 가 남긴 폴더를 주면 검출 결과를 그린 detect.png 를 그 폴더에 저장하고,
# 색별 개수와 큐브마다의 실제 색상값(HSV)을 출력한다.
#
#   python3 tools/vision/show_detect.py records/scan/20261124_163000
#   python3 tools/vision/show_detect.py records/scan/*                  # 여러 장 한꺼번에
#   python3 tools/vision/show_detect.py <폴더> --roi 150 40 560 400     # 상자 안쪽만 보기
#   python3 tools/vision/show_detect.py <폴더> --click                  # 창을 띄워 누른 점의 HSV 출력
#   python3 tools/vision/show_detect.py <폴더> --area conv              # 벨트용 색 범위로 (안 주면 찍을 때의 영역)
import argparse
import json
import os
import sys

import cv2
import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WS, 'src', 'fr5_vision'))
from fr5_vision.color_detector import HSV_SETS, detect_colors        # noqa: E402

DRAW_BGR = {'red': (0, 0, 255), 'orange': (0, 128, 255), 'yellow': (0, 255, 255),
            'green': (0, 200, 0), 'blue': (255, 0, 0), 'purple': (255, 0, 160)}
PATCH = 7       # 중심 둘레 (2*PATCH+1) 픽셀 사각형의 중앙값을 그 큐브의 색으로 본다


# 폴더에서 (bgr, depth[mm], K, 찍을 때의 영역) 을 읽는다.
def load_shot(folder):
    bgr = cv2.imread(os.path.join(folder, 'color.png'))
    if bgr is None:
        raise SystemExit(f'{folder}: color.png 를 읽을 수 없다')
    with open(os.path.join(folder, 'meta.json')) as f:
        meta = json.load(f)
    raw = cv2.imread(os.path.join(folder, 'depth.png'), cv2.IMREAD_UNCHANGED)
    depth = None if raw is None else raw.astype(np.float32) * meta['depth_scale_mm']
    return bgr, depth, np.array(meta['K'], dtype=float), meta.get('area', 'box')


# (u, v) 둘레 작은 사각형의 HSV 중앙값.
def hsv_at(hsv, u, v):
    u, v = int(round(u)), int(round(v))
    patch = hsv[max(v - PATCH, 0):v + PATCH + 1, max(u - PATCH, 0):u + PATCH + 1]
    return np.median(patch.reshape(-1, 3), axis=0).astype(int)


# 검출 결과를 그림에 그린다. 큐브마다 색 이름 첫 글자와 회전 방향 선을 넣는다.
def draw(bgr, found, roi):
    out = bgr.copy()
    if roi is not None:
        x, y, w, h = roi
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 255, 255), 1)
    for d in found:
        color = DRAW_BGR.get(d.label, (255, 255, 255))
        box = cv2.boxPoints(((d.u, d.v), (44, 44), d.yaw))
        cv2.polylines(out, [np.round(box).astype(np.int32)], True, (0, 0, 0), 4)
        cv2.polylines(out, [np.round(box).astype(np.int32)], True, color, 2)
        cv2.putText(out, d.label[0].upper(), (int(d.u) - 6, int(d.v) + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(out, d.label[0].upper(), (int(d.u) - 6, int(d.v) + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return out


# 사진 한 장을 처리한다: 검출, 출력, detect.png 저장.
def run_one(folder, roi, area=None):
    bgr, depth, K, shot_area = load_shot(folder)
    area = area or shot_area
    hsv_ranges = HSV_SETS[area]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    found = detect_colors(bgr, hsv_ranges, roi=roi, depth=depth, K=K)
    counts = {label: sum(d.label == label for d in found) for label in hsv_ranges}
    print(f'\n{folder}  (영역 {area})')
    print('  개수:', ', '.join(f'{k} {v}' for k, v in counts.items()), f'/ 합계 {len(found)}')
    for d in sorted(found, key=lambda d: (d.label, d.u)):
        h, s, v = hsv_at(hsv, d.u, d.v)
        xyz = '' if d.z is None else f'  카메라 ({d.x:6.1f}, {d.y:6.1f}, {d.z:6.1f}) mm'
        print(f'  {d.label:7s} 픽셀 ({d.u:5.1f}, {d.v:5.1f})  yaw {d.yaw:5.1f}  면적 {d.area:5.0f}'
              f'  HSV ({h:3d}, {s:3d}, {v:3d}){xyz}')
    out = os.path.join(folder, 'detect.png')
    cv2.imwrite(out, draw(bgr, found, roi))
    print('  그림:', out)
    return bgr, hsv


# 창을 띄워 마우스로 누른 점의 HSV 를 출력한다. 못 찾은 큐브의 색상값을 볼 때 쓴다. q 로 끝낸다.
def click_loop(bgr, hsv):
    def on_mouse(event, u, v, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            h, s, val = hsv_at(hsv, u, v)
            print(f'  누른 점 ({u}, {v})  HSV ({h}, {s}, {val})')
    cv2.imshow('show_detect', bgr)
    cv2.setMouseCallback('show_detect', on_mouse)
    print('큐브를 눌러 HSV 를 본다. q 로 끝낸다.')
    while cv2.waitKey(50) & 0xFF != ord('q'):
        pass
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description='스캔 사진 색 검출 확인')
    ap.add_argument('folders', nargs='+', help='capture_scan.py 가 남긴 폴더')
    ap.add_argument('--roi', type=int, nargs=4, metavar=('X', 'Y', 'W', 'H'), help='볼 영역')
    ap.add_argument('--click', action='store_true', help='마지막 사진을 띄워 누른 점의 HSV 출력')
    ap.add_argument('--area', choices=sorted(HSV_SETS), help='색 범위: box 상자, conv 벨트 (안 주면 찍을 때의 영역)')
    args = ap.parse_args()
    roi = tuple(args.roi) if args.roi else None
    for folder in args.folders:
        bgr, hsv = run_one(folder, roi, args.area)
    if args.click:
        click_loop(bgr, hsv)


if __name__ == '__main__':
    main()
