#!/usr/bin/env python3
# 스캔 사진 저장 (권오민). 로봇은 건드리지 않고 D435 만 연다.
#
# 로봇을 스캔 자세(P_SCAN_BOX2_0 등)에 둔 뒤 실행한다. 미리보기 창에서
#   s : 지금 화면을 저장 (records/scan/<시각>/ 에 color.png, depth.png, meta.json)
#   q : 끝내기
#
#   python3 tools/vision/capture_scan.py                    # 노출 65, 화이트밸런스 5500 고정 (11/24 상자 2 실측)
#   python3 tools/vision/capture_scan.py --exposure 100     # 어두우면 노출을 올린다
#   python3 tools/vision/capture_scan.py --auto             # 자동 노출로 먼저 화면만 볼 때
#   python3 tools/vision/capture_scan.py --detect           # 색 검출 결과를 화면에 실시간으로 겹쳐 본다
#   python3 tools/vision/capture_scan.py --detect --roi 215 15 470 440    # 상자 안쪽만 검출
#   python3 tools/vision/capture_scan.py --detect --area conv             # 벨트용 색 범위와 카메라 값으로
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_ROOT = os.path.join(WS, 'records', 'scan')
W, H, FPS = 848, 480, 30

sys.path.insert(0, os.path.join(WS, 'src', 'fr5_vision'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fr5_vision.color_detector import HSV_SETS, detect_colors        # noqa: E402
from show_detect import draw                                          # noqa: E402

# 영역마다 쓰는 카메라 값 (노출, 화이트밸런스). 색 범위(HSV_SETS)와 한 묶음이라 하나를 바꾸면 같이 다시 맞춘다.
# conv 값은 아직 재지 않아 box 와 같다. 벨트 끝 자세에서 정한 뒤 바꾼다.
AREA_CAMERA = {'box': (65.0, 5500.0), 'conv': (65.0, 5500.0)}


# 카메라를 열고 (pipeline, align, meta) 를 돌려준다. meta 는 meta.json 에 그대로 쓴다.
def open_camera(exposure, white_balance, auto):
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
    profile = pipe.start(cfg)
    dev = profile.get_device()
    color = dev.first_color_sensor()
    color.set_option(rs.option.enable_auto_exposure, 1 if auto else 0)
    color.set_option(rs.option.enable_auto_white_balance, 1 if auto else 0)
    if not auto:
        color.set_option(rs.option.exposure, exposure)
        color.set_option(rs.option.white_balance, white_balance)
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    meta = {
        'K': [[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]],
        'dist': list(intr.coeffs),
        'depth_scale_mm': dev.first_depth_sensor().get_depth_scale() * 1000.0,
        'size': [W, H],
        'auto': auto,
        'exposure': None if auto else exposure,
        'white_balance': None if auto else white_balance,
    }
    return pipe, rs.align(rs.stream.color), meta


# 컬러에 맞춘 (bgr, depth) 한 쌍을 읽는다. depth 는 카메라가 준 값 그대로다 (uint16).
def grab(pipe, align):
    frames = align.process(pipe.wait_for_frames())
    bgr = np.asanyarray(frames.get_color_frame().get_data()).copy()
    depth = np.asanyarray(frames.get_depth_frame().get_data()).copy()
    return bgr, depth


# 한 장을 새 폴더에 저장하고 폴더 경로를 돌려준다.
def save_shot(bgr, depth, meta, note):
    folder = os.path.join(OUT_ROOT, time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(folder, exist_ok=True)
    cv2.imwrite(os.path.join(folder, 'color.png'), bgr)
    cv2.imwrite(os.path.join(folder, 'depth.png'), depth)
    with open(os.path.join(folder, 'meta.json'), 'w') as f:
        json.dump({**meta, 'note': note}, f, indent=2, ensure_ascii=False)
    return folder


def main():
    ap = argparse.ArgumentParser(description='스캔 사진 저장')
    ap.add_argument('--area', choices=sorted(HSV_SETS), default='box',
                    help='어디를 찍는지: box 상자, conv 벨트. 색 범위와 카메라 기본값이 같이 바뀐다')
    ap.add_argument('--exposure', type=float, help='컬러 노출 값 (안 주면 영역 기본값)')
    ap.add_argument('--wb', type=float, help='화이트밸런스 [K] (안 주면 영역 기본값)')
    ap.add_argument('--auto', action='store_true', help='자동 노출·화이트밸런스를 켠 채로 본다')
    ap.add_argument('--note', default='', help='meta.json 에 남길 메모 (예: BOX2_0)')
    ap.add_argument('--detect', action='store_true', help='색 검출 결과를 화면에 겹쳐 본다')
    ap.add_argument('--roi', type=int, nargs=4, metavar=('X', 'Y', 'W', 'H'), help='검출할 영역')
    args = ap.parse_args()

    roi = tuple(args.roi) if args.roi else None
    hsv_ranges = HSV_SETS[args.area]
    exposure = AREA_CAMERA[args.area][0] if args.exposure is None else args.exposure
    wb = AREA_CAMERA[args.area][1] if args.wb is None else args.wb
    pipe, align, meta = open_camera(exposure, wb, args.auto)
    meta['area'] = args.area
    K = np.array(meta['K'])
    print(f'영역 {args.area}, 노출 {exposure:.0f}, 화이트밸런스 {wb:.0f}' + (' (자동)' if args.auto else ''))
    try:
        for _ in range(30):                 # 노출이 자리 잡을 때까지 버린다
            pipe.wait_for_frames()
        print('s: 저장, q: 끝내기')
        while True:
            bgr, depth = grab(pipe, align)
            view = bgr.copy()
            text = f'brightness {bgr.mean():.0f}  (s: save, q: quit)'
            if args.detect:             # 저장되는 사진은 표시를 겹치지 않은 원본이다
                # 실제 실행과 같게 깊이도 넘긴다: 큐브 윗면만 보고, 큐브 크기도 거리로 계산한다 (11/25)
                found = detect_colors(bgr, hsv_ranges, roi=roi, K=K,
                                      depth=depth.astype(np.float32) * meta['depth_scale_mm'])
                view = draw(bgr, found, roi)
                counts = ' '.join(f'{label[0].upper()}{sum(d.label == label for d in found)}'
                                  for label in hsv_ranges)
                text = f'[{args.area}] {counts}  total {len(found)}  (s: save, q: quit)'
            cv2.putText(view, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(view, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow('capture_scan', view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                print('저장:', save_shot(bgr, depth, meta, args.note))
            elif key == ord('q'):
                break
    finally:
        pipe.stop()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
