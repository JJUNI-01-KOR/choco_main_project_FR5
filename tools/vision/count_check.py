#!/usr/bin/env python3
# 상자 2 와 벨트의 색 큐브 개수를 세어 부족한 색을 확인한다 (권오민). 로봇은 건드리지 않는다.
#
# 순서: 상자 2 촬영 → 색별 개수와 부족한 색 출력 → (부족하면) 벨트 촬영 → 합이 맞는지 출력
# 색 범위와 카메라 값은 단계에 맞춰 상자용 → 벨트용으로 바뀐다. 부족분은 실행하는 동안만 기억한다.
#
#   python3 tools/vision/count_check.py                       # 카메라로. 로봇을 옮기고 Enter 를 누른다
#   python3 tools/vision/count_check.py --need 3              # 색마다 있어야 하는 개수 (기본 3)
#   python3 tools/vision/count_check.py --roi 215 15 470 440  # 상자 안쪽만 세기
#   python3 tools/vision/count_check.py --box-image records/scan/<상자 폴더> --conv-image records/scan/<벨트 폴더>
#                                                             # 저장한 사진으로 (카메라 없이)
import argparse
import os
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WS, 'src', 'fr5_vision'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fr5_vision.color_count import (NEED_PER_COLOR, box_log, check_refill,     # noqa: E402
                                    conv_log, count_colors, find_shortage)
from fr5_vision.color_detector import HSV_SETS, detect_colors                  # noqa: E402
from show_detect import load_shot                                              # noqa: E402


# 카메라로 한 장 찍는다. 영역(box, conv)에 맞는 노출·화이트밸런스로 열었다가 닫는다.
# 반환: (bgr, depth[mm], K)
def shoot(area):
    import capture_scan         # pyrealsense2 가 필요해 카메라를 쓸 때만 불러온다
    exposure, wb = capture_scan.AREA_CAMERA[area]
    pipe, align, meta = capture_scan.open_camera(exposure, wb, auto=False)
    try:
        for _ in range(30):     # 노출이 자리 잡을 때까지 버린다
            pipe.wait_for_frames()
        bgr, depth = capture_scan.grab(pipe, align)
    finally:
        pipe.stop()
    return bgr, depth.astype(np.float32) * meta['depth_scale_mm'], np.array(meta['K'])


# 한 영역의 색별 개수를 센다. folder 를 주면 저장한 사진으로, 없으면 Enter 를 기다렸다가 카메라로.
# 깊이도 같이 넘겨 큐브 윗면만 보고, 붙은 큐브를 나눌 때 큐브 크기를 거리로 계산한다.
def count_area(area, folder, roi, prompt):
    if folder:
        bgr, depth, K = load_shot(folder)[:3]
    else:
        input(prompt)
        bgr, depth, K = shoot(area)
    hsv_ranges = HSV_SETS[area]
    return count_colors(detect_colors(bgr, hsv_ranges, roi=roi, depth=depth, K=K), hsv_ranges)


def main():
    ap = argparse.ArgumentParser(description='상자 2 와 벨트의 색 큐브 개수 확인')
    ap.add_argument('--need', type=int, default=NEED_PER_COLOR, help='색마다 있어야 하는 개수')
    ap.add_argument('--roi', type=int, nargs=4, metavar=('X', 'Y', 'W', 'H'), help='상자에서 셀 영역')
    ap.add_argument('--conv-roi', type=int, nargs=4, metavar=('X', 'Y', 'W', 'H'), help='벨트에서 셀 영역')
    ap.add_argument('--box-image', help='상자 2 를 찍어 둔 폴더 (capture_scan.py 가 남긴 것)')
    ap.add_argument('--conv-image', help='벨트를 찍어 둔 폴더')
    args = ap.parse_args()

    box = count_area('box', args.box_image, tuple(args.roi) if args.roi else None,
                     '로봇을 상자 2 스캔 자세(P_SCAN_BOX2_0)에 두고 Enter: ')
    shortage = find_shortage(box, args.need)        # 벨트를 볼 때까지 기억해 둔다
    print('\n'.join(box_log(box, shortage)))
    if not shortage:
        return

    conv = count_area('conv', args.conv_image, tuple(args.conv_roi) if args.conv_roi else None,
                      '로봇을 벨트 끝 자세(P_CONV_END_WAIT)로 옮기고 Enter: ')
    print('\n'.join(conv_log(conv, check_refill(shortage, box, conv))))


if __name__ == '__main__':
    main()
