#!/usr/bin/env python3
# D435 화면을 실시간으로 띄우고 ArUco(DICT_4X4_50) 마커를 표시한다. 로봇은 쓰지 않는다.
#
#   ~/yolo_env/bin/python tools/vision/show_camera.py
#   ~/yolo_env/bin/python tools/vision/show_camera.py --save /tmp/view.png   # 켠 직후 화면 한 장도 저장
#
# 키: s = 지금 화면 저장 (records/view/), q 또는 ESC = 끝
import argparse
import os
import sys
import time

import cv2

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WS, 'src', 'fr5_vision'))
from fr5_vision.d435 import D435                                   # noqa: E402

SAVE_DIR = os.path.join(WS, 'records', 'view')
WARMUP_FRAMES = 30      # 자동 노출이 자리 잡을 때까지
WINDOW = 'D435  (s: save, q: quit)'


def main():
    parser = argparse.ArgumentParser(description='D435 화면 + ArUco 표시')
    parser.add_argument('--save', default='', help='켠 직후 화면 한 장을 이 파일에 저장')
    args = parser.parse_args()
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    cam = D435()
    count, last_ids = 0, None
    try:
        while True:
            bgr, _ = cam.grab()
            corners, ids, _ = detector.detectMarkers(bgr)
            view = bgr.copy()
            seen = [] if ids is None else sorted(int(i) for i in ids.ravel())
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(view, corners, ids)
            cv2.putText(view, f'markers: {seen}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            count += 1
            if count == WARMUP_FRAMES:
                if args.save:
                    cv2.imwrite(args.save, view)
                    print(f'저장: {args.save}', flush=True)
            if count >= WARMUP_FRAMES and seen != last_ids:
                print(f'보이는 마커: {seen}', flush=True)
                last_ids = seen
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == ord('s'):
                os.makedirs(SAVE_DIR, exist_ok=True)
                path = os.path.join(SAVE_DIR, time.strftime('%Y%m%d_%H%M%S') + '.png')
                cv2.imwrite(path, bgr)
                print(f'저장: {path}', flush=True)
            if count > 1 and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
