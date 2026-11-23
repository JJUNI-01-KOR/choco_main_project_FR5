#!/usr/bin/env python3
"""벨트 끝 보정 기준값 측정 (김찬중).

P_CONV_END_WAIT 에서 끝단에 멈춘 큐브를 여러 번 찍어
기준 픽셀(큐브 중심)과 mm/px 를 구한다. 사진은 records/conv_end/ 에 남는다.

  python3 tools/calib/measure_conv_end.py            # 로봇을 대기 자세로 보낸 뒤 측정
  python3 tools/calib/measure_conv_end.py --no-move  # 로봇은 그대로 두고 측정
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WS, 'src', 'fr5_task'))
sys.path.insert(0, os.path.join(WS, 'src', 'fr5_vision'))
from fr5_task.points import Points                       # noqa: E402
from fr5_task.robot_io import RobotIO                    # noqa: E402
from fr5_vision.conv_end_locator import find_cube        # noqa: E402

CUBE_MM = 25.0


def grab(pipe, skip=15):
    for _ in range(skip):               # 버퍼에 남은 옛 프레임 버리기
        pipe.wait_for_frames()
    return np.asanyarray(pipe.wait_for_frames().get_color_frame().get_data())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-move', action='store_true', help='로봇을 움직이지 않는다')
    args = ap.parse_args()

    out = os.path.join(WS, 'records', 'conv_end')
    os.makedirs(out, exist_ok=True)

    if not args.no_move:
        robot = RobotIO(Points())
        robot.connect()
        robot.move_point('P_CONV_END_WAIT')
        robot.close()

    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
    pipe.start(cfg)
    time.sleep(1.0)

    rows = []
    try:
        while True:
            if input(f'[{len(rows) + 1}] 큐브가 끝단에 멈춘 뒤 Enter (끝내려면 q) ').strip() == 'q':
                break
            img = grab(pipe)
            name = os.path.join(out, time.strftime('%H%M%S') + '.png')
            found = find_cube(img)
            if found is None:
                cv2.imwrite(name, img)
                print('  큐브를 못 찾음. 사진:', name)
                continue
            cx, cy, yaw, side = found
            cv2.circle(img, (int(cx), int(cy)), 4, (0, 255, 0), -1)
            cv2.imwrite(name, img)
            rows.append((cx, cy, yaw, side))
            print(f'  중심 ({cx:.1f}, {cy:.1f}) px, 한 변 {side:.1f} px, 회전 {yaw:.1f} deg  →  {name}')
    finally:
        pipe.stop()

    if rows:
        a = np.array(rows)
        mean, std = a.mean(axis=0), a.std(axis=0)
        mm_per_px = CUBE_MM / mean[3]
        print(f'\n{len(rows)}회 평균')
        print(f'  중심 ({mean[0]:.1f}, {mean[1]:.1f}) px, 흩어짐 ±({std[0]:.1f}, {std[1]:.1f}) px'
              f' = ±({std[0] * mm_per_px:.1f}, {std[1] * mm_per_px:.1f}) mm')
        print('\npoints.yaml 의 conveyor 섹션에 넣을 값')
        print(f'  CONV_END_TARGET_PX: [{mean[0]:.1f}, {mean[1]:.1f}]')
        print(f'  CONV_END_MM_PER_PX: {mm_per_px:.4f}')


if __name__ == '__main__':
    main()
