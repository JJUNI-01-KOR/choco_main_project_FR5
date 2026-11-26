#!/usr/bin/env python3
# 상자 1 안쪽 모서리 위치(BOX1_CORNER_CUBES, 밀기 정책의 상자 좌표)를 카메라로 잰다 (김예은, 11/26).
#
# 방법: 큐브를 상자 안쪽 모서리 네 곳에 두 벽에 딱 붙여 놓고, P_SCAN_BOX1_0 에서 한 번에 찍어 base 좌표로 바꾼다.
#       밀기가 큐브를 보는 것과 같은 변환(BOX1_CAM_A/T)을 쓴다. 로봇은 읽기만 하고 움직이지 않는다.
#       큐브 중심 사이는 275 mm(상자 300 - 큐브 25)여야 해서 그 자리에서 검산한다.
#
# 준비 (실물)
#   - 로봇을 P_SCAN_BOX1_0 로 보낸다 (웹 티칭 화면)
#   - 카메라를 쓰는 다른 프로그램(14, 15, 16 번 도구 등)을 끈다
#   - 큐브는 상자의 축과 나란하게, 두 벽에 모두 닿게 놓는다. 화면에 안 잡히는 모서리가 하나 있으면 3개로도 된다
#   cd ~/choco_ws && export PYTHONPATH=$PYTHONPATH:$HOME/fairino_course
#   python3 tools/calib/measure_box1_corners.py --model best.pt --orient orient.pt
import argparse
import os
import sys

import cv2
import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WS, 'src', 'fr5_task'))
sys.path.insert(0, os.path.join(WS, 'src', 'fr5_vision'))

from set_box1_cam import (SCAN_JOINT_TOL_DEG, SRC_YAML, FakeReader, RobotReader,      # noqa: E402
                          capture, numbered, write_yaml)
from fr5_task import cam_map                                                          # noqa: E402
from fr5_task.box_corners import EXPECTED_MM, order_corners, side_lengths             # noqa: E402
from fr5_task.points import Points                                                    # noqa: E402
from fr5_task.robot_io import DEFAULT_IP                                              # noqa: E402

SIDE_TOL_MM = 3.0           # 정책의 벽 여유(wall_push_gap)가 3 mm
SAVE_DIR = os.path.join(WS, 'records', 'calib_box1')


def main():
    ap = argparse.ArgumentParser(description='상자 1 안쪽 모서리 위치 측정 (로봇은 움직이지 않는다)')
    ap.add_argument('--model', required=True)
    ap.add_argument('--orient', required=True)
    ap.add_argument('--ip', default=DEFAULT_IP)
    ap.add_argument('--conf', type=float, default=0.4)
    ap.add_argument('--dry', action='store_true', help='로봇·카메라 없이 저장한 장면으로 흐름만 본다 (파일은 안 고침)')
    args = ap.parse_args()

    pts = Points(SRC_YAML)
    A, T = pts.get('BOX1_CAM_A'), pts.get('BOX1_CAM_T')
    if A is None or T is None:
        sys.exit('BOX1_CAM_A/T 가 비어 있다. tools/calib/set_box1_cam.py 로 먼저 잰다')
    reader = FakeReader(pts) if args.dry else RobotReader(args.ip)
    try:
        joints, taught = reader.joints(), pts.joints('P_SCAN_BOX1_0')
        if joints is None:
            sys.exit('관절값을 읽지 못해 로봇이 스캔 자세인지 확인할 수 없다')
        off = max(abs(a - b) for a, b in zip(joints, taught))
        if off > SCAN_JOINT_TOL_DEG:
            sys.exit(f'로봇이 P_SCAN_BOX1_0 에서 {off:.1f}° 떨어져 있다. 웹 티칭 화면에서 이동한 뒤 다시 실행한다')
        scan = reader.tcp()

        print('상자 1 을 찍는다 (여러 장 합침) ...')
        seen, bgr = capture(args, pts)
        if len(seen) < 3:
            sys.exit(f'큐브가 {len(seen)}개만 보인다. 모서리 큐브가 3개 이상 보여야 한다')
        base = [cam_map.to_base((s.x, s.y), scan[:2], A, T) for s in seen]
        os.makedirs(SAVE_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(SAVE_DIR, 'corners.png'), numbered(bgr, seen))
        for i, (s, b) in enumerate(zip(seen, base), 1):
            print(f'  {i:2d}: {s.label}  base ({b[0]:7.1f}, {b[1]:7.1f}) mm')
        cv2.imshow('check the numbers, then press any key', numbered(bgr, seen))
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        while True:
            try:
                picked = [int(x) for x in input('\n모서리에 붙인 큐브 번호 3개 또는 4개 (공백 구분): ').split()]
            except ValueError:
                continue
            if len(picked) in (3, 4) and len(set(picked)) == len(picked) and all(1 <= p <= len(seen) for p in picked):
                break
            print('서로 다른 번호 3개 또는 4개를 입력한다')

        corners = order_corners([base[n - 1] for n in picked])
        sides = side_lengths(corners)
        worst = max(abs(v - EXPECTED_MM) for v in sides)
        print(f'\n변 길이 (기대 {EXPECTED_MM:.0f}): 위 {sides[0]:.1f}, 아래 {sides[1]:.1f}, '
              f'왼쪽 {sides[2]:.1f}, 오른쪽 {sides[3]:.1f}  → 최대 차이 {worst:.1f} mm')
        center = np.mean(corners, axis=0)
        print(f'상자 중심 ({center[0]:.1f}, {center[1]:.1f})')
        if len(picked) == 3:
            print('  (3개로 쟀다. 네 번째는 계산값이라 변 길이 검산은 실측한 두 변만 의미가 있다)')
        value = '[' + ', '.join(f'[{x:.1f}, {y:.1f}]' for x, y in corners) + ']'
        print(f'  BOX1_CORNER_CUBES: {value}')

        if worst > SIDE_TOL_MM:
            print(f'\n!! 차이가 {SIDE_TOL_MM:.0f} mm 를 넘는다. 큐브가 두 벽에 닿았는지, 번호를 맞게 골랐는지 확인하고 다시 잰다')
        if args.dry:
            print('(--dry: 파일은 고치지 않음)')
        elif input('\n이 값으로 points.yaml 을 고칠까? (y/n) ').strip().lower() == 'y':
            write_yaml({'BOX1_CORNER_CUBES': value})
    finally:
        reader.close()


if __name__ == '__main__':
    main()
