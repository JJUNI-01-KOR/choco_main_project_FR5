#!/usr/bin/env python3
# 상자 2 스캔 자세의 카메라 → 로봇 변환을 잰다 (권오민, 11/25).
#
# 로봇이 큐브 하나를 자기가 아는 자리 다섯 곳에 차례로 옮겨 놓고, 그때마다 P_SCAN_BOX2_0 에서 찍는다.
# 화면에서 본 큐브 위치와 로봇이 놓은 위치를 맞춰 BOX2_CAM_A, BOX2_CAM_T 를 구한다 (fr5_task/cam_map.py).
# 이어서 큐브를 20° 돌려 놓고 찍어 손목 회전 방향(GRIP_TURN_SIGN)을 확인한다.
# 손가락이 벌어지는 방향(GRIP_AXIS_DEG)은 로봇이 x 방향으로 움직이는 것을 보고 사람이 답한다.
#
# 준비: 상자 2 를 비운다 (큐브는 하나만 쓴다). 벨트는 멈춘 상태.
# 큐브를 놓는 자리는 상자 가운데(P_BOX2_DROP 에서 x, y 로 -100 mm)와, 거기서 상자 전체로 퍼진 점들이다 (STEPS).
#
#   cd ~/choco_ws && source install/setup.bash
#   export PYTHONPATH=$PYTHONPATH:$HOME/fairino_course
#   python3 tools/calib/set_box2_cam.py              # 실물
#   python3 tools/calib/set_box2_cam.py --dry        # 로봇·카메라 없이 흐름만 본다
#   python3 tools/calib/set_box2_cam.py --vel 10     # 이동 속도 [%] (기본 10)
import argparse
import math
import os
import re
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WS, 'tools', 'vision'))

from fr5_task import cam_map                                        # noqa: E402
from fr5_task.points import Points                                  # noqa: E402
from fr5_task.robot_io import RobotIO, offset_pose                  # noqa: E402
from fr5_task.supply import inside_box                              # noqa: E402
from fr5_vision.box_scan import merge_frames                        # noqa: E402
from fr5_vision.color_detector import HSV_BOX, detect_colors       # noqa: E402

SRC_YAML = os.path.join(WS, 'src', 'fr5_task', 'config', 'points.yaml')
SAVE_DIR = os.path.join(WS, 'records', 'calib_box2')
STAMP = time.strftime('%m/%d')
FIRST = (-100.0, -100.0)                # 첫 자리: P_BOX2_DROP 에서 (dx, dy) [mm]. 상자 가운데 (손으로 큐브를 놓는 곳, 12/01)
# 첫 자리에서 옮길 양. 모두 상자 안쪽이고 벽에서 30 mm 넘게 떨어져 있다.
# 12/01 넓힘: 전에는 구석 50 × 50 mm 에서만 재서 먼 모서리에서 몇 mm 틀렸다 (0.5 mm 오차가 반대편에서 2 mm 넘게 벌어짐).
# 지금은 가운데 한 점과 180 × 200 mm 네 귀퉁이다. 마지막 자리에서 회전 방향을 본다.
STEPS = [(0.0, 0.0), (10.0, 100.0), (-90.0, 100.0), (-90.0, -100.0), (90.0, -100.0)]
LIFT = 40.0                             # 손목을 돌릴 때 올리는 높이 (큐브 윗면보다 위)
TURN_TEST = 20.0                        # 회전 방향을 볼 때 돌리는 각도
FRAMES = 7
BOX_TOL_MM = 30.0                       # 상자 밖 검출을 거를 때의 여유. 지금 변환이 몇 mm 틀려도 상자 안 큐브는 남는다


# 카메라가 본 큐브가 상자 2 안인지 가리는 함수를 만든다 (12/01).
# 스캔 높이가 올라가 상자 밖 책상이 화면에 들어오면서 책상 면이 보라로 잡혀 "큐브 2개" 로 멈췄다.
# 지금 points.yaml 의 변환과 모서리 값으로 대략 가린다. 값이 비어 있으면 None (거르지 않음).
def box_filter(pts, scan):
    A, T, corners = pts.get('BOX2_CAM_A'), pts.get('BOX2_CAM_T'), pts.get('BOX2_CORNER_CUBES')
    if not (A and T and corners):
        return None
    return lambda c: inside_box(*cam_map.to_base((c.x, c.y), scan[:2], A, T), corners, tol=BOX_TOL_MM)


# D435 를 열고 한 번에 여러 장을 찍어 큐브를 찾는다.
class Camera:
    def __init__(self):
        from capture_scan import AREA_CAMERA, grab, open_camera
        self.grab = grab
        self.pipe, self.align, self.meta = open_camera(*AREA_CAMERA['box'], False)
        self.K = np.array(self.meta['K'])
        self.keep = None                    # 상자 안인지 가리는 함수 (box_filter). None 이면 거르지 않는다
        for _ in range(30):                 # 노출이 자리 잡을 때까지 버린다
            self.pipe.wait_for_frames()

    # 상자 안의 큐브가 정확히 하나 보이면 (x, y, yaw) [카메라 기준 mm, deg] 를 돌려준다. 아니면 None.
    def measure(self, tag):
        import cv2
        time.sleep(0.5)                     # 로봇이 멈춘 뒤 흔들림이 가라앉을 시간
        for _ in range(10):                 # 버퍼에 남은 옛 프레임을 버린다
            self.pipe.wait_for_frames()
        frames, last = [], None
        for _ in range(FRAMES):
            bgr, depth = self.grab(self.pipe, self.align)
            last = bgr
            frames.append(detect_colors(bgr, HSV_BOX, K=self.K,
                                        depth=depth.astype(np.float32) * self.meta['depth_scale_mm']))
        os.makedirs(SAVE_DIR, exist_ok=True)
        path = os.path.join(SAVE_DIR, time.strftime(f'%m%d_%H%M%S_{tag}.png'))
        cv2.imwrite(path, last)
        cubes = merge_frames(frames)
        if self.keep is not None:
            inside = [c for c in cubes if self.keep(c)]
            if len(inside) < len(cubes):
                print(f'  상자 밖에서 보인 {len(cubes) - len(inside)}개는 무시함')
            cubes = inside
        if len(cubes) != 1:
            print(f'  !! 큐브가 {len(cubes)}개 보인다 (하나만 있어야 한다). 사진: {path}')
            return None
        c = cubes[0]
        print(f'  {tag}: {c.label}, 카메라 기준 ({c.x:.1f}, {c.y:.1f}) mm, 거리 {c.z:.0f} mm, 회전 {c.yaw:.1f}°')
        return c.x, c.y, c.yaw

    def stop(self):
        self.pipe.stop()


# --dry 용 가짜 카메라. 정해 둔 변환으로 큐브가 보일 자리를 만들어 준다.
class FakeCamera:
    A = [[0.0, -1.0], [-1.0, 0.0]]
    T = [30.0, -60.0]

    def __init__(self):
        self.offset = (0.0, 0.0)            # 큐브 위치 - 스캔 TCP (base 기준)
        self.turn = 0.0

    def measure(self, tag):
        dx, dy = self.offset[0] - self.T[0], self.offset[1] - self.T[1]
        x = self.A[0][0] * dx + self.A[0][1] * dy
        y = self.A[1][0] * dx + self.A[1][1] * dy
        print(f'  {tag}: (가짜) 카메라 기준 ({x:.1f}, {y:.1f}) mm')
        return x, y, cam_map.fold(5.0 - self.turn)      # 좌우가 뒤집힌 변환이라 화면에서는 반대로 돈다

    def stop(self):
        pass


# 지금 있는 points.yaml 의 값을 바꿔 쓴다 (키는 이미 있어야 한다).
def write_yaml(values):
    text = open(SRC_YAML, encoding='utf-8').read()
    for key, value in values.items():
        text, n = re.subn(rf'(?m)^(\s*){key}:.*$', lambda m: f'{m.group(1)}{key}: {value}   # {STAMP} 실측', text)
        print(f'  {key}: {value}', '' if n == 1 else f'  !! {n}곳 (직접 확인)')
    open(SRC_YAML, 'w', encoding='utf-8').write(text)


def main():
    ap = argparse.ArgumentParser(description='상자 2 카메라 → 로봇 변환 측정')
    ap.add_argument('--dry', action='store_true', help='로봇·카메라 없이 흐름만 본다')
    ap.add_argument('--vel', type=float, default=10.0, help='이동 속도 [%%] (기본 10)')
    args = ap.parse_args()

    pts = Points(SRC_YAML)
    robot = RobotIO(pts, dry_run=args.dry, log=print)
    robot.vel_move = args.vel
    ask = (lambda text: print(text + ' (--dry: 건너뜀)') or '') if args.dry else input

    base = offset_pose(pts.pose('P_BOX2_DROP'), dx=FIRST[0], dy=FIRST[1])
    base[2] = float(pts['Z_TRAY_PICK'])
    spots = [offset_pose(base, dx=dx, dy=dy) for dx, dy in STEPS]
    up = float(pts.get('APPROACH_OFFSET', 80.0))
    print('큐브를 놓을 자리 (base x, y):', ', '.join(f'({p[0]:.0f}, {p[1]:.0f})' for p in spots))
    print(f'내려가는 높이 z {base[2]:.1f} (Z_TRAY_PICK), 이동 속도 {args.vel:.0f}%')
    ask('상자 2 를 비웠고 위 자리들이 상자 안쪽이면 Enter (그만두려면 Ctrl+C) ')

    robot.connect()
    cam = FakeCamera() if args.dry else Camera()
    try:
        # 1) 스캔 자세의 TCP 위치를 읽는다. 변환은 이 위치를 기준으로 한다
        robot.move_point('P_SCAN_BOX2_0')
        scan = robot.tcp_pose()
        if args.dry:
            scan = [-236.4, -489.8, 355.2, -2.5, 0.8, -178.9]
        print(f'스캔 자세 TCP: ({scan[0]:.1f}, {scan[1]:.1f}, {scan[2]:.1f}), rz {scan[5]:.1f}°')
        cam.keep = box_filter(pts, scan)

        # 2) 첫 자리에 큐브를 정확히 놓는다: 한 번 물어 한 축을 맞추고, 90° 돌려 다시 물어 다른 축을 맞춘다
        spot = spots[0]
        robot.open()
        robot.movel(offset_pose(spot, dz=up), what='첫 자리 위')
        robot.movel(spot, vel=robot.vel_pick, what='첫 자리')
        ask('\n큐브를 벌어진 손가락 사이, 바닥에 놓고 손을 뺀 뒤 Enter ')
        robot.close_grip()
        robot.movel(offset_pose(spot, dz=5.0), vel=robot.vel_pick, what='5 mm 들기')
        robot.movel(offset_pose(spot, dx=20.0, dz=5.0), vel=robot.vel_pick, what='base +x 로 20 mm')
        answer = ''
        while answer not in ('y', 'n') and not args.dry:
            answer = input('방금 로봇이 움직인 방향이 손가락 두 개가 벌어지는 방향과 같았으면 y, 직각이었으면 n: ').strip().lower()
        grip_axis = 90 if answer == 'n' else 0
        robot.movel(offset_pose(spot, dz=5.0), vel=robot.vel_pick, what='제자리로')
        robot.movel(spot, vel=robot.vel_pick, what='내리기')
        robot.open()
        robot.movel(offset_pose(spot, dz=LIFT), vel=robot.vel_pick, what='위로')
        robot.movel(offset_pose(spot, dz=LIFT, drz=90.0), vel=robot.vel_pick, what='손목 90° 돌리기')
        robot.movel(offset_pose(spot, drz=90.0), vel=robot.vel_pick, what='내리기')
        robot.close_grip()                  # 다른 축을 가운데로 맞춘다
        robot.open()
        robot.movel(offset_pose(spot, dz=LIFT, drz=90.0), vel=robot.vel_pick, what='위로')
        robot.movel(offset_pose(spot, dz=up), vel=robot.vel_pick, what='손목 되돌리기')

        # 3) 자리마다 찍는다. 다음 자리로는 로봇이 물어서 옮긴다
        samples, last = [], None
        for i, spot in enumerate(spots):
            if i > 0:
                prev = spots[i - 1]
                robot.movel(offset_pose(prev, dz=up), what=f'자리 {i} 위')
                robot.movel(prev, vel=robot.vel_pick, what=f'자리 {i}')
                robot.close_grip()
                robot.movel(offset_pose(prev, dz=10.0), vel=robot.vel_pick, what='10 mm 들기')
                robot.movel(offset_pose(spot, dz=10.0), vel=robot.vel_pick, what=f'자리 {i + 1} 로 옮기기')
                robot.movel(spot, vel=robot.vel_pick, what='내리기')
                robot.open()
                robot.movel(offset_pose(spot, dz=up), vel=robot.vel_pick, what='위로')
            robot.move_point('P_SCAN_BOX2_0')
            cam.offset = (spot[0] - scan[0], spot[1] - scan[1])
            last = cam.measure(f'spot{i + 1}')
            if last is None:
                return
            samples.append((last[0], last[1], spot[0] - scan[0], spot[1] - scan[1]))

        A, T, err = cam_map.fit(samples)
        print(f'\n변환: A = [[{A[0][0]:.4f}, {A[0][1]:.4f}], [{A[1][0]:.4f}, {A[1][1]:.4f}]], '
              f'T = [{T[0]:.2f}, {T[1]:.2f}] mm, 남은 오차 최대 {err:.2f} mm')
        if err > 2.0:
            print('  !! 남은 오차가 2 mm 를 넘는다. 큐브가 밀렸거나 검출이 틀렸을 수 있다. 사진을 확인한다')

        # 4) 회전 방향: 큐브를 물고 rz 를 +20° 돌려 놓은 뒤 화면에서 어느 쪽으로 돌았는지 본다
        spot = spots[-1]
        robot.movel(offset_pose(spot, dz=up), what='마지막 자리 위')
        robot.movel(spot, vel=robot.vel_pick, what='마지막 자리')
        robot.close_grip()
        robot.movel(offset_pose(spot, dz=LIFT), vel=robot.vel_pick, what='들기')
        robot.movel(offset_pose(spot, dz=LIFT, drz=TURN_TEST), vel=robot.vel_pick, what=f'rz +{TURN_TEST:.0f}°')
        robot.movel(offset_pose(spot, drz=TURN_TEST), vel=robot.vel_pick, what='내리기')
        robot.open()
        robot.movel(offset_pose(spot, dz=up, drz=TURN_TEST), vel=robot.vel_pick, what='위로')
        robot.move_point('P_SCAN_BOX2_0')
        cam.turn = TURN_TEST
        turned = cam.measure('turned')
        values = {
            'BOX2_CAM_A': f'[[{A[0][0]:.4f}, {A[0][1]:.4f}], [{A[1][0]:.4f}, {A[1][1]:.4f}]]',
            'BOX2_CAM_T': f'[{T[0]:.2f}, {T[1]:.2f}]',
            'GRIP_AXIS_DEG': str(grip_axis),
        }
        if turned is None:
            print('회전 방향 확인 실패 → GRIP_TURN_SIGN 은 그대로 둔다')
        else:
            change = cam_map.fold(cam_map.angle_to_base(turned[2], A) - cam_map.angle_to_base(last[2], A))
            print(f'  rz +{TURN_TEST:.0f}° → 큐브가 base 기준 {change:+.1f}° 돌았다')
            if abs(abs(change) - TURN_TEST) > 8.0:
                print('  !! 돌린 각도와 많이 다르다 → GRIP_TURN_SIGN 은 그대로 둔다')
            else:
                values['GRIP_TURN_SIGN'] = '1' if change > 0 else '-1'

        print('\npoints.yaml 에 넣을 값:')
        for key, value in values.items():
            print(f'  {key}: {value}')
        if args.dry:
            print('(--dry: 파일은 고치지 않음)')
        elif input('이 값으로 points.yaml 을 고칠까? (y/n) ').strip().lower() == 'y':
            write_yaml(values)
            print('고쳤다. 큐브는 상자에 그대로 있다.')
    finally:
        cam.stop()
        robot.close()


if __name__ == '__main__':
    main()
