#!/usr/bin/env python3
# 손목을 돌려 집을 때 생기는 중심 어긋남을 잰다 (권오민, 12/01).
#
# 왜: 상자 2 에서 손목을 크게 돌려 집은 큐브(-64.6°)만 탑에서 2~3 mm 어긋났다 (12/01 3층 쌓기).
#     카메라 보정(set_box2_cam.py)은 손목을 안 돌린 자세에서만 잰다. 그래서 "카메라가 본 큐브 중심" 과
#     "TCP 가 실제로 가야 하는 자리" 가 g 만큼 어긋나 있어도 0° 에서는 안 보이고, 손목을 돌리면 드러난다.
#
# 방법: 큐브 하나를 물고 같은 자리에서 손목만 돌려 내려놓고, 그때마다 P_SCAN_BOX2_0 에서 찍는다.
#       손가락 안에서 큐브가 있는 자리 (a, w) 는 그리퍼에 고정이라, 내려놓은 큐브는 TCP 둘레로 원을 그린다.
#
#   카메라가 본 큐브 - TCP = a · u(θ) + w · v(θ) - g
#     u(θ) : 손가락이 벌어지는 방향 (GRIP_AXIS_DEG + GRIP_TURN_SIGN · θ),  v(θ) : 그 직각
#     a, w : 손가락 안에서 큐브 중심이 TCP 에서 벗어난 양 [mm] (닫히는 방향, 폭 방향)
#     g    : 카메라가 본 자리에 더해야 TCP 가 큐브 중심에 오는 값 [mm, base x y]  → BOX2_GRIP_FIX
#
# 원의 반지름 √(a² + w²) 이 0.7 mm 보다 작으면 손목 회전의 영향은 작다 (다른 원인을 찾는다).
# 구한 g 는 공급(supply.py)이 집을 자리에 더한다. 그리퍼를 다시 달거나 카메라 보정을 다시 재면 이것도 다시 잰다.
#
# 준비: 상자 2 를 비운다 (큐브는 파랑 하나만). 벨트는 멈춘 상태. vision_node 는 끈다 (카메라를 이 도구가 연다).
#
#   cd ~/choco_ws && source install/setup.bash
#   export PYTHONPATH=$PYTHONPATH:$HOME/fairino_course
#   python3 tools/calib/measure_grip_offset.py              # 실물
#   python3 tools/calib/measure_grip_offset.py --dry        # 로봇·카메라 없이 흐름만 본다 (임시 폴더에서 돌린다)
#   python3 tools/calib/measure_grip_offset.py --vel 10     # 이동 속도 [%] (기본 10)
import argparse
import math
import os
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fr5_task import cam_map                                        # noqa: E402
from fr5_task.points import Points                                  # noqa: E402
from fr5_task.robot_io import RobotIO, offset_pose                  # noqa: E402
from set_box2_cam import FIRST, Camera, box_filter, write_yaml      # noqa: E402

SRC_YAML = os.path.join(WS, 'src', 'fr5_task', 'config', 'points.yaml')
KEY = 'BOX2_GRIP_FIX'
ANGLES = [0.0, 30.0, 60.0, 90.0, -30.0, -60.0, -90.0]     # 손목을 돌리는 각도 [deg]. 공급이 쓰는 범위(-90 ~ 90) 전체
LIFT = 15.0             # 큐브를 쥐고 손목을 돌릴 때 드는 높이 [mm]
MIN_RADIUS_MM = 0.7     # 원의 반지름이 이보다 작으면 측정 잡음과 구분이 안 된다
MAX_ERR_MM = 1.5        # 남은 오차가 이보다 크면 다시 잰다


# 손목을 turn [deg] 돌렸을 때 손가락이 벌어지는 방향 u 와 그 직각 v (base 기준 단위 벡터).
def grip_axes(turn, axis_deg, turn_sign):
    phi = math.radians(axis_deg + turn_sign * turn)
    return np.array([math.cos(phi), math.sin(phi)]), np.array([-math.sin(phi), math.cos(phi)])


# samples: [(turn_deg, dx, dy), ...]  dx, dy = 카메라가 본 큐브 중심 - 그때의 TCP [mm, base].
# 반환: (a, w, g [gx, gy], 남은 오차의 최댓값 mm). 각도가 3개 이상 있어야 한다.
def fit_offset(samples, axis_deg, turn_sign):
    if len(samples) < 3:
        raise ValueError('각도가 3개 이상 있어야 한다')
    rows, rhs = [], []
    for turn, dx, dy in samples:
        u, v = grip_axes(turn, axis_deg, turn_sign)
        rows += [[u[0], v[0], -1.0, 0.0], [u[1], v[1], 0.0, -1.0]]
        rhs += [dx, dy]
    M, b = np.array(rows), np.array(rhs)
    sol, *_ = np.linalg.lstsq(M, b, rcond=None)
    res = (M @ sol - b).reshape(-1, 2)
    return float(sol[0]), float(sol[1]), [float(sol[2]), float(sol[3])], float(np.hypot(res[:, 0], res[:, 1]).max())


# --dry 용 가짜 카메라. 정해 둔 a, w, g 로 큐브가 보일 자리를 만들어 준다 (잡음 0.3 mm).
class FakeCamera:
    A_W_G = (1.6, -0.4, (1.5, 1.1))

    def __init__(self, pts):
        self.pts, self.keep, self.turn, self.rng = pts, None, 0.0, np.random.default_rng(0)

    # 반환: 카메라가 본 큐브 중심 - TCP [mm, base]
    def seen_offset(self):
        a, w, g = self.A_W_G
        u, v = grip_axes(self.turn, float(self.pts['GRIP_AXIS_DEG']), float(self.pts['GRIP_TURN_SIGN']))
        return a * u + w * v - np.array(g) + self.rng.normal(0.0, 0.3, 2)

    def stop(self):
        pass


def main():
    ap = argparse.ArgumentParser(description='손목 각도에 따른 집는 중심 어긋남 측정 (상자 2)')
    ap.add_argument('--dry', action='store_true', help='로봇·카메라 없이 흐름만 본다')
    ap.add_argument('--vel', type=float, default=10.0, help='이동 속도 [%%] (기본 10)')
    args = ap.parse_args()

    pts = Points(SRC_YAML)
    A, T = pts['BOX2_CAM_A'], pts['BOX2_CAM_T']
    axis, sign = float(pts['GRIP_AXIS_DEG']), float(pts['GRIP_TURN_SIGN'])
    robot = RobotIO(pts, dry_run=args.dry, log=print)
    robot.vel_move = args.vel
    ask = (lambda text: print(text + ' (--dry: 건너뜀)') or '') if args.dry else input

    spot = offset_pose(pts.pose('P_BOX2_DROP'), dx=FIRST[0], dy=FIRST[1])      # 상자 가운데
    spot[2] = float(pts['Z_TRAY_PICK'])
    up = float(pts.get('APPROACH_OFFSET', 80.0))

    # 손목을 turn 만큼 돌린 자세 (rz 는 -180 ~ 180 안으로)
    def at(turn, dz=0.0):
        pose = offset_pose(spot, dz=dz)
        pose[5] = (spot[5] + turn + 180.0) % 360.0 - 180.0
        return pose

    print(f'큐브를 놓을 자리 (base x, y): ({spot[0]:.0f}, {spot[1]:.0f}), 내려가는 높이 z {spot[2]:.1f}')
    print('손목 각도:', ', '.join(f'{t:+.0f}°' for t in ANGLES), f' / 이동 속도 {args.vel:.0f}%')
    ask('상자 2 를 비웠으면 Enter (그만두려면 Ctrl+C) ')

    robot.connect()
    cam = FakeCamera(pts) if args.dry else Camera()
    try:
        robot.move_point('P_SCAN_BOX2_0')
        scan = robot.tcp_pose()
        if not args.dry:
            cam.keep = box_filter(pts, scan)

        # 1) 큐브를 손가락 사이에 받아 문다
        robot.open()
        robot.movel(at(0.0, up), what='자리 위')
        robot.movel(at(0.0), vel=robot.vel_pick, what='자리')
        ask('\n큐브를 벌어진 손가락 사이, 바닥에 놓고 손을 뺀 뒤 Enter ')
        robot.close_grip()

        # 2) 각도마다: 쥔 채 들어서 손목을 돌리고 → 내려놓고 → 찍고 → 같은 각도로 다시 문다
        samples = []
        for turn in ANGLES:
            robot.movel(at(samples[-1][0] if samples else 0.0, LIFT), vel=robot.vel_pick, what='들기')
            robot.movel(at(turn, LIFT), vel=robot.vel_pick, what=f'손목 {turn:+.0f}°')
            robot.movel(at(turn), vel=robot.vel_pick, what='내리기')
            robot.open()
            robot.movel(at(turn, up), vel=robot.vel_pick, what='위로')
            robot.move_point('P_SCAN_BOX2_0')
            if args.dry:
                cam.turn = turn
                dx, dy = cam.seen_offset()
            else:
                seen = cam.measure(f'turn{turn:+04.0f}')
                if seen is None:
                    return
                bx, by = cam_map.to_base(seen[:2], scan[:2], A, T)
                dx, dy = bx - spot[0], by - spot[1]
            print(f'  손목 {turn:+4.0f}°: 카메라가 본 큐브 - TCP = ({dx:+.2f}, {dy:+.2f}) mm')
            samples.append((turn, float(dx), float(dy)))
            # 스캔 자세(rz 90°)에서 손목 +90° 자세(rz -89°)로 바로 가면 179° 를 도는 직선 이동이 되어
            # 가까운 쪽으로 돌다가 J6 한계에 걸린다 (12/01 err 185). 손목 0° 자세를 거쳐 간다.
            if turn > 80.0:
                robot.movel(at(0.0, up), what='자리 위 (손목 0° 거쳐서)')
            robot.movel(at(turn, up), what='자리 위')
            robot.movel(at(turn), vel=robot.vel_pick, what='자리')
            robot.close_grip()

        # 3) 손목을 되돌려 큐브를 내려놓는다
        robot.movel(at(ANGLES[-1], LIFT), vel=robot.vel_pick, what='들기')
        robot.movel(at(0.0, LIFT), vel=robot.vel_pick, what='손목 되돌리기')
        robot.movel(at(0.0), vel=robot.vel_pick, what='내리기')
        robot.open()
        robot.movel(at(0.0, up), vel=robot.vel_pick, what='위로')

        a, w, g, err = fit_offset(samples, axis, sign)
        radius = math.hypot(a, w)
        print(f'\n손가락 안의 큐브 자리: 닫히는 방향 a = {a:+.2f} mm, 폭 방향 w = {w:+.2f} mm  (원의 반지름 {radius:.2f} mm)')
        print(f'집을 자리에 더할 값: g = [{g[0]:+.2f}, {g[1]:+.2f}] mm,  남은 오차 최대 {err:.2f} mm')
        worst = max(abs(g[0] * v[0] + g[1] * v[1]) for v in (grip_axes(t, axis, sign)[1] for t in range(-90, 91, 5)))
        print(f'지금(보정 없음)은 손목 각도에 따라 큐브가 손가락 폭 방향으로 최대 {worst:.1f} mm 어긋난 채 물린다')
        if radius < MIN_RADIUS_MM:
            print(f'  원의 반지름이 {MIN_RADIUS_MM} mm 보다 작다 → 손목 회전의 영향은 작다. 값을 넣어도 달라지는 것이 거의 없다')
        if err > MAX_ERR_MM:
            print(f'  !! 남은 오차가 {MAX_ERR_MM} mm 를 넘는다. 큐브가 밀렸거나 검출이 흔들렸을 수 있다. 사진을 보고 다시 잰다')

        value = f'[{g[0]:.2f}, {g[1]:.2f}]'
        print(f'\npoints.yaml 에 넣을 값:\n  {KEY}: {value}')
        if args.dry:
            print('(--dry: 파일은 고치지 않음)')
        elif input('이 값으로 points.yaml 을 고칠까? (y/n) ').strip().lower() == 'y':
            write_yaml({KEY: value})
            print('고쳤다. ros2 run 으로 쓰려면 다시 빌드한다: colcon build --packages-select fr5_task')
    finally:
        cam.stop()
        robot.close()


if __name__ == '__main__':
    main()
