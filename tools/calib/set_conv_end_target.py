"""벨트 끝 기준 픽셀·mm 환산값·방향 부호를 다시 잰다 (김찬중, 11/24).

로봇이 집는 점(P_CONV_END_PICK)에 큐브를 정확히 놓은 뒤 P_CONV_END_WAIT 에서 찍는다.
이어서 로봇이 큐브를 base +x, +y 로 10 mm 씩 옮겨 놓고 다시 찍어 화면 방향을 확인한다.

실행 (벨트는 멈춘 상태, 손가락 사이는 비우고 시작):
  export PYTHONPATH=$PYTHONPATH:$HOME/fairino_course
  python3 ~/choco_ws/tools/calib/set_conv_end_target.py
옵션: --no-sign  방향 확인을 건너뛴다 / --dry  로봇 없이 흐름만 본다
"""
import argparse
import os
import re
import time

import cv2
import numpy as np

from fr5_task.points import Points
from fr5_task.robot_io import RobotIO, offset_pose
from fr5_vision.conv_end_locator import find_cube

SRC_YAML = os.path.expanduser('~/choco_ws/src/fr5_task/config/points.yaml')
SAVE_DIR = os.path.expanduser('~/choco_ws/records/conv_end')
CUBE_MM = 25.0
STEP_MM = 10.0
STAMP = time.strftime('%m/%d')


class Camera:
    def __init__(self):
        import pyrealsense2 as rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
        self.pipe.start(cfg)
        for _ in range(30):                 # 자동 노출이 자리 잡을 때까지 버린다
            self.pipe.wait_for_frames()

    def grab(self):
        for _ in range(5):                  # 버퍼에 남은 옛 프레임을 버린다
            self.pipe.wait_for_frames()
        return np.asanyarray(self.pipe.wait_for_frames().get_color_frame().get_data()).copy()

    def stop(self):
        self.pipe.stop()


def measure(cam, tag):
    """5장을 찍어 큐브 중심과 한 변 길이(px)의 중앙값을 돌려준다. 못 찾으면 None."""
    found, last = [], None
    for _ in range(5):
        last = cam.grab()
        hit = find_cube(last)
        if hit is not None:
            found.append(hit)
    os.makedirs(SAVE_DIR, exist_ok=True)
    path = os.path.join(SAVE_DIR, time.strftime(f'target_%m%d_%H%M%S_{tag}.png'))
    cv2.imwrite(path, last)
    if len(found) < 3:
        print(f'  !! 큐브를 못 찾음 ({len(found)}/5). 사진: {path}')
        return None
    cx, cy, _, side = np.median(np.array(found), axis=0)
    print(f'  {tag}: 중심 ({cx:.1f}, {cy:.1f}) px, 한 변 {side:.1f} px  (사진 {path})')
    return float(cx), float(cy), float(side)


def place_at(robot, pts, dx=0.0, dy=0.0, grab_first=True, from_dx=0.0, from_dy=0.0):
    """집는 점에서 (dx, dy) 만큼 옮긴 자리에 큐브를 놓고 대기 자세로 돌아간다.

    grab_first 면 지금 큐브가 있는 자리(집는 점 + from_dx, from_dy)에서 먼저 문다.
    """
    above = pts.pose('P_CONV_PICKUP')
    pick = pts.pose('P_CONV_END_PICK')
    robot.movel(offset_pose(above, from_dx, from_dy), what='P_CONV_PICKUP')
    if grab_first:                          # 지금 놓여 있는 큐브를 다시 문다
        robot.movel(offset_pose(pick, from_dx, from_dy), vel=robot.vel_pick, what='큐브 자리로')
        robot.close_grip()
        robot.movel(offset_pose(pick, from_dx, from_dy, 5.0), vel=robot.vel_pick, what='5 mm 들기')
        robot.movel(offset_pose(pick, dx, dy, 5.0), vel=robot.vel_pick, what=f'옮기기 ({dx:+.0f}, {dy:+.0f})')
        robot.movel(offset_pose(pick, dx, dy), vel=robot.vel_pick, what='내리기')
    robot.gripper(float(pts.get('GRIP_OPEN_CONV_PCT', 95)))
    robot.movel(offset_pose(above, dx, dy), vel=robot.vel_pick, what='위로')
    robot.move_point('P_CONV_END_WAIT')
    time.sleep(0.5)


def write_yaml(values):
    text = open(SRC_YAML).read()
    for key, value in values.items():
        text, n = re.subn(rf'(?m)^(\s*){key}:.*$', lambda m: f'{m.group(1)}{key}: {value}   # {STAMP} 재측정', text)
        print(f'  {key}: {value}', '' if n == 1 else f'  !! {n}곳 (직접 확인)')
    open(SRC_YAML, 'w').write(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-sign', action='store_true')
    ap.add_argument('--dry', action='store_true')
    args = ap.parse_args()

    pts = Points(SRC_YAML)
    robot = RobotIO(pts, dry_run=args.dry, log=print)
    robot.connect()
    cam = Camera()
    try:
        # 1) 집는 점에 큐브를 정확히 놓는다: 손가락이 닫으면서 가운데로 맞춘다
        robot.move_point('P_CONV_END_WAIT')
        robot.movel(pts.pose('P_CONV_PICKUP'), what='P_CONV_PICKUP')
        robot.gripper(float(pts.get('GRIP_OPEN_CONV_PCT', 95)))
        robot.movel(pts.pose('P_CONV_END_PICK'), vel=robot.vel_pick, what='P_CONV_END_PICK')
        input('\n큐브를 벨트 위, 벌어진 손가락 사이에 놓고 손을 뺀 뒤 Enter ')
        robot.close_grip()                  # 닫으면서 큐브를 가운데로 맞춘다
        robot.gripper(float(pts.get('GRIP_OPEN_CONV_PCT', 95)))   # 그 자리에서 놓는다
        robot.movel(pts.pose('P_CONV_PICKUP'), vel=robot.vel_pick, what='위로')
        robot.move_point('P_CONV_END_WAIT')
        time.sleep(0.5)
        base = measure(cam, 'base')
        if base is None:
            return
        values = {
            'CONV_END_TARGET_PX': f'[{base[0]:.1f}, {base[1]:.1f}]',
            'CONV_END_MM_PER_PX': f'{CUBE_MM / base[2]:.4f}',
        }

        # 2) 방향: 로봇이 +x, +y 로 10 mm 옮겨 놓고 화면에서 어느 쪽으로 갔는지 본다
        if not args.no_sign:
            place_at(robot, pts, dx=STEP_MM)
            mx = measure(cam, 'plus_x')
            place_at(robot, pts, dy=STEP_MM, from_dx=STEP_MM)
            my_raw = measure(cam, 'plus_y')
            place_at(robot, pts, from_dy=STEP_MM)   # 제자리로
            my = my_raw
            if mx is None or my is None:
                print('방향 확인 실패 → 부호는 그대로 둔다')
            else:
                du_x, dv_x = mx[0] - base[0], mx[1] - base[1]
                du_y, dv_y = my[0] - base[0], my[1] - base[1]
                print(f'  base +x 10 mm → 화면 ({du_x:+.1f}, {dv_x:+.1f}) px')
                print(f'  base +y 10 mm → 화면 ({du_y:+.1f}, {dv_y:+.1f}) px')
                if max(abs(du_x), abs(dv_x), abs(du_y), abs(dv_y)) < 8:
                    print('  !! 움직임이 화면에 안 보임 → 부호는 그대로 둔다')
                elif abs(du_x) > abs(dv_x) and abs(dv_y) > abs(du_y):
                    values['CONV_END_SIGN_X'] = '1' if du_x > 0 else '-1'
                    values['CONV_END_SIGN_Y'] = '1' if dv_y > 0 else '-1'
                    print(f'  실측 환산값: x {STEP_MM / abs(du_x):.4f}, y {STEP_MM / abs(dv_y):.4f} mm/px')
                    # 큐브 한 변으로 어림한 값은 5% 작게 나온다 (11/24, 11/30). 로봇이 옮겨 잰 두 값의 평균을 쓴다
                    values['CONV_END_MM_PER_PX'] = f'{(STEP_MM / abs(du_x) + STEP_MM / abs(dv_y)) / 2:.4f}'
                else:
                    print('  !! 화면 가로가 base y 방향이다 (축이 바뀜). 부호는 그대로 두고 이 출력을 알려 달라')

        print('\npoints.yaml 에 넣을 값:')
        for key, value in values.items():
            print(f'  {key}: {value}')
        if args.dry:
            print('(--dry: 파일은 고치지 않음)')
        elif input('이 값으로 points.yaml 을 고칠까? (y/n) ').strip().lower() == 'y':
            write_yaml(values)
            print('고쳤다. cb 로 다시 빌드한 뒤 use_camera:=true 로 확인.')
    finally:
        cam.stop()
        robot.close()


if __name__ == '__main__':
    main()
