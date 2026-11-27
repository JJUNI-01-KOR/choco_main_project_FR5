#!/usr/bin/env python3
# 상자 2 안쪽 모서리 위치(BOX2_CORNER_CUBES)를 카메라로 잰다 (권오민, 11/27).
# 상자 1 용 measure_box1_corners.py (김예은) 와 같은 방법이고, 큐브를 글자 대신 색으로 찾는다.
#
# 방법: 색 큐브를 상자 2 안쪽 모서리 네 곳에 두 벽에 딱 붙여 놓고, P_SCAN_BOX2_0 에서 한 번에 찍어 base 좌표로 바꾼다.
#       공급이 큐브를 보는 것과 같은 변환(BOX2_CAM_A/T)을 쓴다. 로봇은 읽기만 하고 움직이지 않는다.
#       큐브 중심 사이는 275 mm(상자 300 - 큐브 25)여야 해서 그 자리에서 검산한다.
#       이 값은 회수의 빈 자리 찾기(return_tray.widest_spots)와 밀기의 상자 좌표에 쓴다.
#
# 준비 (실물)
#   - 색 큐브 4개를 상자 2 안쪽 네 모서리에 놓는다. 상자의 축과 나란하게, 두 벽에 모두 닿게
#   - 나머지 큐브는 상자에서 뺀다 (남아 있으면 번호를 직접 골라야 한다)
#   - 로봇을 P_SCAN_BOX2_0 로 보낸다 (웹 티칭 화면)
#   - 카메라를 쓰는 다른 프로그램(vision_node, 16 번 도구 등)을 끈다
#   cd ~/choco_ws && export PYTHONPATH=$PYTHONPATH:$HOME/fairino_course
#   python3 tools/calib/measure_box2_corners.py
#   python3 tools/calib/measure_box2_corners.py --dry      # 로봇·카메라 없이 흐름만 본다 (파일은 안 고침)
import argparse
import math
import os
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WS, 'src', 'fr5_task'))
sys.path.insert(0, os.path.join(WS, 'src', 'fr5_vision'))
sys.path.insert(0, os.path.join(WS, 'tools', 'vision'))

from fr5_task import cam_map                                                # noqa: E402
from fr5_task.box_corners import EXPECTED_MM, order_corners, side_lengths   # noqa: E402
from fr5_task.points import Points                                          # noqa: E402
from fr5_task.robot_io import DEFAULT_IP                                    # noqa: E402

SRC_YAML = os.path.join(WS, 'src', 'fr5_task', 'config', 'points.yaml')
SAVE_DIR = os.path.join(WS, 'records', 'calib_box2')
KEY = 'BOX2_CORNER_CUBES'
SCAN_POINT = 'P_SCAN_BOX2_0'
SCAN_JOINT_TOL_DEG = 1.5    # 스캔 자세에서 이보다 벗어나 있으면 재지 않는다
SIDE_TOL_MM = 3.0           # 변 길이가 기대값과 이보다 다르면 다시 재라고 알린다 (밀기 정책의 벽 여유가 3 mm)
FRAMES = 7
STAMP = time.strftime('%m/%d')


# 로봇의 관절값과 TCP 를 읽기만 한다 (연결·활성화·모드 변경 없음). 반환: (관절값, TCP).
def read_robot(ip):
    from fairino import Robot
    robot = Robot.RPC(ip)
    time.sleep(0.5)
    try:
        joints, tcp = robot.GetActualJointPosDegree(), robot.GetActualTCPPose()
    finally:
        robot.CloseRPC()
    if not (isinstance(joints, tuple) and joints[0] == 0 and isinstance(tcp, tuple) and tcp[0] == 0):
        raise RuntimeError(f'로봇을 읽지 못함: 관절 {joints}, TCP {tcp}')
    return list(joints[1]), list(tcp[1])


# D435 로 여러 장을 찍어 색 큐브를 찾는다. 반환: (큐브 목록 [카메라 기준 mm], 마지막 사진, 카메라 행렬 K).
def capture():
    from capture_scan import AREA_CAMERA, grab, open_camera
    from fr5_vision.box_scan import merge_frames
    from fr5_vision.color_detector import HSV_BOX, detect_colors
    pipe, align, meta = open_camera(*AREA_CAMERA['box'], False)
    try:
        K = np.array(meta['K'])
        for _ in range(30):                 # 노출이 자리 잡을 때까지 버린다
            pipe.wait_for_frames()
        frames, bgr = [], None
        for _ in range(FRAMES):
            bgr, depth = grab(pipe, align)
            frames.append(detect_colors(bgr, HSV_BOX, K=K, depth=depth.astype(np.float32) * meta['depth_scale_mm']))
    finally:
        pipe.stop()
    return merge_frames(frames), bgr, K


# --dry 용 가짜 장면: points.yaml 에 지금 있는 모서리 값(없으면 시험용 값) 자리에 큐브 4개가 보인다고 만든다.
def fake_capture(pts, tcp, A, T):
    from types import SimpleNamespace
    corners = pts.get(KEY) or [[-62.0, -684.0], [-335.0, -684.0], [-68.0, -416.0], [-338.0, -415.0]]
    inv = np.linalg.inv(np.array(A, float))
    cubes = []
    for label, (bx, by) in zip(('red', 'blue', 'green', 'yellow'), corners):
        x, y = inv @ np.array([bx - tcp[0] - T[0], by - tcp[1] - T[1]])
        cubes.append(SimpleNamespace(label=label, x=float(x), y=float(y), z=355.0, yaw=0.0))
    return cubes, None, None


# 사진에 큐브 번호를 적어 저장한다. 반환: 저장한 경로 (사진이 없으면 None).
def save_numbered(bgr, K, cubes, chosen):
    if bgr is None:
        return None
    import cv2
    vis = bgr.copy()
    for i, c in enumerate(cubes, 1):
        u, v = int(K[0][0] * c.x / c.z + K[0][2]), int(K[1][1] * c.y / c.z + K[1][2])
        color = (0, 200, 255) if i in chosen else (160, 160, 160)
        cv2.circle(vis, (u, v), 16, color, 3)
        cv2.putText(vis, str(i), (u + 18, v - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 4)
        cv2.putText(vis, str(i), (u + 18, v - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    os.makedirs(SAVE_DIR, exist_ok=True)
    path = os.path.join(SAVE_DIR, time.strftime('%m%d_%H%M%S_corners.png'))
    cv2.imwrite(path, vis)
    return path


# 큐브들 중에서 네 모서리에 가장 가까운 것 4개의 번호(1 부터)를 고른다. 큐브가 4개 이하면 전부.
def guess_corners(base):
    if len(base) <= 4:
        return list(range(1, len(base) + 1))
    xs, ys = [b[0] for b in base], [b[1] for b in base]
    picked = []
    for cx in (min(xs), max(xs)):
        for cy in (min(ys), max(ys)):
            n = min(range(len(base)), key=lambda i: math.hypot(base[i][0] - cx, base[i][1] - cy)) + 1
            if n not in picked:
                picked.append(n)
    return picked


# points.yaml 의 BOX2_CORNER_CUBES 줄을 새 값으로 바꾼다. 줄이 없으면 고치지 않고 알린다.
def write_yaml(value):
    import re
    text = open(SRC_YAML, encoding='utf-8').read()
    text, n = re.subn(rf'(?m)^(\s*){KEY}:.*$', lambda m: f'{m.group(1)}{KEY}: {value}   # {STAMP} 카메라 실측', text)
    if n != 1:
        print(f'  !! points.yaml 에서 {KEY} 줄을 {n}곳 찾았다. 고치지 않았으니 직접 넣는다')
        return
    open(SRC_YAML, 'w', encoding='utf-8').write(text)
    print(f'  points.yaml 의 {KEY} 를 고쳤다. 바로 윗줄의 "계산값" 주석은 직접 지운다')
    print('  ros2 run 으로 쓰려면 다시 빌드한다: colcon build --packages-select fr5_task')


def main():
    ap = argparse.ArgumentParser(description='상자 2 안쪽 모서리 위치 측정 (로봇은 움직이지 않는다)')
    ap.add_argument('--ip', default=DEFAULT_IP)
    ap.add_argument('--dry', action='store_true', help='로봇·카메라 없이 흐름만 본다 (파일은 안 고침)')
    args = ap.parse_args()

    pts = Points(SRC_YAML)
    A, T = pts.get('BOX2_CAM_A'), pts.get('BOX2_CAM_T')
    if A is None or T is None:
        sys.exit('BOX2_CAM_A/T 가 비어 있다. tools/calib/set_box2_cam.py 로 먼저 잰다')

    if args.dry:
        tcp = [-236.4, -489.8, 355.2, 0.0, 0.0, -178.8]
        cubes, bgr, K = fake_capture(pts, tcp, A, T)
    else:
        joints, tcp = read_robot(args.ip)
        off = max(abs(a - b) for a, b in zip(joints, pts.joints(SCAN_POINT)))
        if off > SCAN_JOINT_TOL_DEG:
            sys.exit(f'로봇이 {SCAN_POINT} 에서 {off:.1f}° 떨어져 있다. 웹 티칭 화면에서 이동한 뒤 다시 실행한다')
        print(f'상자 2 를 찍는다 ({FRAMES}장 합침) ...')
        cubes, bgr, K = capture()
    if len(cubes) < 3:
        sys.exit(f'큐브가 {len(cubes)}개만 보인다. 모서리 큐브가 3개 이상 보여야 한다')

    base = [cam_map.to_base((c.x, c.y), tcp[:2], A, T) for c in cubes]
    guess = guess_corners(base)
    path = save_numbered(bgr, K, cubes, guess)
    for i, (c, b) in enumerate(zip(cubes, base), 1):
        print(f'  {i:2d}: {c.label:<7} base ({b[0]:7.1f}, {b[1]:7.1f}) mm' + ('   ← 모서리로 봄' if i in guess else ''))
    if path:
        print(f'번호를 적은 사진: {path}')

    picked = guess
    if not args.dry:
        while True:
            answer = input(f'\n모서리 큐브 번호 3개 또는 4개 (공백 구분). 그대로 {guess} 면 Enter: ').split()
            if not answer and len(guess) in (3, 4):
                break
            try:
                picked = [int(x) for x in answer]
            except ValueError:
                continue
            if len(picked) in (3, 4) and len(set(picked)) == len(picked) and all(1 <= p <= len(cubes) for p in picked):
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

    old = pts.get(KEY)
    if old:
        moved = [math.hypot(c[0] - o[0], c[1] - o[1]) for c, o in zip(corners, old)]
        print('지금 points.yaml 값과의 차이 [mm]: ' + ', '.join(f'{m:.1f}' for m in moved) + f'  (최대 {max(moved):.1f})')
    value = '[' + ', '.join(f'[{x:.1f}, {y:.1f}]' for x, y in corners) + ']'
    print(f'  {KEY}: {value}')

    if worst > SIDE_TOL_MM:
        print(f'\n!! 차이가 {SIDE_TOL_MM:.0f} mm 를 넘는다. 큐브가 두 벽에 닿았는지, 번호를 맞게 골랐는지 확인하고 다시 잰다')
    if args.dry:
        print('(--dry: 파일은 고치지 않음)')
    elif input('\n이 값으로 points.yaml 을 고칠까? (y/n) ').strip().lower() == 'y':
        write_yaml(value)


if __name__ == '__main__':
    main()
