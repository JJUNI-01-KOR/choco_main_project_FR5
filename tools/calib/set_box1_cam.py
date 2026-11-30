#!/usr/bin/env python3
# 상자 스캔 자세의 카메라 → 로봇 변환(BOX1_CAM_A/T 또는 BOX2_CAM_A/T)을 잰다 (김예은, 11/25. 11/30 상자 2 추가).
#
#   --box 1 (기본) : P_SCAN_BOX1_0 / --box 2 : P_SCAN_BOX2_0. 아래 설명의 "상자 1" 은 상자 2 를 잴 때는 상자 2 다.
#   상자 2 를 잴 때도 글자 큐브로 잰다 (색 큐브를 빼고 글자 큐브를 잠깐 옮겨 놓는다). 옆 상자의 큐브 번호는 고르지 않는다.
#   GRIP_AXIS_DEG, GRIP_TURN_SIGN 은 여기서 재지 않는다 (set_box2_cam.py).
#
#   [X, Y] = 찍을 때 TCP [X, Y] + A · [카메라 x, y] + T      (mm, fr5_task/letter_cal.py)
#
# 방법: 로봇을 P_SCAN_BOX1_0 에 두고 상자 1 에 흩어 놓은 큐브를 찍는다. 화면에서 서로 멀리 떨어진 큐브
#       3~4개를 고르고, 로봇을 손으로(조그) 움직여 손가락 끝을 그 큐브 중심에 맞출 때마다 TCP 를 읽는다.
#       (카메라 좌표, 로봇 좌표) 쌍으로 A 와 T 를 맞춘다. 로봇은 읽기만 한다 (모드·활성화를 바꾸지 않는다).
#
# 준비 (실물)
#   - 로봇을 P_SCAN_BOX1_0 로 보낸다 (웹 티칭 화면). 이 자세가 앞으로도 스캔 자세다. 나중에 다시 티칭하면 다시 잰다
#   - 상자 1 에 큐브 6개쯤을 상자 구석구석에 흩어 놓는다 (붙이지 않는다). 측정이 끝날 때까지 건드리지 않는다
#   - 비상 정지 버튼을 손 닿는 곳에. 카메라를 쓰는 다른 프로그램(14, 15, 16 번 도구 등)을 끈다
#   cd ~/choco_ws && source install/setup.bash
#   export PYTHONPATH=$PYTHONPATH:$HOME/fairino_course
#   ~/yolo_env/bin/python tools/calib/set_box1_cam.py --model best.pt --orient orient.pt
#   ~/yolo_env/bin/python tools/calib/set_box1_cam.py --model best.pt --orient orient.pt --dry   # 저장한 장면으로 흐름만
#   --manual : 로봇을 읽지 않고 웹 화면에서 본 TCP x y 를 직접 입력한다
import argparse
import math
import os
import re
import sys
import time

import cv2
import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WS, 'src', 'fr5_task'))
sys.path.insert(0, os.path.join(WS, 'src', 'fr5_vision'))

from fr5_task.letter_cal import MAX_ERR_MM, calibrate, sanity, yaml_values     # noqa: E402
from fr5_task.points import Points                                             # noqa: E402
from fr5_task.robot_io import DEFAULT_IP                                       # noqa: E402

SRC_YAML = os.path.join(WS, 'src', 'fr5_task', 'config', 'points.yaml')
FRAMES = 7
SCAN_JOINT_TOL_DEG = 1.5
TILT_TOL_DEG = 3.0          # 스캔 때와 rx, ry 가 이보다 다르면 손끝이 기울었다 (x, y 가 틀린다)
STAMP = time.strftime('%m/%d')


class RobotReader:
    """로봇을 읽기만 한다. connect()/RobotEnable/Mode 를 부르지 않으니 조그 중에도 안전하다."""

    def __init__(self, ip):
        from fairino import Robot
        self.robot = Robot.RPC(ip)
        time.sleep(0.5)

    def tcp(self, cube=None):
        ret = self.robot.GetActualTCPPose()
        if not isinstance(ret, tuple) or ret[0] != 0:
            raise RuntimeError(f'TCP 를 읽지 못함: {ret}')
        return list(ret[1])

    def joints(self):
        try:
            ret = self.robot.GetActualJointPosDegree()
            return list(ret[1]) if isinstance(ret, tuple) and ret[0] == 0 else None
        except Exception:
            return None

    def close(self):
        self.robot.CloseRPC()


class ManualReader:
    """웹 화면에서 본 값을 입력한다."""

    def tcp(self, cube=None):
        while True:
            try:
                v = [float(x) for x in input('  TCP x y (mm, 공백으로 구분; rz 는 생략 가능): ').split()]
                if len(v) >= 2:
                    return v + [0.0] * (6 - len(v))
            except ValueError:
                pass
            print('  숫자 두 개 이상을 입력한다')

    def joints(self):
        return None

    def close(self):
        pass


class FakeReader:
    """--dry: 정해 둔 변환으로 TCP 를 만들어 준다 (흐름 시험용)."""
    A, T = [[-1.0, 0.0], [0.0, 1.0]], [30.0, -40.0]
    SCAN = [-236.4, -489.8, 355.2, -2.5, 0.8, -178.9]

    def __init__(self, pts, box=1):
        self.pts, self.box, self.rng = pts, box, np.random.default_rng(0)

    def tcp(self, cube=None):
        if cube is None:
            return list(self.SCAN)
        x = self.SCAN[0] + self.A[0][0] * cube.x + self.A[0][1] * cube.y + self.T[0] + self.rng.normal(0, 0.7)
        y = self.SCAN[1] + self.A[1][0] * cube.x + self.A[1][1] * cube.y + self.T[1] + self.rng.normal(0, 0.7)
        return [x, y, 40.0] + self.SCAN[3:]

    def joints(self):
        return self.pts.joints(f'P_SCAN_BOX{self.box}_0')

    def close(self):
        pass


def capture(args, pts):
    """스캔 자세에서 큐브들을 찍어 [(Seen)], 사진을 돌려준다."""
    from ultralytics import YOLO
    from fr5_vision.letter_orient import load_model
    from fr5_vision.letter_scan import scan_letters
    from fr5_vision.smooth import DepthMedian, FaceTracker
    yolo, net = YOLO(args.model), load_model(os.path.expanduser(args.orient))
    if args.dry:
        bgr = cv2.imread(os.path.expanduser('~/cube_dataset/grasp/color_201401.png'))
        depth = np.load(os.path.expanduser('~/cube_dataset/grasp/color_201401_depth.npy'))
        K = [[615.0, 0, 424.0], [0, 615.0, 240.0], [0, 0, 1]]
        return scan_letters(bgr, depth, K, yolo, net, FaceTracker(), conf=args.conf), bgr
    from fr5_vision.d435 import D435
    cam = D435()
    try:
        for _ in range(30):                      # 노출이 자리 잡을 때까지
            cam.grab()
        med, bgr, depth = DepthMedian(5), None, None
        for _ in range(FRAMES):
            bgr, d = cam.grab()
            depth = med.push(d)
        return scan_letters(bgr, depth, cam.K, yolo, net, FaceTracker(), conf=args.conf), bgr
    finally:
        cam.stop()


def numbered(bgr, seen, chosen=()):
    vis = bgr.copy()
    for i, s in enumerate(seen, 1):
        u, v = int(s.px[0]), int(s.px[1])
        color = (0, 255, 255) if i in chosen else (0, 200, 0)
        cv2.circle(vis, (u, v), 22, color, 2)
        cv2.putText(vis, str(i), (u - 10, v + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 4)
        cv2.putText(vis, str(i), (u - 10, v + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return vis


def write_yaml(values):
    text = open(SRC_YAML, encoding='utf-8').read()
    for key, value in values.items():
        text, n = re.subn(rf'(?m)^(\s*){key}:.*$', lambda m: f'{m.group(1)}{key}: {value}   # {STAMP} 실측', text)
        print(f'  {key}: {value}', '' if n == 1 else f'  !! {n}곳 (직접 확인)')
    open(SRC_YAML, 'w', encoding='utf-8').write(text)


def main():
    ap = argparse.ArgumentParser(description='상자 카메라 → 로봇 변환 측정')
    ap.add_argument('--box', type=int, choices=(1, 2), default=1, help='잴 상자 (기본 1)')
    ap.add_argument('--model', required=True)
    ap.add_argument('--orient', required=True)
    ap.add_argument('--ip', default=DEFAULT_IP)
    ap.add_argument('--manual', action='store_true', help='로봇을 읽지 않고 TCP 를 직접 입력')
    ap.add_argument('--dry', action='store_true', help='로봇·카메라 없이 저장한 장면으로 흐름만 본다')
    ap.add_argument('--conf', type=float, default=0.4)
    args = ap.parse_args()

    pts = Points(SRC_YAML)
    box, point = args.box, f'P_SCAN_BOX{args.box}_0'
    save_dir = os.path.join(WS, 'records', f'calib_box{box}')
    reader = FakeReader(pts, box) if args.dry else ManualReader() if args.manual else RobotReader(args.ip)
    try:
        # 1) 로봇이 스캔 자세에 있는지
        joints, taught = reader.joints(), pts.joints(point)
        if joints is not None:
            off = max(abs(a - b) for a, b in zip(joints, taught))
            print(f'현재 관절 {np.round(joints, 1).tolist()}  /  {point} {np.round(taught, 1).tolist()}  (최대 차이 {off:.2f}°)')
            if off > SCAN_JOINT_TOL_DEG:
                sys.exit(f'로봇이 {point} 에 있지 않다. 웹 티칭 화면에서 그 점으로 이동한 뒤 다시 실행한다')
        print('\n스캔 자세의 TCP 를 읽는다' + (' (웹 화면에서 현재 TCP x y 를 본다)' if args.manual else ''))
        scan = reader.tcp()
        print(f'스캔 자세 TCP: ({scan[0]:.1f}, {scan[1]:.1f}, {scan[2]:.1f}), rx {scan[3]:.1f}, ry {scan[4]:.1f}, rz {scan[5]:.1f}')
        if abs(scan[3]) > 5 or abs(scan[4]) > 5:
            print('  !! rx/ry 가 5° 보다 크다. 카메라가 비스듬히 보면 평면 변환이 틀린다')

        # 2) 촬영
        print(f'\n상자 {box} 을(를) 찍는다 (여러 장 합침) ...')
        seen, bgr = capture(args, pts)
        if len(seen) < 3:
            sys.exit(f'큐브가 {len(seen)}개만 보인다. 3개 이상 흩어 놓는다')
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, time.strftime('%m%d_%H%M%S_scan.png'))
        cv2.imwrite(path, numbered(bgr, seen))
        print(f'큐브 {len(seen)}개. 번호가 적힌 사진: {path}')
        for i, s in enumerate(seen, 1):
            print(f'  {i:2d}: {s.label}  카메라 ({s.x:7.1f}, {s.y:7.1f}) mm  거리 {s.z:.0f} mm')
        cv2.imshow('번호를 확인한다 (아무 키나 누르면 닫힘)', numbered(bgr, seen))
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        # 3) 큐브 고르기
        while True:
            try:
                picked = [int(x) for x in input('\n서로 멀리 떨어진 큐브 3~4개의 번호 (공백 구분, 예: 2 7 11 15): ').split()]
            except ValueError:
                continue
            if 3 <= len(picked) <= 6 and all(1 <= p <= len(seen) for p in picked) and len(set(picked)) == len(picked):
                break
            print('3~6개의 서로 다른 번호를 입력한다')

        # 4) 큐브마다 손가락 끝을 중심에 맞추고 TCP 를 읽는다
        print('\n이제 로봇을 손으로(조그) 움직여 손가락 끝이 큐브 중심 바로 위에 오게 한다.')
        print('  - 그리퍼는 벌린 채로, 큐브를 양옆으로 감싸듯이 내려도 된다 (큐브를 밀거나 건드리지 않는다)')
        print('  - 조그는 base 좌표계의 x, y, z 직교 이동으로 한다 (관절 조그는 손끝이 기울어진다).')
        print('    관절이 도는 것은 괜찮지만 그리퍼가 아래를 똑바로 향한 채여야 한다 (rx, ry 가 스캔 때와 같게). 손목 rz 회전은 괜찮다')
        print('  - 큐브 중심이 가운데에 오는지 위에서 눈으로 맞춘다. 정확할수록 좋다 (목표 ±1.5 mm)')
        cam_xy, base_xy = [], []
        for n in picked:
            s = seen[n - 1]
            while True:
                input(f'\n[{n}번 {s.label}] 손가락 끝을 이 큐브 중심에 맞추고 Enter ')
                tcp = reader.tcp(s)
                tilt = max(abs((tcp[3] - scan[3] + 180) % 360 - 180), abs((tcp[4] - scan[4] + 180) % 360 - 180))
                print(f'  TCP ({tcp[0]:.1f}, {tcp[1]:.1f}), rx {tcp[3]:.1f}, ry {tcp[4]:.1f}')
                if args.manual or tilt <= TILT_TOL_DEG:
                    break
                print(f'  !! 손끝이 스캔 때보다 {tilt:.1f}° 기울었다 (rx, ry 가 다르다). 이 상태로 읽으면 위치가 틀린다.')
                print('     base 좌표계 직교 이동으로 그리퍼를 다시 아래로 똑바로 세운 뒤 중심을 다시 맞추고 Enter')
            cam_xy.append((s.x, s.y))
            base_xy.append((tcp[0], tcp[1]))

        # 5) 맞추기
        A, T, err = calibrate(cam_xy, base_xy, scan[:2])
        print(f'\n변환: A = [[{A[0][0]:.4f}, {A[0][1]:.4f}], [{A[1][0]:.4f}, {A[1][1]:.4f}]], '
              f'T = [{T[0]:.2f}, {T[1]:.2f}] mm, 남은 오차 최대 {err:.2f} mm')
        for w in sanity(A):
            print('  !!', w)
        if err > MAX_ERR_MM:
            print(f'  !! 남은 오차가 {MAX_ERR_MM:.0f} mm 를 넘는다. 손가락을 중심에 맞추는 것이 흔들렸거나 큐브가 움직였을 수 있다. '
                  '큐브를 다시 고르거나 더 조심스럽게 다시 잰다')
        values = yaml_values(A, T, box)
        print('\npoints.yaml 에 넣을 값:')
        for key, value in values.items():
            print(f'  {key}: {value}')
        if args.dry:
            print('(--dry: 파일은 고치지 않음)')
        elif input('\n이 값으로 points.yaml 을 고칠까? (y/n) ').strip().lower() == 'y':
            write_yaml(values)
            print('고쳤다. 확인: ' + ('16_pick_run.py --need <글자> --put-back --vel 10' if box == 1
                                  else '낮은 속도(--vel 10)로 큐브 하나를 집어 위치를 본다'))
    finally:
        reader.close()


if __name__ == '__main__':
    main()
