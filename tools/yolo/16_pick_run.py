#!/usr/bin/env python3
"""
16_pick_run.py : 상자 1 에서 글자 큐브 하나를 집어 본다 (김예은). 설계서 1장, fr5_task/letter_pick.py

흐름: P_SCAN_BOX1_0 으로 이동 → D435 로 촬영(여러 장 합침) → 글자·방향·잡기 판정 → 필요한 글자 중 집을 큐브 선택
      → (좌·우 면만 열렸으면 재잡기) → 집어서 들어 올림 → (--put-back 이면) 제자리에 내려놓음

  --place-at P_SLOT1_1 : 집은 뒤 그 점의 (x, y, z) 로 옮겨 글자가 정면(LETTER_UP_DEG)으로 서게 내려놓는다.
           손목 방향은 점의 rz 가 아니라 집을 때 정한 값(place_rz)을 쓴다. --place-xy X Y --place-z Z 로 좌표를 직접 줄 수도 있다.
  --word RED --digit 1 : 주문의 글자를 하나씩 집어 판 1 에 놓는다 (--need 대신. letter_arrange)
  --return : --word 와 같이 준다. 나열이 끝나면 Enter 를 기다렸다가 상자 1 을 한 번 찍어 빈 자리를 고르고,
           판 1 의 큐브를 상자 1 로 되돌린 뒤 P_HOME 으로 간다 (권오민. letter_cycle, return_tray)
  --push-model models/push_policy.pt : 필요한 글자가 전부 막혀 있으면(NEED_PUSH) 강화학습 밀기로 틈을 만들고 다시 집는다
           (fr5_task/push_policy.py, 최대 PUSH_MAX 번, 못 열면 NEED_HUMAN). torch 필요. --put-back 과는 같이 못 쓴다.
  --step : 로봇이 움직이거나 그리퍼를 쓸 때마다 Enter 로 확인을 받는다 (q 를 치면 그 자리에서 중단). 첫 실물 시험에 쓴다.
  --dry  : 로봇은 움직이지 않고 어디로 어떻게 움직일지 로그로만 보여 준다. 카메라는 진짜로 쓴다.
           로봇이 지금 P_SCAN_BOX1_0 에 서 있어야 한다 (웹 화면에서 먼저 이동). 현재 TCP 를 읽기만 해서
           그 자리에서 찍은 것으로 계산하므로, 로그의 집기 좌표 (x, y) 는 실제 base 좌표다.
           확인법: 웹 화면에서 TCP 를 그 (x, y) 로 옮겨 손가락 끝이 큐브 중심에 오는지 보면 된다.
           BOX1_CAM_A/T 가 비어 있으면 가짜 변환으로 흐름만 본다 (위치는 틀림).
  실물   : BOX1_CAM_A/T 가 있어야 한다 (tools/calib/set_box1_cam.py). 처음에는 --vel 10, --put-back 으로.

준비 (실물):
  cd ~/choco_ws && source install/setup.bash
  export PYTHONPATH=$PYTHONPATH:$HOME/fairino_course
  비상 정지 버튼을 손 닿는 곳에. 상자 1 안은 비어 있고 큐브가 겹치지 않는지, 로봇 경로에 사람이 없는지 확인.

사용법:
  python 16_pick_run.py --model best.pt --orient orient.pt --need 2 --dry
  python 16_pick_run.py --model best.pt --orient orient.pt --need 2 --put-back --vel 10
  --need "E,L,2"  : 필요한 글자 (쉼표). 같은 글자를 여러 번 쓰려면 E,E
"""
import argparse
import math
import os
import sys
import time
from collections import Counter

import cv2

from ultralytics import YOLO

import orient_common  # noqa: F401  (src/fr5_vision 을 import 경로에 올린다)
from live_view import LiveView
WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WS, 'src', 'fr5_task'))
from fr5_task.letter_arrange import arrange                           # noqa: E402
from fr5_task.letter_cycle import run_cycle                           # noqa: E402
from fr5_task.letter_layout import layout                             # noqa: E402
from fr5_task.letter_pick import CalibrationMissing, LetterPick       # noqa: E402
from fr5_task.letter_place import LetterPlace                         # noqa: E402
from fr5_task.letter_select import BLOCKED, DIRECT, open_faces         # noqa: E402
from fr5_task.points import Points                                    # noqa: E402
from fr5_task.return_tray import ReturnTray                           # noqa: E402
from fr5_task.robot_io import DEFAULT_IP, EStop, RobotIO              # noqa: E402
from fr5_vision.letter_orient import load_model                       # noqa: E402
from fr5_vision.d435 import D435                                      # noqa: E402
from fr5_vision.letter_scan import scan_letters                       # noqa: E402
from fr5_vision.smooth import DepthMedian, FaceTracker                # noqa: E402

SRC_YAML = os.path.join(WS, 'src', 'fr5_task', 'config', 'points.yaml')
FRAMES = 7
FAKE_A, FAKE_T = [[-1.0, 0.0], [0.0, 1.0]], [0.0, 0.0]


KIND_COLOR = {DIRECT: (0, 200, 0), 'REGRASP': (0, 165, 255), BLOCKED: (0, 0, 255)}


def draw_scan(bgr, seen, fx, needed, target=None):
    """스캔 결과를 사진 위에 그린다. 초록 = 바로 집기, 주황 = 재잡기, 빨강 = 막힘, 회색 = 필요 없는 글자, 노랑 = 지금 집을 큐브."""
    vis = bgr.copy()
    for s in seen:
        ud, lr = open_faces(s.up, s.yaw, s.ok0, s.ok90)
        kind = DIRECT if ud else ('REGRASP' if lr else BLOCKED)
        wanted = needed.get(s.label, 0) > 0
        color = KIND_COLOR[kind] if wanted else (150, 150, 150)
        side = 25.0 * fx / max(s.z, 1.0)                    # 큐브 한 변 [px]
        cx, cy = int(s.px[0]), int(s.px[1])
        box = cv2.boxPoints(((s.px[0], s.px[1]), (side, side), s.yaw)).astype(int)
        cv2.polylines(vis, [box], True, color, 3 if wanted else 1)
        tip = (int(cx + 0.9 * side * math.cos(math.radians(s.up))), int(cy + 0.9 * side * math.sin(math.radians(s.up))))
        cv2.arrowedLine(vis, (cx, cy), tip, color, 2, tipLength=0.35)
        cv2.putText(vis, s.label, (cx - 8, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3)
        cv2.putText(vis, s.label, (cx - 8, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    if target is not None:
        s = target.ref['seen']
        side = 25.0 * fx / max(s.z, 1.0)
        box = cv2.boxPoints(((s.px[0], s.px[1]), (side + 8, side + 8), s.yaw)).astype(int)
        cv2.polylines(vis, [box], True, (0, 255, 255), 6)
        cv2.putText(vis, 'PICK', (int(s.px[0]) - 22, int(s.px[1]) - int(side)), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 255, 255), 3)
    return vis


# 구간별 속도 옵션 → (points 키, 설명). 안 주면: 이동은 --vel, 내리고 드는 동작은 min(--vel, 10)
SPEEDS = {
    'vel_approach': ('VEL_APPROACH', '집을 큐브 위로 이동'),
    'vel_pick_down': ('VEL_PICK_DOWN', '집으러 내려감'),
    'vel_lift': ('VEL_LIFT', '집어 들기, 쥔 채 올라감'),
    'vel_carry': ('VEL_CARRY', '상자에서 판으로 이동'),
    'vel_place_down': ('VEL_PLACE_DOWN', '판에 내려놓으러 내려감'),
    'vel_place_up': ('VEL_PLACE_UP', '놓고 올라감'),
    'vel_return': ('VEL_RETURN', '놓은 뒤 상자로 복귀'),
}


def add_step_confirm(robot, ask=input):
    """로봇이 움직이거나 그리퍼를 쓰기 전에 사람의 확인을 받는다. q 를 치면 EStop 으로 중단한다."""
    def wrap(name, describe):
        method = getattr(robot, name)

        def stepped(*args, **kw):
            text = describe(args, kw)
            if ask(f'\n  다음 동작: {text}  → Enter 실행, q 중단 ').strip().lower() == 'q':
                raise EStop('사용자가 중단했다')
            return method(*args, **kw)
        setattr(robot, name, stepped)

    pose = lambda a: '[' + ', '.join(f'{v:.1f}' for v in a[0]) + ']'              # noqa: E731
    wrap('movel', lambda a, k: f"직선 이동 {k.get('what', '')} P{pose(a)}")
    wrap('movej', lambda a, k: f"관절 이동 {k.get('what', '')} J{pose(a)}")
    wrap('gripper', lambda a, k: f"그리퍼 {a[0]}% ({k.get('what', '')})")


def read_robot(ip):
    """실제 로봇의 (TCP, 관절)을 읽기만 한다 (연결·활성화·모드 변경 없음). 못 읽으면 (None, None)."""
    try:
        from fairino import Robot
        r = Robot.RPC(ip)
        time.sleep(0.5)
        tcp, joints = r.GetActualTCPPose(), r.GetActualJointPosDegree()
        r.CloseRPC()
        ok = isinstance(tcp, tuple) and tcp[0] == 0
        return (list(tcp[1]) if ok else None), (list(joints[1]) if isinstance(joints, tuple) and joints[0] == 0 else None)
    except Exception as e:
        print('  로봇을 읽지 못함:', e)
        return None, None


def main():
    ap = argparse.ArgumentParser(description='상자 1 에서 글자 큐브 집기 시험')
    ap.add_argument('--model', required=True)
    ap.add_argument('--orient', required=True)
    ap.add_argument('--need', default='', help='필요한 글자(쉼표). 예: 2 또는 E,L,2')
    ap.add_argument('--word', default='', help='판 1 에 배열할 단어 (예: RED)')
    ap.add_argument('--digit', default='', help='배열할 숫자 (예: 1)')
    ap.add_argument('--return', dest='do_return', action='store_true',
                    help='--word 로 나열한 뒤 판 1 의 큐브를 상자 1 로 되돌린다')
    ap.add_argument('--dry', action='store_true', help='로봇은 움직이지 않는다')
    ap.add_argument('--step', action='store_true', help='동작마다 Enter 로 확인 (첫 실물 시험용)')
    ap.add_argument('--place-at', default='', help='집은 큐브를 내려놓을 티칭 점 이름 (예: P_SLOT1_1)')
    ap.add_argument('--place-xy', type=float, nargs=2, metavar=('X', 'Y'), help='내려놓을 좌표 [mm] (--place-z 필요)')
    ap.add_argument('--place-z', type=float, help='내려놓을 TCP 높이 [mm] (큐브를 쥔 채 바닥에 닿은 값)')
    ap.add_argument('--push-model', default='', help='밀기 정책 모델 (예: models/push_policy.pt). 주면 막힌 큐브를 밀어서 집는다')
    ap.add_argument('--put-back', action='store_true', help='집어서 들었다가 제자리에 내려놓는다')
    ap.add_argument('--vel', type=float, default=10.0, help='이동 속도 [%%] (기본 10)')
    for name, (_, text) in SPEEDS.items():
        ap.add_argument('--' + name.replace('_', '-'), type=float, help=text + ' 속도 [%%]')
    ap.add_argument('--conf', type=float, default=0.4)
    ap.add_argument('--ip', default=DEFAULT_IP)
    a = ap.parse_args()

    pts = Points(SRC_YAML)
    for name, (key, text) in SPEEDS.items():
        value = getattr(a, name)
        if value is not None:
            if not 1 <= value <= 100:
                sys.exit(f'--{name.replace("_", "-")} 는 1~100')
            pts._flat[key] = value
            print(f'속도 {text}: {value:.0f}%')
    if pts.get('BOX1_CAM_A') is None:
        if not a.dry:
            sys.exit('BOX1_CAM_A/T 가 비어 있다. 먼저 tools/calib/set_box1_cam.py 로 잰다 (--dry 로는 흐름만 볼 수 있다)')
        print('!! BOX1_CAM_A/T 가 비어 있어 가짜 변환을 쓴다. 로봇 좌표는 틀리고 움직임의 순서와 손목 각도만 본다')
        pts._flat['BOX1_CAM_A'], pts._flat['BOX1_CAM_T'] = FAKE_A, FAKE_T
    if bool(a.need) == bool(a.word):
        sys.exit('--need 와 --word 중 하나만 준다')
    if a.word and (a.put_back or a.place_at or a.place_xy):
        sys.exit('--word 는 --put-back, --place-at, --place-xy 와 같이 쓸 수 없다')
    if a.do_return and not a.word:
        sys.exit('--return 은 --word 와 같이 준다')
    needed = Counter(x.strip().upper() for x in a.need.split(',') if x.strip())
    if a.word:
        needed = Counter(a.word.upper() + a.digit)
        layout(pts, a.word, a.digit)                # 티칭·글자 수가 틀리면 카메라를 열기 전에 멈춘다
    dest = None                                    # 내려놓을 (x, y, z)
    if a.place_at:
        pose = pts.pose(a.place_at)
        dest = (pose[0], pose[1], pose[2])
    elif a.place_xy:
        if a.place_z is None:
            sys.exit('--place-xy 는 --place-z 도 같이 줘야 한다')
        dest = (a.place_xy[0], a.place_xy[1], a.place_z)
    if a.push_model and a.put_back:
        sys.exit('--push-model 은 --put-back 과 같이 쓸 수 없다')
    if dest and a.put_back:
        sys.exit('--put-back 과 --place-at/--place-xy 는 같이 쓸 수 없다')

    yolo, net = YOLO(a.model), load_model(os.path.expanduser(a.orient))
    cam = D435()
    view = LiveView(cam)
    med, tracker = DepthMedian(5), FaceTracker()

    shown = {}
    out_dir = os.path.join(WS, 'records', 'pick_run')
    os.makedirs(out_dir, exist_ok=True)

    picked_px = []                                  # --dry: 이미 "집은" 큐브 (실제로는 상자에 그대로 있다)

    def on_target(target, plan):
        if a.dry:
            picked_px.append(target.ref['seen'].px)
        vis = draw_scan(shown['bgr'], shown['seen'], cam.K[0][0], needed, target)
        cv2.imwrite(os.path.join(out_dir, time.strftime('%m%d_%H%M%S_pick.png')), vis)
        view.show(vis)

    def detect():
        """멈춘 뒤 여러 장을 찍어 depth 를 합치고 한 번 판정한다."""
        time.sleep(0.3)
        for _ in range(10):                         # 버퍼에 남은 옛 프레임(로봇이 움직이던 때)을 버린다
            view.grab()
        bgr, depth = None, None
        for _ in range(FRAMES):
            bgr, d = view.grab()
            depth = med.push(d)
        try:
            seen = scan_letters(bgr, depth, cam.K, yolo, net, tracker, conf=a.conf)
            seen = [s for s in seen if all(math.dist(s.px, p) > 15 for p in picked_px)]
            shown['bgr'], shown['seen'] = bgr, seen
            view.show(draw_scan(bgr, seen, cam.K[0][0], needed))
            return seen
        except ValueError as e:                     # 바닥을 맞출 depth 가 부족함 등 (카메라가 엉뚱한 곳을 봄)
            print('카메라 판정 실패:', e)
            return None

    robot = RobotIO(pts, dry_run=a.dry, log=print)
    real_tcp = False                                # --dry 에서 실제 TCP 를 읽었는지
    if a.dry:
        # 움직이지 않으니 TCP 는 가짜(0)다. 로봇이 지금 스캔 자세에 서 있다고 보고 실제 TCP 를 읽어 쓴다
        tcp, joints = read_robot(a.ip)
        if tcp is None:
            print('!! 실제 TCP 를 못 읽어 (0, 0) 으로 계산한다. 집기 좌표의 절대값은 틀리고 순서와 손목 각도만 본다')
        else:
            if joints is not None:
                off = max(abs(x - y) for x, y in zip(joints, pts.joints('P_SCAN_BOX1_0')))
                if off > 1.5:
                    view.close()
                    cam.stop()
                    sys.exit(f'로봇이 P_SCAN_BOX1_0 에서 {off:.1f}° 떨어져 있다. 카메라가 상자 1 을 보고 있지 않아 '
                             '결과가 의미 없다. 웹 화면에서 P_SCAN_BOX1_0 으로 이동한 뒤 다시 실행한다')
            print(f'스캔 자세로 보고 계산한다: 현재 TCP ({tcp[0]:.1f}, {tcp[1]:.1f}), rz {tcp[5]:.1f}')
            robot.tcp_pose = lambda: list(tcp)
            real_tcp = True
    if a.step:
        add_step_confirm(robot)
    robot.vel_move = a.vel
    robot.vel_pick = min(a.vel, float(pts.get('vel_pick', 10)))
    pick = LetterPick(robot, pts, detect, on_target=on_target)
    if real_tcp:
        pick.box_filter = True                      # 실제 TCP 를 읽었으면 --dry 에서도 상자 밖을 거른다
    picker = pick
    if a.push_model:                                # torch 가 필요해서 쓸 때만 불러온다
        from fr5_task.push_policy import make_push_picker
        picker = make_push_picker(pick, robot, pts, os.path.expanduser(a.push_model))
    try:
        if not a.dry:
            input(f'\n로봇이 움직인다 (속도 {a.vel:.0f}%). 비상 정지 버튼을 손 닿는 곳에 두고 Enter (그만두려면 Ctrl+C) ')
        robot.connect()
        if a.word:
            if a.do_return:
                res = run_cycle(picker, LetterPlace(robot, pts), ReturnTray(robot, pts), pts, a.word, a.digit,
                                scan=pick.scan)
            else:
                res = arrange(picker, LetterPlace(robot, pts), pts, a.word, a.digit)
            print('\n결과:', res)
            return
        res = (pick.pick_and_put_back if a.put_back else picker.pick)(needed)
        print('\n결과:', res)
        if res.ok and dest is not None:
            placer = LetterPlace(robot, pts)
            print(f'\n내려놓기: ({dest[0]:.1f}, {dest[1]:.1f}, z {dest[2]:.1f}), 손목 {res.place_rz:.1f}°')
            placer.place(*dest, res.place_rz, here=pick.carry_pose, back_to='P_SCAN_BOX1_0')
            print('내려놓았다. 글자 위쪽이 base -Y(사람 쪽에서 읽힘)를 향해야 한다')
        if res.ok and not a.put_back and not a.dry:
            print('큐브를 쥔 채 서 있다. 내려놓으려면 로봇을 직접 조작하거나 --put-back 으로 다시 실행')
    except CalibrationMissing as e:
        sys.exit(str(e))
    except RuntimeError as e:                       # 로봇 오류, 재잡기 자리 없음, 사용자가 q 로 중단
        sys.exit(f'중단: {e}\n큐브를 쥔 채 멈췄을 수 있다. 주변을 확인하고 조그로 옮긴다')
    finally:
        view.close()
        cam.stop()
        robot.close()


if __name__ == '__main__':
    main()
