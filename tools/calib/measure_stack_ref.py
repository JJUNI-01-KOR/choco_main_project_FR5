#!/usr/bin/env python3
"""탑 정렬 보정(correct_stack) 기준값 재기 + 부호 확인 (김찬중, 12/01).

준비: 로봇이 P_STACK2 에 놓은 큐브 1개가 판 2 에 있고, 그리퍼는 비어 있다 (손가락 벌림).
      (stack_test layers:=1 을 돌리고 난 직후 상태. 손으로 놓으면 기준이 그만큼 틀어진다)

1) P_STACK2_PICKUP 에서 큐브 윗면을 찍어 STACK_REF_CAM_MM / STACK_REF_YAW_IMG 로 쓸 값을 보여준다.
2) 로봇을 +X 5 mm, +Y 5 mm, rz +5° 로 차례로 옮겨 찍고 보정값을 계산한다. 맞으면 각각
   (-5, 0, 0), (0, -5, 0), (0, 0, -5) 가 나와야 한다 (큐브는 그대로인데 손이 옮겨 갔으므로 되돌아오라는 값).
   X/Y 두 번의 결과로 STACK_CAM_A 도 실측해서 지금 값과 비교한다.

  python3 tools/calib/measure_stack_ref.py           # 기준 + 부호 확인
  python3 tools/calib/measure_stack_ref.py --ref-only # 기준만 (로봇을 옆으로 옮기지 않는다)
"""
import argparse
import os
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WS, 'src', 'fr5_task'))
sys.path.insert(0, os.path.join(WS, 'src', 'fr5_vision'))
from fr5_task.points import Points                       # noqa: E402
from fr5_task.robot_io import RobotIO, offset_pose       # noqa: E402
from fr5_task.stack_fix import stack_fix                 # noqa: E402
from fr5_vision.d435 import D435                         # noqa: E402
from fr5_vision.stack_height import stack_top            # noqa: E402

STEP_MM, STEP_DEG = 5.0, 5.0


def look(cam, pts, frames=7):
    time.sleep(0.5)                     # 로봇이 멈춘 뒤 흔들림
    for _ in range(15):
        cam.grab()
    depths, bgr = [], None
    for _ in range(frames):
        bgr, d = cam.grab()
        depths.append(np.where(d > 0, d * 1000.0, np.nan))
    roi = tuple(pts.get('STACK_DEPTH_ROI', [150, 120, 848, 480]))
    top = stack_top(np.nanmedian(np.stack(depths), axis=0), cam.K, bgr=bgr, roi=roi)
    if top is None:
        raise SystemExit('판 2 에서 큐브 윗면을 못 찾음 (큐브가 있는지, 카메라 시야 안인지 확인)')
    print(f'  윗면 ({top["by"]}): 중심 ({top["center_mm"][0]:.2f}, {top["center_mm"][1]:.2f}) mm, '
          f'회전 {top["yaw"]:.2f}°, 높이 {top["height"]:.1f} mm, 한 변 {top["side_mm"]:.1f} mm')
    return top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref-only', action='store_true', help='기준만 재고 로봇을 옆으로 옮기지 않는다')
    args = ap.parse_args()

    pts = Points()
    robot = RobotIO(pts)
    robot.connect()
    cam = D435(profiles=[(848, 480, 30), (848, 480, 15)])     # 주문 흐름과 같은 설정
    try:
        if pts.get('P_STACK2_VIA') is not None:
            robot.move_point('P_STACK2_VIA')
        home = pts.pose('P_STACK2_PICKUP')
        robot.movel(home, what='P_STACK2_PICKUP')
        input('판 2 에 로봇이 놓은 큐브 1개, 그리퍼는 빈 상태인지 확인하고 Enter ')

        print('[기준]')
        ref = look(cam, pts)
        print('\npoints.yaml 에 넣을 값:')
        print(f'  STACK_REF_CAM_MM: [{ref["center_mm"][0]:.1f}, {ref["center_mm"][1]:.1f}]')
        print(f'  STACK_REF_YAW_IMG: {ref["yaw"]:.1f}')
        if args.ref_only:
            return

        # 방금 잰 기준으로 계산해야 이동량만 보인다
        test_pts = dict(pts._flat, STACK_REF_CAM_MM=list(ref['center_mm']), STACK_REF_YAW_IMG=ref['yaw'],
                        STACK_FIX_MAX_MM=50, STACK_FIX_MAX_DEG=45)
        moves = [('+X 5 mm', dict(dx=STEP_MM), (-STEP_MM, 0.0, 0.0)),
                 ('+Y 5 mm', dict(dy=STEP_MM), (0.0, -STEP_MM, 0.0)),
                 ('rz +5°', dict(drz=STEP_DEG), (0.0, 0.0, -STEP_DEG))]
        seen, ok = [], True
        for name, move, want in moves:
            print(f'\n[{name}]')
            robot.movel(offset_pose(home, **move), vel=10, what=name)
            top = look(cam, pts)
            seen.append(top)
            got = stack_fix(top, 2, test_pts)           # 큐브 1개 위에 놓는 경우 = 2층
            robot.movel(home, vel=10, what='P_STACK2_PICKUP')
            if got is None:
                print('  보정값 없음')
                ok = False
                continue
            err = [g - w for g, w in zip(got, want)]
            good = abs(err[0]) < 1.5 and abs(err[1]) < 1.5 and abs(err[2]) < 1.5
            ok &= good
            print(f'  보정값 ({got[0]:.2f}, {got[1]:.2f}, {got[2]:.2f}) / 맞으면 {want} → {"OK" if good else "틀림"}')

        # X·Y 이동으로 실측한 카메라 → base 행렬: A · Δcam = 큐브가 손 기준으로 옮겨 간 양 (-5, 0), (0, -5)
        dc = np.array([[t['center_mm'][0] - ref['center_mm'][0], t['center_mm'][1] - ref['center_mm'][1]]
                       for t in seen[:2]]).T
        if abs(np.linalg.det(dc)) > 1e-3:
            A = np.array([[-STEP_MM, 0.0], [0.0, -STEP_MM]]) @ np.linalg.inv(dc)
            print(f'\n실측 STACK_CAM_A: [[{A[0, 0]:.4f}, {A[0, 1]:.4f}], [{A[1, 0]:.4f}, {A[1, 1]:.4f}]]')
            print(f'지금 STACK_CAM_A: {pts["STACK_CAM_A"]}')
        print('\n결과:', '부호·크기 모두 맞음' if ok else '틀린 항목이 있음 → 위 실측 행렬로 STACK_CAM_A 를 바꾸거나, '
              '회전만 틀리면 STACK_FIX_USE_YAW: false')
    finally:
        cam.stop()
        robot.close()


if __name__ == '__main__':
    main()
