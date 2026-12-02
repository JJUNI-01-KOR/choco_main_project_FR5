# 탑 정렬 보정 correct_stack (김찬중, 12/01).
#
# 2층부터 큐브를 쥔 채 P_STACK2_PICKUP 에 서서 아래 큐브 윗면을 찍고, 놓을 자리를 그 큐브 위로 옮긴다.
# 벨트 끝 보정(correct_pick)은 "그리퍼 안에서 큐브가 가운데" 를 맞추고, 이건 "탑 위 어디에 놓나" 를 맞춘다.
#
#   [dx, dy] = STACK_CAM_A · (찍은 윗면 중심 - STACK_REF_CAM_MM)          (카메라 mm → base mm)
#   drz      = GRIP_TURN_SIGN · fold(base 기준 윗면 방향 - base 기준 기준 방향)
#
# STACK_REF_CAM_MM / STACK_REF_YAW_IMG: 그리퍼가 P_STACK2 에 놓은 큐브가 P_STACK2_PICKUP 에서 보이는 자리
#   (= 손끝 축이 탑 윗면 높이에서 지나는 자리). 11/30 1~3층 기록 평균. 다시 재려면 tools/calib/measure_stack_ref.py
# STACK_CAM_A: BOX2_CAM_A(스캔 자세 rz 90) 를 rz -177.3 만큼 돌린 값. 손목에 붙은 카메라라 자세를 돌리면 같이 돈다
#   (상자 1(rz -90)과 상자 2(rz 90) 실측 행렬이 180° 관계인 것으로 확인).
import math

from . import cam_map


# top: fr5_vision.stack_height.stack_top 의 반환값 (None 이면 못 찾음).
# 반환: (dx, dy, drz) [mm, mm, deg] 또는 None (티칭값 그대로 놓는다).
def stack_fix(top, layer, pts, log=print, cube_mm=25.0):
    if top is None:
        log(f'{layer}층 보정: 아래 큐브 윗면이 안 보임 → 티칭값')
        return None
    expect = (layer - 1) * cube_mm
    tol = float(pts.get('STACK_DEPTH_TOL', 8.0))
    if abs(top['height'] - expect) > tol:
        log(f'{layer}층 보정: 탑 높이 {top["height"]:.0f} mm (예상 {expect:.0f}) → 다른 것을 봤을 수 있어 티칭값')
        return None
    A, ref = pts.get('STACK_CAM_A'), pts.get('STACK_REF_CAM_MM')
    if A is None or ref is None:        # 큐브를 쥔 채 죽지 않게: 값이 없으면 보정 없이 놓는다
        log(f'{layer}층 보정: STACK_CAM_A / STACK_REF_CAM_MM 이 points.yaml 에 없음 → 티칭값')
        return None
    rx, ry = ref
    ex, ey = top['center_mm'][0] - rx, top['center_mm'][1] - ry
    dx = A[0][0] * ex + A[0][1] * ey
    dy = A[1][0] * ex + A[1][1] * ey
    drz = 0.0
    if pts.get('STACK_FIX_USE_YAW', True):
        ref_yaw = float(pts.get('STACK_REF_YAW_IMG', 0.0))
        turn = cam_map.fold(cam_map.angle_to_base(top['yaw'], A) - cam_map.angle_to_base(ref_yaw, A))
        drz = float(pts.get('GRIP_TURN_SIGN', 1)) * turn
    max_mm = float(pts.get('STACK_FIX_MAX_MM', 8.0))
    if math.hypot(dx, dy) > max_mm:
        log(f'{layer}층 보정값이 너무 큼 ({dx:.1f}, {dy:.1f}) mm > {max_mm:.0f} → 탑이 크게 밀렸거나 잘못 봄. 티칭값')
        return None
    max_deg = float(pts.get('STACK_FIX_MAX_DEG', 10.0))
    if abs(drz) > max_deg:
        log(f'{layer}층 회전 보정 {drz:.1f}° 가 너무 큼 → 위치만 보정')
        drz = 0.0
    return dx, dy, drz
