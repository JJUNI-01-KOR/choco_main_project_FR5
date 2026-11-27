# 권오민 파트: 상자 2 에서 막힌 색 큐브를 밀어 잡을 틈 만들기.
# 미는 방법은 김예은의 강화학습 밀기(push_policy.py)를 고치지 않고 그대로 부른다. 글자 쪽(PickWithPush)과 같은 역할이다.
#
# 글자 쪽과 다른 점은 두 가지뿐이다.
#   - 상자 좌표: BOX1 이 아니라 BOX2_CORNER_CUBES (tools/calib/measure_box2_corners.py 로 잰 값)
#   - 큐브 목록: LetterPick 의 Candidate 가 아니라 Supply 의 Target (x, y, yaw 가 로봇 좌표)
# 정책은 큐브가 글자인지 색인지 보지 않는다. 상자 크기와 큐브 크기(25 mm)가 학습 때와 같으면 된다.
#
# torch 가 필요하다 (push_policy 가 불러온다). 그래서 이 파일은 밀기를 켤 때만 불러온다.
# ros2 run 의 시스템 파이썬에는 torch 가 없으니 가상환경 파이썬으로 실행한다 (supply_test.py 머리말 참고).
from .push_policy import PushPolicy, PushRunner, frame_from_corner_cubes, load_geom_cfg

SIZE_TOL_MM = 5.0       # 상자 안쪽 크기가 학습 값과 이보다 다르면 경고한다 (글자 쪽 make_push_picker 와 같은 기준)


class SupplyPush:
    #   model_path : 밀기 정책 모델 (models/push_policy.pt)
    def __init__(self, robot, points, model_path, log=print):
        corners = points.get('BOX2_CORNER_CUBES')
        if not corners:
            raise KeyError('points.yaml 에 BOX2_CORNER_CUBES 가 있어야 한다 (tools/calib/measure_box2_corners.py)')
        cfg = load_geom_cfg()
        frame = frame_from_corner_cubes(corners)
        hx, hy = (1000.0 * v for v in cfg['tray_inner_half'])
        log(f'밀기 정책(상자 2): 상자 중심 ({frame.cx:.1f}, {frame.cy:.1f}), 회전 {frame.rot_deg:.2f}°, '
            f'추정 안쪽 반 크기 {frame.half_mm[0]:.1f} x {frame.half_mm[1]:.1f} mm (학습 {hx:.0f} x {hy:.0f})')
        if abs(frame.half_mm[0] - hx) > SIZE_TOL_MM or abs(frame.half_mm[1] - hy) > SIZE_TOL_MM:
            log('경고: 상자 크기가 학습 값과 5mm 넘게 다르다. 벽 근처 밀기가 벽에 닿을 수 있다')
        self.runner = PushRunner(robot, points, PushPolicy(model_path, cfg, frame), log=log)
        self.log = log
        self.history = []       # [(대상 색, PushPlan)] 시험·로그용

    # 막힌 주문 색 큐브 하나를 열도록 한 번 민다. 반환: 밀었는지 (안전한 후보가 없으면 False).
    #   targets : Supply.scan 이 준 Target 목록 (상자 2 의 큐브 전부)
    #   color   : 주문 색. 이 색이면서 잡을 수 없는 큐브가 밀 대상 후보다
    #   pushes  : 이 큐브를 집으려고 지금까지 민 횟수 (정책의 입력)
    #   ref_rz  : 스캔 자세의 손목 rz. 손목이 덜 도는 쪽으로 미는 각도를 고른다
    # 대상이 여럿이면 글자 쪽과 같은 순서로 고른다: 밀면 바로 열림 → 모서리에 끼지 않음 → 정책이 준 확률.
    def push(self, targets, color, pushes, ref_rz=None):
        cubes = [(t.x, t.y, t.yaw) for t in targets]
        blocked = [i for i, t in enumerate(targets) if t.label == color and not t.graspable]
        plans = [(i, self.runner.plan(cubes, i, pushes, ref_rz)) for i in blocked]
        plans = [(i, p) for i, p in plans if p is not None]
        if not plans:
            self.log('밀기: 안전한 후보가 없음 → 밀지 않음')
            return False
        i, plan = max(plans, key=lambda ip: (ip[1].opens, not ip[1].target_in_corner, ip[1].prob))
        t = targets[i]
        self.log(f'밀기 {pushes + 1}: 대상 {t.label} ({t.x:.1f}, {t.y:.1f}), 후보 {plan.index} ({plan.kind}), '
                 f'({plan.pushed[0]:.1f}, {plan.pushed[1]:.1f}) 큐브를 {plan.theta_deg:.0f}° 로 {plan.dist_mm:.0f}mm, '
                 f'손목 {plan.rz:.1f}°, 열림 예측 {plan.opens}, 확률 {plan.prob:.2f} (안전한 후보 {plan.valid_count}개)'
                 + (', 대상이 모서리에 있음' if plan.target_in_corner else ''))
        self.history.append((t.label, plan))
        self.runner.execute(plan)
        return True
