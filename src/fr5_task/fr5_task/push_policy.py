"""상자 1 에서 막힌 글자 큐브를 밀어 잡을 틈 만들기 (강화학습 밀기 정책 실행). ROS 를 모른다.

흐름 (LetterPick.pick 이 NEED_PUSH 를 돌려줬을 때)
  스캔한 큐브(base mm) → 상자 좌표(상자 안쪽 중심 원점, m)로 바꿈 → push_geom 으로 후보 220개·관측 만들기
  → 학습한 정책이 안전한 후보 중 하나를 고름 → 로봇 좌표로 되돌려 밀기 1회 → 다시 스캔해서 집기 시도
  밀기는 대상 하나당 최대 PUSH_MAX(3)번. 넘거나, 안전한 후보가 없거나, 대상이 모서리에 낀 채
  PUSH_CORNER_TRIES(2)번 더 밀어도 그대로면 사람을 부른다 (NEED_HUMAN). 시뮬 학습 규칙과 같다.

규칙과 강화학습의 경계
  - 규칙(코드): 후보 생성·안전 검사(push_geom), 밀기 동작, 모서리·횟수 실패 판정, 열림 판정(grasp_checker)
  - 강화학습: 후보 중 어느 것을 밀지 고르기 (CandidatePolicy.scorer)

모델: choco-FR5-push-RL 의 scripts/cat_ppo/train_cat.py 로 학습한 model_*.pt (CandidatePolicy 가중치).
      모델 파일은 저장소에 넣지 않는다 (models/ 에 두고 GitHub Release 로 공유).
필요: torch (CPU 판으로 충분).
"""
import math
from collections import Counter
from dataclasses import dataclass

import torch
import torch.nn as nn

from .letter_pick import NEED_PUSH, PickResult
from .letter_select import BLOCKED
from .push_geom import CUBE, StandaloneGeometry

NEED_HUMAN = 'NEED_HUMAN'      # 밀어도 못 엶 (횟수 초과, 안전한 후보 없음, 모서리에 낌) → 사람 호출

CTX, FEAT = 51, 12             # 관측 = 대상 주변 51 + 후보마다 12 (train_cat.py 와 같아야 한다)
TRAIN_CUBES = 19               # 학습 때 큐브 수. 적게 보이면 멀리 떨어진 가짜 큐브로 채운다
FAR_M = 5.0                    # 가짜 큐브 자리 (상자 밖 멀리 = 관측 반경 밖이라 무시된다)
N_NEIGHBOUR, N_TARGET = 180, 12  # 후보 순서: 이웃 밀기 180, 대상 밀기 12, 벽 따라 밀기 28
STICKY_MM = 40.0               # 다시 스캔한 뒤 같은 대상으로 보는 거리


class CandidatePolicy(nn.Module):
    """train_cat.py 와 같은 구조 (가중치를 그대로 읽으려고). 실물에서는 scorer 만 쓴다."""

    def __init__(self, hidden=128):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(CTX + FEAT, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, 1))
        self.embed = nn.Sequential(nn.Linear(CTX + FEAT, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU())
        self.critic = nn.Sequential(
            nn.Linear(CTX + 2 * hidden, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, 1))

    def scores(self, obs):
        """관측 (n, 51 + 후보 x 12) → 후보 점수 (n, 후보 수)."""
        n = obs.shape[0]
        ctx = obs[:, :CTX]
        cand = obs[:, CTX:].reshape(n, -1, FEAT)
        x = torch.cat([ctx[:, None].expand(-1, cand.shape[1], -1), cand], dim=-1)
        return self.scorer(x).squeeze(-1)


def load_policy(path):
    """model_*.pt ({'model': state_dict, ...}) 를 읽는다. 가중치만 읽는다 (weights_only)."""
    ck = torch.load(path, map_location='cpu', weights_only=True)
    net = CandidatePolicy()
    net.load_state_dict(ck['model'] if 'model' in ck else ck)
    net.eval()
    return net


# ---------------------------------------------------------------- 상자 좌표
def _fold90(deg):
    return (deg + 45.0) % 90.0 - 45.0


@dataclass
class TrayFrame:
    """상자 1 안쪽 좌표: 원점 = 안쪽 중심, 축 = base 축을 rot_deg 만큼 돌린 것, 단위 m."""
    cx: float                  # 상자 안쪽 중심 (base mm)
    cy: float
    rot_deg: float = 0.0       # 상자 x 축의 base 각도
    half_mm: tuple = (150.0, 150.0)   # 네 점에서 추정한 안쪽 반 크기 (확인용)
    fit_err_mm: float = 0.0    # 네 점이 직사각형에서 벗어난 최대 거리

    def to_tray(self, x_mm, y_mm):
        r = math.radians(-self.rot_deg)
        dx, dy = x_mm - self.cx, y_mm - self.cy
        return ((math.cos(r) * dx - math.sin(r) * dy) / 1000.0, (math.sin(r) * dx + math.cos(r) * dy) / 1000.0)

    def to_base(self, x_m, y_m):
        r = math.radians(self.rot_deg)
        return (self.cx + 1000.0 * (math.cos(r) * x_m - math.sin(r) * y_m),
                self.cy + 1000.0 * (math.sin(r) * x_m + math.cos(r) * y_m))

    def angle_to_tray(self, deg_base):
        return math.radians(deg_base - self.rot_deg)

    def angle_to_base(self, rad_tray):
        return math.degrees(rad_tray) + self.rot_deg


def frame_from_corner_cubes(corners, cube_mm=CUBE * 1000.0):
    """상자 네 모서리에 밀어 붙인 큐브 중심 (base mm) 네 개 → TrayFrame.

    corners 순서: [사진 왼쪽 위, 오른쪽 위, 왼쪽 아래, 오른쪽 아래] (이웃한 점끼리 변을 이루면 어느 쪽이 위든 된다).
    큐브 중심은 벽에서 반 변(12.5mm) 안쪽이므로 안쪽 크기 = 큐브 중심 범위 + 큐브 한 변.
    """
    p = [tuple(map(float, c)) for c in corners]
    if len(p) != 4:
        raise ValueError('모서리 큐브 좌표는 4개여야 한다')
    cx = sum(q[0] for q in p) / 4.0
    cy = sum(q[1] for q in p) / 4.0
    # 네 변의 각도를 90° 주기로 접어 평균 (4배 각 평균)
    edges = [(0, 1), (2, 3), (0, 2), (1, 3)]
    s = c = 0.0
    for i, j in edges:
        a = math.atan2(p[j][1] - p[i][1], p[j][0] - p[i][0])
        s += math.sin(4 * a)
        c += math.cos(4 * a)
    rot = _fold90(math.degrees(math.atan2(s, c) / 4.0))
    f = TrayFrame(cx, cy, rot)
    local = [f.to_tray(*q) for q in p]
    hx = sum(abs(q[0]) for q in local) / 4.0 * 1000.0
    hy = sum(abs(q[1]) for q in local) / 4.0 * 1000.0
    err = max(max(abs(abs(q[0]) * 1000.0 - hx), abs(abs(q[1]) * 1000.0 - hy)) for q in local)
    f.half_mm = (hx + cube_mm / 2.0, hy + cube_mm / 2.0)
    f.fit_err_mm = err
    return f


def frame_from_points(points):
    """points.yaml 의 BOX1_TRAY_CENTER/BOX1_TRAY_ROT_DEG (안쪽 모서리 실측 후) 또는 BOX1_CORNER_CUBES 로."""
    center = points.get('BOX1_TRAY_CENTER')
    if center is not None:
        return TrayFrame(float(center[0]), float(center[1]), float(points.get('BOX1_TRAY_ROT_DEG', 0.0)))
    corners = points.get('BOX1_CORNER_CUBES')
    if corners is None:
        raise KeyError('points.yaml 에 BOX1_TRAY_CENTER 또는 BOX1_CORNER_CUBES 가 있어야 한다')
    return frame_from_corner_cubes(corners)


# ---------------------------------------------------------------- 계획
@dataclass
class PushPlan:
    index: int                 # 후보 번호 (0~219)
    kind: str                  # neighbour / target / wall
    start: tuple               # 손가락을 내릴 자리 (base mm)
    end: tuple                 # 밀기 끝 (base mm)
    theta_deg: float           # 미는 방향 (base 각도)
    dist_mm: float             # 손가락 이동 거리 (큐브 이동 + 시작 간격 5mm)
    rz: float                  # 손목 각도 (손가락 평평한 면이 미는 방향을 봄)
    pushed: tuple              # 밀릴 큐브 중심 (base mm, 로그용)
    opens: bool                # 기하 예측: 밀면 대상이 바로 열림
    prob: float                # 정책이 이 후보에 준 확률 (안전한 후보끼리 softmax)
    valid_count: int           # 안전한 후보 수
    target_in_corner: bool


def _kind(i):
    return 'neighbour' if i < N_NEIGHBOUR else 'target' if i < N_NEIGHBOUR + N_TARGET else 'wall'


def push_rz(theta_deg, grip_axis_deg, ref_rz_deg, turn_sign=1.0, near_rz=None):
    """손가락이 미는 방향과 직각으로 닫히는(= 닫힌 손가락의 평평한 면이 미는 방향을 보는) TCP rz.

    letter_pose.finger_axis_deg(rz) = grip_axis + sign·(rz - ref_rz) 가 theta + 90° 가 되는 rz.
    rz 와 rz+180° 는 같은 모양이라 near_rz(지금 손목)에 가까운 쪽을 고른다. 돌려주는 값은 [-180, 180).
    """
    rz = ref_rz_deg + (theta_deg + 90.0 - grip_axis_deg) * turn_sign
    ref = ref_rz_deg if near_rz is None else near_rz
    rz = rz + 180.0 * round((ref - rz) / 180.0)
    return (rz + 180.0) % 360.0 - 180.0


class PushPolicy:
    """스캔 결과 + 대상 → 밀기 계획. 로봇을 움직이지 않는다 (순수 계산)."""

    def __init__(self, model_path, geom_cfg, frame, net=None):
        self.geom = StandaloneGeometry(geom_cfg, 'cpu')
        self.net = net if net is not None else load_policy(model_path)
        self.frame = frame

    def tensors(self, cubes, target):
        """cubes: [(x_mm, y_mm, yaw_deg_base)], target: 그중 대상 번호 → xy (1, K, 2), yaw (1, K) (대상이 0번)."""
        order = [target] + [i for i in range(len(cubes)) if i != target]
        tx, ty = cubes[target][0], cubes[target][1]
        rest = sorted(order[1:], key=lambda i: (cubes[i][0] - tx) ** 2 + (cubes[i][1] - ty) ** 2)
        order = [target] + rest[:TRAIN_CUBES - 1]       # 많이 보이면 (중복 검출 등) 가까운 것만
        xy, yaw = [], []
        for i in order:
            xy.append(self.frame.to_tray(cubes[i][0], cubes[i][1]))
            yaw.append(self.frame.angle_to_tray(cubes[i][2]))
        for k in range(TRAIN_CUBES - len(order)):       # 가짜 큐브: 서로 겹치지 않게 멀리 한 줄로
            xy.append((FAR_M + 0.1 * k, FAR_M))
            yaw.append(0.0)
        return torch.tensor([xy], dtype=torch.float32), torch.tensor([yaw], dtype=torch.float32)

    def target_in_corner(self, cubes, target):
        xy, yaw = self.tensors(cubes, target)
        return bool(self.geom.target_in_corner(xy, yaw)[0])

    @torch.no_grad()
    def plan(self, cubes, target, push_count, ref_rz=None, grip=(0.0, 0.0, 1.0)):
        """밀기 1회 계획. 안전한 후보가 없으면 None.

        grip: (GRIP_AXIS_DEG, 기준 rz = P_BOX2_DROP 의 rz, GRIP_TURN_SIGN) - 손목 각도 계산용.
        """
        xy, yaw = self.tensors(cubes, target)
        count = torch.tensor([push_count], dtype=torch.long)
        obs = self.geom.observe(xy, yaw, count)
        cand = self.geom._cand
        valid = cand['valid'][0]
        if not bool(valid.any()):
            return None
        scores = self.net.scores(obs)[0].masked_fill(~valid, float('-inf'))
        prob = torch.softmax(scores, dim=0)
        i = int(scores.argmax())
        start = cand['start'][0, i].tolist()
        theta = float(cand['theta'][0, i])
        dist = float(cand['dist'][0, i])
        end = (start[0] + dist * math.cos(theta), start[1] + dist * math.sin(theta))
        # 밀릴 큐브: 손가락 앞에서 가장 가까운 큐브 (로그용)
        ahead = torch.tensor([start[0] + 0.02 * math.cos(theta), start[1] + 0.02 * math.sin(theta)])
        j = int(torch.linalg.norm(xy[0] - ahead, dim=-1).argmin())
        theta_base = self.frame.angle_to_base(theta)
        return PushPlan(
            index=i, kind=_kind(i),
            start=self.frame.to_base(*start), end=self.frame.to_base(*end),
            theta_deg=theta_base, dist_mm=dist * 1000.0,
            rz=push_rz(theta_base, grip[0], grip[1], grip[2], ref_rz),
            pushed=self.frame.to_base(*xy[0, j].tolist()),
            opens=bool(cand['opens'][0, i]), prob=float(prob[i]), valid_count=int(valid.sum()),
            target_in_corner=bool(self.geom.target_in_corner(xy, yaw)[0]))


# ---------------------------------------------------------------- 실행
def cubes_from_candidates(cands):
    """LetterPick.scan 의 Candidate 목록 → [(x, y, yaw_deg_base)]. 큐브 축 각도는 사진 각도를 base 로 옮긴 값."""
    out = []
    for c in cands:
        yaw = c.ref.get('yaw_base') if isinstance(c.ref, dict) else None
        if yaw is None:
            raise ValueError(f'{c.label} 큐브의 축 각도(yaw_base)가 없다. LetterPick.scan 결과를 넘긴다')
        out.append((c.x, c.y, float(yaw)))
    return out


class PushRunner:
    """밀기 1회를 로봇으로 실행한다 (시뮬과 같은 순서).

    손가락 닫기 → 시작점 위(PUSH_START_Z) → 시작점(PUSH_Z, 바닥 위 17mm)까지 내려감 → 미는 방향으로 dist 만큼
    → 반대로 PUSH_BACKOFF(5mm) 물러남 → PUSH_START_Z 로 들어 올림.
    """

    def __init__(self, robot, points, policy, log=print):
        self.robot = robot
        self.pts = points
        self.policy = policy
        self.log = log
        ref = points.pose('P_SLOT1_1')
        self.orient = (ref[3], ref[4])     # 손끝이 아래를 보는 자세 (LetterPick 과 같음)
        self.grip = (float(points['GRIP_AXIS_DEG']), float(points['P_BOX2_DROP']['p'][5]),
                     float(points['GRIP_TURN_SIGN']))

    def _pose(self, xy, z, rz):
        return [xy[0], xy[1], z, self.orient[0], self.orient[1], rz]

    def plan(self, cubes, target, push_count, ref_rz=None):
        return self.policy.plan(cubes, target, push_count, ref_rz=ref_rz, grip=self.grip)

    def execute(self, plan):
        z_top, z_push = float(self.pts['PUSH_START_Z']), float(self.pts['PUSH_Z'])
        vel = float(self.pts.get('PUSH_VEL', self.robot.vel_pick))
        back = float(self.pts.get('PUSH_BACKOFF', 5.0))
        th = math.radians(plan.theta_deg)
        backed = (plan.end[0] - back * math.cos(th), plan.end[1] - back * math.sin(th))
        self.robot.gripper(float(self.pts.get('PUSH_GRIP_PCT', 0)), what='밀기 전 손가락 닫기')
        self.robot.movel(self._pose(plan.start, z_top, plan.rz), what='밀기 시작점 위')
        self.robot.movel(self._pose(plan.start, z_push, plan.rz), vel=self.robot.vel_pick, what='밀기 높이로 내려감')
        self.robot.movel(self._pose(plan.end, z_push, plan.rz), vel=vel, what=f'밀기 {plan.dist_mm:.0f}mm')
        self.robot.movel(self._pose(backed, z_push, plan.rz), vel=self.robot.vel_pick, what='물러나기')
        self.robot.movel(self._pose(backed, z_top, plan.rz), what='들어 올리기')


def load_geom_cfg(path=None):
    """config/push_geom.yaml (학습 때 기하 설정값) 읽기."""
    import os

    import yaml

    from .points import default_path
    path = path or os.path.join(os.path.dirname(default_path()), 'push_geom.yaml')
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)['push_geom']


def make_push_picker(picker, robot, points, model_path, log=print):
    """LetterPick → 밀기까지 하는 picker. 상자 크기가 학습 값과 5mm 넘게 다르면 경고한다."""
    cfg = load_geom_cfg()
    frame = frame_from_points(points)
    hx, hy = (1000.0 * v for v in cfg['tray_inner_half'])
    log(f'밀기 정책: 상자 중심 ({frame.cx:.1f}, {frame.cy:.1f}), 회전 {frame.rot_deg:.2f}°, '
        f'추정 안쪽 반 크기 {frame.half_mm[0]:.1f} x {frame.half_mm[1]:.1f} mm (학습 {hx:.0f} x {hy:.0f}), '
        f'네 점 직사각형 오차 {frame.fit_err_mm:.1f} mm')
    if abs(frame.half_mm[0] - hx) > 5.0 or abs(frame.half_mm[1] - hy) > 5.0:
        log('경고: 상자 크기가 학습 값과 5mm 넘게 다르다. 벽 근처 밀기가 벽에 닿을 수 있다')
    runner = PushRunner(robot, points, PushPolicy(model_path, cfg, frame), log=log)
    return PickWithPush(picker, runner, points, log=log)


class PickWithPush:
    """LetterPick 을 감싸서 NEED_PUSH 면 밀고 다시 집는다. letter_arrange.arrange 에 picker 로 그대로 넣을 수 있다."""

    def __init__(self, picker, runner, points, log=print):
        self.picker = picker
        self.runner = runner
        self.log = log
        self.max_pushes = int(points.get('PUSH_MAX', 3))
        self.corner_tries = int(points.get('PUSH_CORNER_TRIES', 2))
        self.history = []          # [(대상 글자, PushPlan)] 시험·로그용

    @property
    def carry_pose(self):
        return self.picker.carry_pose

    def _choose_target(self, cands, needed, last):
        """밀 대상: 직전 대상과 같은 큐브(같은 글자, STICKY_MM 안)를 계속 민다. 처음이면 정책 계획이 가장 좋은 것."""
        need = Counter(needed)
        blocked = [i for i, c in enumerate(cands) if need.get(c.label, 0) > 0 and c.kind == BLOCKED]
        if last is not None:
            same = [i for i in blocked if cands[i].label == last[0]
                    and math.hypot(cands[i].x - last[1], cands[i].y - last[2]) < STICKY_MM]
            if same:
                return same[0], True
        return blocked, False

    def pick(self, needed):
        """집기 1개. 밀기는 이 호출 안에서 모두 합쳐 최대 PUSH_MAX 번 (시뮬의 한 판과 같음)."""
        pushes = corner = 0
        last = None
        while True:
            res = self.picker.pick(needed)
            if res.status != NEED_PUSH:
                return res
            if pushes >= self.max_pushes:
                self.log(f'밀기: {pushes}번 밀어도 집을 큐브가 안 생김 → 사람 호출')
                return PickResult(NEED_HUMAN)
            cands = self.picker.last_cands
            cubes = cubes_from_candidates(cands)
            sel, sticky = self._choose_target(cands, needed, last)
            if not sticky:                # 새 대상: 막힌 후보마다 계획해 보고 (열림 예측, 모서리 아님, 확률) 순으로
                corner = 0
                plans = [(i, self.runner.plan(cubes, i, pushes, self.picker.scan_rz)) for i in sel]
                plans = [(i, p) for i, p in plans if p is not None]
                if not plans:
                    self.log('밀기: 안전한 후보가 없음 → 사람 호출')
                    return PickResult(NEED_HUMAN)
                target, plan = max(plans, key=lambda ip: (ip[1].opens, not ip[1].target_in_corner, ip[1].prob))
            else:
                target = sel
                plan = self.runner.plan(cubes, target, pushes, self.picker.scan_rz)
                if plan is None:
                    self.log('밀기: 안전한 후보가 없음 → 사람 호출')
                    return PickResult(NEED_HUMAN)
            c = cands[target]
            # 모서리 규칙 (시뮬과 같음): 밀고 난 뒤 대상이 모서리에 낀 횟수를 연속으로 센다
            corner = corner + 1 if (plan.target_in_corner and pushes > 0) else 0
            if corner > self.corner_tries:
                self.log(f'밀기: {c.label} 가 모서리에 낀 채 {self.corner_tries}번 더 밀어도 그대로 → 사람 호출')
                return PickResult(NEED_HUMAN)
            self.log(f'밀기 {pushes + 1}/{self.max_pushes}: 대상 {c.label} ({c.x:.1f}, {c.y:.1f}), 후보 {plan.index} '
                     f'({plan.kind}), ({plan.pushed[0]:.1f}, {plan.pushed[1]:.1f}) 큐브를 {plan.theta_deg:.0f}° 로 '
                     f'{plan.dist_mm:.0f}mm, 손목 {plan.rz:.1f}°, 열림 예측 {plan.opens}, 확률 {plan.prob:.2f} '
                     f'(안전한 후보 {plan.valid_count}개)' + (', 대상이 모서리에 있음' if plan.target_in_corner else ''))
            self.history.append((c.label, plan))
            self.runner.execute(plan)
            pushes += 1
            last = (c.label, c.x, c.y)
