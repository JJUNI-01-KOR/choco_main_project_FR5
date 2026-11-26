# push_policy 시험: 상자 좌표 변환, 밀기 손목 각도, 관측이 시뮬과 같은지, 밀고 다시 집는 흐름 (로봇은 dry_run).
# 실행: python3 -m pytest src/fr5_task/test/test_push_policy.py   (torch 필요)
# 실제 모델 시험은 models/push_policy.pt 가 있을 때만 돈다 (GitHub Release 에서 받음).
import json
import math
import os
import sys

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('yaml')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'fr5_vision'))
from fr5_task.letter_pick import NEED_PUSH, OK, PickResult                           # noqa: E402
from fr5_task.letter_pose import finger_axis_deg                                    # noqa: E402
from fr5_task.letter_select import Candidate                                        # noqa: E402
from fr5_task.points import Points                                                  # noqa: E402
from fr5_task.push_policy import (NEED_HUMAN, CandidatePolicy, PickWithPush,         # noqa: E402
                                  PushPolicy, PushRunner, TrayFrame, frame_from_corner_cubes,
                                  frame_from_points, load_geom_cfg, push_rz)
from fr5_task.robot_io import RobotIO                                               # noqa: E402

FIXTURE = os.path.join(HERE, 'data', 'push_geom_fixture.json')
POINTS = os.path.join(HERE, '..', 'config', 'points.yaml')
MODEL = os.path.join(HERE, '..', '..', '..', 'models', 'push_policy.pt')
REAL_CORNERS = [[331.6, -681.2], [56.7, -684.1], [329.1, -415.9], [63.0, -414.4]]


@pytest.fixture(scope='module')
def fx():
    with open(FIXTURE) as f:
        return json.load(f)


def random_net(seed=0):
    torch.manual_seed(seed)
    return CandidatePolicy().eval()


# ---------------------------------------------------------------- 상자 좌표
def test_frame_from_real_corner_cubes():
    f = frame_from_corner_cubes(REAL_CORNERS)
    assert f.cx == pytest.approx(195.1, abs=0.1) and f.cy == pytest.approx(-548.9, abs=0.1)
    assert abs(f.rot_deg) < 1.0
    # 큐브 중심 범위 + 큐브 한 변 = 안쪽 크기. 학습 상자(300)와 5mm 안
    assert abs(f.half_mm[0] - 150.0) < 5.0 and abs(f.half_mm[1] - 150.0) < 5.0


def test_frame_recovers_rotation_and_round_trip():
    rot, c, h = 10.0, (100.0, -500.0), 137.5
    r = math.radians(rot)
    local = [(-h, -h), (h, -h), (-h, h), (h, h)]
    corners = [(c[0] + math.cos(r) * x - math.sin(r) * y, c[1] + math.sin(r) * x + math.cos(r) * y) for x, y in local]
    f = frame_from_corner_cubes(corners)
    assert f.rot_deg == pytest.approx(rot, abs=1e-6)
    assert f.half_mm[0] == pytest.approx(150.0) and f.fit_err_mm < 1e-6
    for p in [(0.0, 0.0), (120.0, -640.0), (300.0, -420.0)]:
        assert f.to_base(*f.to_tray(*p)) == pytest.approx(p)
    assert f.angle_to_base(f.angle_to_tray(33.0)) == pytest.approx(33.0)


def test_frame_from_points_uses_corner_cubes():
    pts = Points(POINTS)                     # 측정값은 다시 잴 때마다 바뀐다 (tools/calib/measure_box1_corners.py)
    f, want = frame_from_points(pts), frame_from_corner_cubes(pts['BOX1_CORNER_CUBES'])
    assert (f.cx, f.cy, f.rot_deg) == pytest.approx((want.cx, want.cy, want.rot_deg))


# ---------------------------------------------------------------- 손목 각도
@pytest.mark.parametrize('theta', [0.0, 30.0, 90.0, -135.0, 179.0])
@pytest.mark.parametrize('sign', [1.0, -1.0])
def test_push_rz_closes_fingers_across_push(theta, sign):
    ref = -178.85
    rz = push_rz(theta, 0.0, ref, sign, near_rz=ref)
    axis = finger_axis_deg(rz, 0.0, ref, sign)
    assert (axis - (theta + 90.0)) % 180.0 == pytest.approx(0.0, abs=1e-6) or \
        (axis - (theta + 90.0)) % 180.0 == pytest.approx(180.0, abs=1e-6)
    assert abs((rz - ref + 180.0) % 360.0 - 180.0) <= 90.0 + 1e-6     # rz 와 rz+180 중 지금 손목에 가까운 쪽
    assert -180.0 <= rz < 180.0                   # 컨트롤러가 쓰는 각도 범위


# ---------------------------------------------------------------- 관측
def base_cubes_from_fixture(fx, e, frame):
    xy, yaw = fx['obs_xy'][e], fx['obs_yaw'][e]
    return [(*frame.to_base(p[0], p[1]), frame.angle_to_base(a)) for p, a in zip(xy, yaw)]


def test_observation_through_frame_matches_simulation(fx):
    """로봇 좌표(mm, deg)로 바꿨다가 되돌려도 시뮬 관측과 같다 (변환·순서·패딩이 맞음)."""
    frame = TrayFrame(195.1, -548.9, 0.0)
    pol = PushPolicy(None, fx['geom_cfg'], frame, net=random_net())
    for e in range(len(fx['obs_xy'])):
        cubes = base_cubes_from_fixture(fx, e, frame)
        # 대상(0번)을 목록 가운데에 두어도 같은 관측이어야 한다
        cubes = cubes[5:] + cubes[:5]
        target = len(cubes) - 5
        xy, yaw = pol.tensors(cubes, target)
        obs = pol.geom.observe(xy, yaw, torch.tensor([fx['push_count'][e]]))
        exp = torch.tensor(fx['expected_obs'][e])
        assert torch.allclose(obs[0], exp, atol=1e-4), f'배치 {e}: 최대 차이 {(obs[0] - exp).abs().max():.2e}'


def test_plan_picks_highest_scoring_valid_candidate(fx):
    frame = TrayFrame(195.1, -548.9, 0.0)
    pol = PushPolicy(None, fx['geom_cfg'], frame, net=random_net(1))
    cubes = base_cubes_from_fixture(fx, 0, frame)
    plan = pol.plan(cubes, 0, 0, ref_rz=-178.85)
    assert plan is not None and fx['expected_valid'][0][plan.index]
    assert math.hypot(plan.end[0] - plan.start[0], plan.end[1] - plan.start[1]) == pytest.approx(plan.dist_mm, abs=1e-3)
    assert 0.0 < plan.prob <= 1.0 and plan.valid_count == sum(fx['expected_valid'][0])
    # 시작점과 끝점이 상자 안
    for p in (plan.start, plan.end):
        assert abs(p[0] - frame.cx) < 150.0 and abs(p[1] - frame.cy) < 150.0


def test_few_cubes_are_padded():
    cfg = load_geom_cfg(os.path.join(HERE, '..', 'config', 'push_geom.yaml'))
    frame = TrayFrame(0.0, 0.0, 0.0)
    pol = PushPolicy(None, cfg, frame, net=random_net())
    # 대상 하나를 세 큐브가 둘러싸 두 축이 막힘
    cubes = [(0.0, 0.0, 0.0), (26.0, 0.0, 0.0), (-26.0, 0.0, 0.0), (0.0, 26.0, 0.0), (0.0, -26.0, 0.0)]
    xy, yaw = pol.tensors(cubes, 0)
    assert xy.shape == (1, 19, 2)
    obs = pol.geom.observe(xy, yaw, torch.tensor([0]))
    assert obs.shape == (1, 51 + 220 * 12)
    assert pol.plan(cubes, 0, 0) is not None


@pytest.mark.skipif(not os.path.exists(MODEL), reason='models/push_policy.pt 없음 (Release 에서 받기)')
def test_real_model_loads_and_plans(fx):
    frame = TrayFrame(195.1, -548.9, 0.0)
    pol = PushPolicy(MODEL, fx['geom_cfg'], frame)
    for e in range(len(fx['obs_xy'])):
        plan = pol.plan(base_cubes_from_fixture(fx, e, frame), 0, 0)
        assert plan is not None and fx['expected_valid'][e][plan.index]


# ---------------------------------------------------------------- 밀고 다시 집기 (dry_run)
class FakePicker:
    """LetterPick 대신: 정해 둔 결과를 차례로 돌려준다. NEED_PUSH 면 막힌 장면을 last_cands 에 둔다."""

    def __init__(self, results, cands):
        self.results = list(results)
        self.cands = cands
        self.last_cands = None
        self.scan_rz = -178.85
        self.carry_pose = None
        self.calls = 0

    def pick(self, needed):
        self.calls += 1
        res = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        self.last_cands = self.cands
        return res


def blocked_scene(frame):
    pts = [(0.0, 0.0, 'R'), (26.0, 0.0, 'A'), (-26.0, 0.0, 'B'), (0.0, 26.0, 'U'), (0.0, -26.0, 'P')]
    out = []
    for x, y, label in pts:
        bx, by = frame.to_base(x / 1000.0, y / 1000.0)
        blocked = label == 'R'
        out.append(Candidate(label, bx, by, not blocked, not blocked, ref={'yaw_base': 0.0, 'up_base': 0.0}))
    return out


def make_runner(lines):
    pts = Points(POINTS)
    robot = RobotIO(pts, dry_run=True, log=lines.append)
    frame = frame_from_points(pts)
    cfg = load_geom_cfg(os.path.join(HERE, '..', 'config', 'push_geom.yaml'))
    runner = PushRunner(robot, pts, PushPolicy(None, cfg, frame, net=random_net()), log=lines.append)
    return pts, frame, runner


def test_push_then_pick_ok():
    lines = []
    pts, frame, runner = make_runner(lines)
    picker = FakePicker([PickResult(NEED_PUSH), PickResult(OK, 'R')], blocked_scene(frame))
    res = PickWithPush(picker, runner, pts, log=lines.append).pick({'R': 1})
    assert res.status == OK and picker.calls == 2
    moves = [ln for ln in lines if 'MoveL' in ln or '밀기' in ln]
    assert any('밀기 높이로 내려감' in ln for ln in moves)
    # 밀 때 높이 = PUSH_Z
    down = next(ln for ln in lines if '밀기 높이로 내려감' in ln)
    assert f'{float(pts["PUSH_Z"]):.1f}' in down


def test_gives_up_after_max_pushes():
    lines = []
    pts, frame, runner = make_runner(lines)
    picker = FakePicker([PickResult(NEED_PUSH)], blocked_scene(frame))
    pp = PickWithPush(picker, runner, pts, log=lines.append)
    res = pp.pick({'R': 1})
    assert res.status == NEED_HUMAN
    assert len(pp.history) == int(pts['PUSH_MAX'])
    assert picker.calls == int(pts['PUSH_MAX']) + 1


def test_other_results_pass_through():
    lines = []
    pts, frame, runner = make_runner(lines)
    picker = FakePicker([PickResult('NOT_FOUND')], blocked_scene(frame))
    assert PickWithPush(picker, runner, pts, log=lines.append).pick({'R': 1}).status == 'NOT_FOUND'
