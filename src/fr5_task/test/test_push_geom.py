# push_geom 시험: 시뮬(Isaac Sim, GPU)에서 저장한 배치 4개로 실물 복사본(CPU)이 같은 관측·후보·규칙 점수를 내는지 본다.
# 실행: python3 -m pytest src/fr5_task/test/test_push_geom.py   (torch 필요: pip install torch)
# 데이터: test/data/push_geom_fixture.json (원본 저장소 scripts/tools/geom_snapshot.py --fixture 로 만듦)
import json
import math
import os
import sys

import pytest

torch = pytest.importorskip('torch')
yaml = pytest.importorskip('yaml')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from fr5_task.push_geom import GEOM_CFG_KEYS, StandaloneGeometry  # noqa: E402

FIXTURE = os.path.join(HERE, 'data', 'push_geom_fixture.json')
CONFIG = os.path.join(HERE, '..', 'config', 'push_geom.yaml')


@pytest.fixture(scope='module')
def fx():
    with open(FIXTURE) as f:
        return json.load(f)


@pytest.fixture(scope='module')
def geo_and_obs(fx):
    geo = StandaloneGeometry(fx['geom_cfg'], 'cpu')
    xy = torch.tensor(fx['obs_xy'])
    yaw = torch.tensor(fx['obs_yaw'])
    obs = geo.observe(xy, yaw, torch.tensor(fx['push_count']))
    return geo, obs


def test_config_yaml_matches_training_values(fx):
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)['push_geom']
    assert set(cfg) == set(GEOM_CFG_KEYS)
    for k in GEOM_CFG_KEYS:
        assert cfg[k] == fx['geom_cfg'][k], k


def test_observation_shape(fx, geo_and_obs):
    _, obs = geo_and_obs
    n = len(fx['obs_xy'])
    num_cand = obs.shape[1] - 51
    assert obs.shape == (n, 51 + 220 * 12) and num_cand == 220 * 12


def test_observation_matches_simulator(fx, geo_and_obs):
    _, obs = geo_and_obs
    exp = torch.tensor(fx['expected_obs'])
    assert (obs - exp).abs().max().item() < 1e-5


def test_safe_candidates_match_simulator(fx, geo_and_obs):
    geo, _ = geo_and_obs
    assert torch.equal(geo._cand['valid'], torch.tensor(fx['expected_valid']))


def test_rule_choice_matches_simulator(fx, geo_and_obs):
    geo, _ = geo_and_obs
    look = geo.demo_push_action(lookahead=True)
    valid = geo._cand['valid']
    exp = torch.tensor([[-math.inf if v is None else v for v in row] for row in fx['expected_look']])
    got_pick = look.masked_fill(~valid, -math.inf).argmax(-1)
    exp_pick = exp.masked_fill(~valid, -math.inf).argmax(-1)
    assert torch.equal(got_pick, exp_pick)
