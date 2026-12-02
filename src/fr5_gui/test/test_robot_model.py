# robot_model 시험.  실행: python3 -m pytest src/fr5_gui/test/test_robot_model.py
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fr5_gui.robot_model import RobotModel, find_description      # noqa: E402

DESC = find_description()
pytestmark = pytest.mark.skipif(DESC is None, reason='fairino_description 패키지가 없다')


@pytest.fixture(scope='module')
def model():
    return RobotModel(DESC)


def origins(model, joints):
    return {name: T[:3, 3] for name, T in zip(model.links, model.link_transforms(joints))}


def test_has_seven_links_in_chain_order(model):
    assert model.links == ['base_link', 'shoulder_link', 'upperarm_link', 'forearm_link',
                           'wrist1_link', 'wrist2_link', 'wrist3_link']


# 관절이 모두 0 이면 팔이 base -x 방향으로 누운 자세다. URDF 치수를 손으로 더한 값과 비교한다.
def test_link_origins_at_zero_pose(model):
    o = origins(model, [0, 0, 0, 0, 0, 0])
    assert np.allclose(o['base_link'], [0, 0, 0])
    assert np.allclose(o['upperarm_link'], [0, 0, 152], atol=0.1)
    assert np.allclose(o['forearm_link'], [-425, 0, 152], atol=0.1)
    assert np.allclose(o['wrist1_link'], [-820.01, 0, 152], atol=0.1)
    assert np.allclose(o['wrist2_link'], [-820.01, -102.1, 152], atol=0.1)
    assert np.allclose(o['wrist3_link'], [-820.01, -102.1, 50], atol=0.1)


def test_j1_turns_whole_arm_about_base_z(model):
    o = origins(model, [90, 0, 0, 0, 0, 0])
    assert np.allclose(o['forearm_link'], [0, -425, 152], atol=0.1)


def test_j2_lifts_the_arm(model):
    # j2 = -90 이면 위팔이 수직으로 선다.
    o = origins(model, [0, -90, 0, 0, 0, 0])
    assert np.allclose(o['forearm_link'], [0, 0, 152 + 425], atol=0.1)


def test_tcp_is_tool_length_past_flange(model):
    joints = [30, -80, 70, -80, -90, 10]
    flange = model.flange(joints)
    tcp = model.tcp(joints, tool_z=160.0)
    assert np.allclose(tcp[:3, 3], flange[:3, 3] + flange[:3, 2] * 160.0)
    assert np.allclose(tcp[:3, :3], flange[:3, :3])


def test_meshes_load_in_mm(model):
    for name in model.links:
        tri = model.mesh(name)
        assert tri.ndim == 3 and tri.shape[1:] == (3, 3)
        assert len(tri) > 100
        assert 50 < np.abs(tri).max() < 1000        # m 가 아니라 mm
