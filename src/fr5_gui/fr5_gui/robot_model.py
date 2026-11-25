# FR5 모델 읽기와 관절 위치 계산 (권오민). numpy 만 쓰고 화면과는 무관하다.
#
# fairino_description 패키지의 fairino5_v6.urdf 와 STL 을 읽어
# 관절 각도 6개 → 링크 7개의 자세(4x4, base 기준, mm)를 계산한다.
# GUI 의 3D 화면이 이 결과로 로봇을 그린다.
#
# 주의: 아래 두 가지는 실물 로봇에서 한 번 확인해야 한다.
#   1. FLANGE_Z (wrist3 원점에서 플랜지 면까지 거리). URDF 에 없어 100 mm 로 가정했다.
#   2. URDF 의 base_link 좌표계가 로봇 base(0) 좌표계와 같은 방향인지.
#   확인 방법: 같은 순간의 관절 각도와 GetActualTCPPose() 를 받아 tcp() 결과와 비교한다.
import os
import xml.etree.ElementTree as ET

import numpy as np

URDF_NAME = 'fairino5_v6.urdf'
FLANGE_Z = 100.0
M_TO_MM = 1000.0


# fairino_description 의 share 폴더를 찾는다. 없으면 None.
def find_description():
    try:
        from ament_index_python.packages import get_package_share_directory
        return get_package_share_directory('fairino_description')
    except Exception:
        pass
    fallback = os.path.expanduser(
        '~/fairino_course/ros2_ws/install/fairino_description/share/fairino_description')
    return fallback if os.path.isdir(fallback) else None


# URDF 의 xyz [m], rpy [rad] → 4x4 행렬 [mm]. 회전은 Rz(yaw)·Ry(pitch)·Rx(roll).
def _origin_matrix(xyz, rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    T = np.eye(4)
    T[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]]
    T[:3, 3] = np.asarray(xyz) * M_TO_MM
    return T


# z축 둘레로 deg 만큼 도는 4x4 행렬. FR5 의 관절 축은 모두 자기 좌표계의 z 다.
def _rot_z(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


# 바이너리 STL → 삼각형 배열 (N, 3, 3) [mm].
def _read_stl(path):
    with open(path, 'rb') as f:
        f.seek(80)
        n = int(np.frombuffer(f.read(4), dtype='<u4')[0])
        rec = np.dtype([('normal', '<f4', 3), ('tri', '<f4', (3, 3)), ('attr', '<u2')])
        data = np.frombuffer(f.read(n * rec.itemsize), dtype=rec)
    return data['tri'].astype(float) * M_TO_MM


class RobotModel:
    # desc_dir: fairino_description 의 share 폴더 (find_description() 결과).
    def __init__(self, desc_dir):
        self.desc_dir = desc_dir
        root = ET.parse(os.path.join(desc_dir, 'urdf', URDF_NAME)).getroot()
        self.links = ['base_link']
        self._joint_origins = []
        joints = {j.find('parent').get('link'): j for j in root.findall('joint')}
        while self.links[-1] in joints:
            j = joints[self.links[-1]]
            axis = [float(v) for v in j.find('axis').get('xyz').split()]
            if axis != [0.0, 0.0, 1.0]:
                raise ValueError(f"{j.get('name')}: 관절 축이 z 가 아니다 ({axis})")
            o = j.find('origin')
            self._joint_origins.append(_origin_matrix(
                [float(v) for v in o.get('xyz').split()],
                [float(v) for v in o.get('rpy').split()]))
            self.links.append(j.find('child').get('link'))
        self._mesh_files = {}
        for link in root.findall('link'):
            mesh = link.find('visual/geometry/mesh')
            if mesh is not None:
                rel = mesh.get('filename').replace('package://fairino_description/', '')
                self._mesh_files[link.get('name')] = os.path.join(desc_dir, rel)
        self._meshes = {}

    # 관절 각도 [deg] 6개 → 링크 7개의 자세 목록 (4x4, base 기준, mm). 순서는 self.links 와 같다.
    def link_transforms(self, joints_deg):
        T = np.eye(4)
        out = [T]
        for origin, q in zip(self._joint_origins, joints_deg):
            T = T @ origin @ _rot_z(q)
            out.append(T)
        return out

    # 플랜지 면의 자세 (4x4, base 기준, mm).
    def flange(self, joints_deg):
        T = self.link_transforms(joints_deg)[-1].copy()
        T[:3, 3] += T[:3, 2] * FLANGE_Z
        return T

    # TCP 자세. tool_z 는 플랜지에서 손가락 끝까지 거리 [mm] (공구 1번은 160).
    def tcp(self, joints_deg, tool_z=160.0):
        T = self.flange(joints_deg)
        T[:3, 3] += T[:3, 2] * tool_z
        return T

    # 링크의 삼각형 배열 (N, 3, 3) [mm], 링크 자기 좌표계 기준. 한 번 읽으면 기억해 둔다.
    def mesh(self, link):
        if link not in self._meshes:
            self._meshes[link] = _read_stl(self._mesh_files[link])
        return self._meshes[link]
