"""fr5_task/config/points.yaml 읽기.

yaml은 섹션(common, mode1, mode2, gripper ...)으로 나뉘어 있지만,
코드에서는 섹션 구분 없이 이름 하나로 찾는다: pts['P_HOME'], pts['STACK_PITCH']
"""
import os

import yaml


class Points:
    def __init__(self, path=None):
        self.path = path or default_path()
        with open(self.path, encoding='utf-8') as f:
            raw = yaml.safe_load(f)
        self._flat = {}
        for section, values in raw.items():
            for name, value in (values or {}).items():
                if name in self._flat:
                    raise ValueError(f'points.yaml: {name} 이(가) 두 섹션에 있음')
                self._flat[name] = value

    def __getitem__(self, name):
        if name not in self._flat:
            raise KeyError(f'points.yaml에 {name} 이(가) 없음')
        value = self._flat[name]
        if value is None:
            raise KeyError(f'points.yaml의 {name} 값이 비어 있음 (아직 실측 전)')
        return value

    def get(self, name, default=None):
        value = self._flat.get(name)
        return default if value is None else value

    def joints(self, name):
        """관절값으로 저장한 점 → [j1..j6]"""
        point = self[name]
        if 'j' not in point:
            raise KeyError(f'{name} 은(는) 관절값(j)으로 저장된 점이 아님')
        return [float(v) for v in point['j']]

    def pose(self, name):
        """직교좌표로 저장한 점 → [x, y, z, rx, ry, rz] (복사본)"""
        point = self[name]
        if 'p' not in point:
            raise KeyError(f'{name} 은(는) 직교좌표(p)로 저장된 점이 아님')
        return [float(v) for v in point['p']]

    def user(self, name):
        return int(self[name].get('user', 0))

    def is_joint(self, name):
        return 'j' in self[name]


def default_path():
    """설치된 fr5_task의 config/points.yaml. 없으면 소스 트리에서 찾는다."""
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory('fr5_task'), 'config', 'points.yaml')
    except Exception:
        here = os.path.dirname(os.path.abspath(__file__))
        return os.path.normpath(os.path.join(here, '..', 'config', 'points.yaml'))
