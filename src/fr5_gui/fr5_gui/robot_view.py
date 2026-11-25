# 3D 로봇 화면 (권오민). 관절 각도를 받아 FR5 외형과 손끝이 지나온 경로를 그린다.
#
# 로봇 외형은 robot_model.RobotModel 이 fairino_description 의 STL 을 읽어 준다.
# 그리퍼와 손가락은 gripper_model 이 실측 치수로 만든 모양을 플랜지에 붙여 그린다.
# 테이블, 상자, 판, 컨베이어는 scene_layout 의 배치도 치수대로 선으로 된 상자로 그린다.
# points.yaml 의 티칭 점은 노란 점으로 따로 찍는다. 점이 자기 물체 밖에 보이면 배치나 티칭값이 바뀐 것이다.
#
# 마우스: 왼쪽 끌기 = 회전, 휠 = 확대, 가운데 끌기 = 이동.
import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from PyQt5.QtGui import QFont, QVector3D

from fr5_gui.gripper_model import DEFAULT_PCT, finger_parts, finger_shift, fixed_parts
from fr5_gui.robot_model import RobotModel, find_description
from fr5_gui.scene_layout import OBJECTS, TABLE_Z, TABLES, taught_points

BG = '#1b1c1f'
LINK_COLORS = [(0.55, 0.57, 0.62, 1.0)] + [(1.0, 1.0, 1.0, 1.0)] * 6    # 받침만 어둡게. 음영이 들어가 실제로는 회색으로 보인다
TRAIL_COLOR = (0.25, 0.65, 1.0, 1.0)
TCP_COLOR = (1.0, 0.55, 0.15, 1.0)
TRAIL_STEP_MM = 2.0         # 손끝이 이만큼 움직였을 때만 경로에 점을 더한다
TRAIL_MAX = 4000            # 경로 점 수 상한. 넘으면 오래된 것부터 버린다
TOOL_Z = 160.0              # 플랜지에서 손가락 끝까지 (공구 1번)
CUBE = 25.0
TABLE_COLOR = (120, 124, 132, 110)
OBJECT_COLORS = {'판': (115, 190, 140, 255), '상자': (165, 170, 180, 255), '컨베이어': (160, 205, 80, 255)}
TAUGHT_COLOR = (1.0, 0.85, 0.2, 1.0)


class RobotView(gl.GLViewWidget):
    # pts: fr5_task.points.Points (없으면 티칭 점은 찍지 않는다).
    def __init__(self, pts=None, parent=None):
        super().__init__(parent)
        desc = find_description()
        if desc is None:
            raise RuntimeError('fairino_description 패키지를 찾을 수 없다')
        self.model = RobotModel(desc)
        self.setBackgroundColor(BG)
        self.opts['center'] = pg.Vector(-250, 0, 100)
        self.setCameraPosition(distance=2500, elevation=38, azimuth=20)

        grid = gl.GLGridItem()
        grid.setSize(2400, 2400)
        grid.setSpacing(100, 100)
        grid.translate(-200, 0, TABLE_Z - 3)
        grid.setColor((255, 255, 255, 40))
        self.addItem(grid)

        self._links = []
        for name, color in zip(self.model.links, LINK_COLORS):
            item = gl.GLMeshItem(meshdata=gl.MeshData(vertexes=self.model.mesh(name)),
                                 smooth=False, shader='shaded', color=color, glOptions='opaque')
            self.addItem(item)
            self._links.append(item)
        # 그리퍼: 움직이지 않는 부분과 손가락. 손가락은 side(-1 또는 +1) 를 같이 적어 두고 그릴 때 벌림만큼 옮긴다.
        self._grip_pct = DEFAULT_PCT
        self._grip_fixed = [self._add_mesh(tris, color) for tris, color in fixed_parts()]
        self._grip_fingers = [(self._add_mesh(tris, color), side) for tris, color, side in finger_parts()]
        self._trail = gl.GLLinePlotItem(width=2.5, color=TRAIL_COLOR, antialias=True)
        self._tcp = gl.GLScatterPlotItem(size=12, color=TCP_COLOR)
        self._cubes = gl.GLScatterPlotItem(size=CUBE, pxMode=False)
        for item in (self._trail, self._tcp, self._cubes):
            self.addItem(item)
        self._trail_pts = []

        for _, x0, x1, y0, y1 in TABLES:
            self._add_box((x0, y0, TABLE_Z - 2), (x1 - x0, y1 - y0, 2), TABLE_COLOR)
        for label, x0, x1, y0, y1, height in OBJECTS:
            color = next(c for key, c in OBJECT_COLORS.items() if label.startswith(key))
            self._add_box((x0, y0, TABLE_Z), (x1 - x0, y1 - y0, height), color)
            self.addItem(gl.GLTextItem(pos=((x0 + x1) / 2, (y0 + y1) / 2, TABLE_Z + height + 30),
                                       text=label, color=(225, 225, 225, 255), font=QFont('Sans', 11)))
        if pts is not None:
            taught = taught_points(pts)
            if taught:
                self.addItem(gl.GLScatterPlotItem(pos=np.array([xyz for _, xyz in taught], dtype=float),
                                                  size=9, color=TAUGHT_COLOR))
        self.set_joints([0, -90, 90, -90, -90, 0])
        self.clear_trail()          # 처음 세워 둔 자세는 경로에 넣지 않는다

    # 삼각형 배열 (N, 3, 3) 을 제 색 그대로의 면으로 그리고 그 항목을 돌려준다.
    # 음영을 넣으면 보는 방향에 따라 흰 손가락까지 검게 보여서, 그리퍼는 음영 없이 그린다.
    def _add_mesh(self, tris, color):
        item = gl.GLMeshItem(meshdata=gl.MeshData(vertexes=tris), smooth=False, shader=None,
                             color=color, glOptions='opaque')
        self.addItem(item)
        return item

    # 선으로 된 상자 하나를 그린다. corner 는 가장 작은 모서리 (x, y, z), size 는 (가로, 세로, 높이) [mm], color 는 0~255.
    def _add_box(self, corner, size, color):
        box = gl.GLBoxItem(size=QVector3D(*size), color=pg.mkColor(*color))
        box.translate(*corner)
        self.addItem(box)

    # 관절 각도 [deg] 6개로 로봇 그림을 고치고, 손끝이 움직였으면 경로에 더한다.
    def set_joints(self, joints_deg):
        for item, T in zip(self._links, self.model.link_transforms(joints_deg)):
            item.setTransform(pg.Transform3D(T))
        self._joints = list(joints_deg)
        flange = self.model.flange(joints_deg)
        for item in self._grip_fixed:
            item.setTransform(pg.Transform3D(flange))
        shift = finger_shift(self._grip_pct)
        for item, side in self._grip_fingers:
            moved = np.eye(4)
            moved[0, 3] = side * shift          # 손가락은 공구 X 방향으로 벌어진다
            item.setTransform(pg.Transform3D(flange @ moved))
        tcp = self.model.tcp(joints_deg, TOOL_Z)[:3, 3]
        self._tcp.setData(pos=np.array([tcp]))
        if not self._trail_pts or np.linalg.norm(tcp - self._trail_pts[-1]) >= TRAIL_STEP_MM:
            self._trail_pts.append(tcp)
            del self._trail_pts[:-TRAIL_MAX]
            if len(self._trail_pts) >= 2:
                self._trail.setData(pos=np.array(self._trail_pts))

    # 그리퍼 벌림을 바꾼다. pct: 0 = 닫힘, 100 = 44 mm 열림. 값을 받지 못하면 부르지 않아도 된다 (70 % 로 그려 둔다).
    def set_gripper(self, pct):
        if pct != self._grip_pct:
            self._grip_pct = pct
            self.set_joints(self._joints)

    # 지나온 경로를 지운다 (새 주문을 시작할 때).
    def clear_trail(self):
        self._trail_pts = []
        self._trail.setData(pos=np.zeros((2, 3)))

    # 놓여 있는 큐브를 점으로 그린다. cubes: [(x, y, z, (r, g, b))], base 좌표 mm. 지금은 쓰는 곳이 없다.
    def set_cubes(self, cubes):
        if not cubes:
            self._cubes.setData(pos=np.zeros((0, 3)))
            return
        self._cubes.setData(pos=np.array([c[:3] for c in cubes], dtype=float),
                            color=np.array([(*c[3], 1.0) for c in cubes], dtype=float))
