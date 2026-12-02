# 3D 로봇 화면 (권오민). 관절 각도를 받아 FR5 외형을 그리고, 큐브를 같이 그린다.
#
# 로봇 외형은 robot_model.RobotModel 이 fairino_description 의 STL 을 읽어 준다.
# 그리퍼와 손가락은 gripper_model 이 실측 치수로 만든 모양을 플랜지에 붙여 그린다.
# 테이블, 상자, 판, 컨베이어는 scene_layout 의 배치도 치수대로 선으로 된 상자로 그린다.
# 큐브는 25 mm 상자로 그린다. 글자 큐브는 윗면에 글자를 그려 어느 쪽이 글자 위인지 보이게 하고,
# 색 큐브는 그 색으로 칠한다. 어디에 무엇을 그릴지는 밖(gui_node, cube_tracker)에서 정한다.
# 물체 이름(상자 1, 판 2 ...)은 물체 위가 아니라 테두리 바깥에 쓴다. 자리는 scene_layout.label_pos 가 정한다.
#
# 마우스: 왼쪽 끌기 = 회전, 휠 = 확대, 가운데 끌기 = 이동.
import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QVector3D

from fr5_gui.gripper_model import DEFAULT_PCT, finger_parts, finger_shift, fixed_parts
from fr5_gui.robot_model import RobotModel, find_description
from fr5_gui.scene_layout import OBJECTS, TABLE_Z, TABLES, label_pos

BG = '#1b1c1f'
LINK_COLORS = [(0.55, 0.57, 0.62, 1.0)] + [(1.0, 1.0, 1.0, 1.0)] * 6    # 받침만 어둡게. 음영이 들어가 실제로는 회색으로 보인다
TCP_COLOR = (1.0, 0.55, 0.15, 1.0)
TOOL_Z = 160.0              # 플랜지에서 손가락 끝까지 (공구 1번)
CUBE = 25.0
GLYPH_PX = 96               # 글자 큐브 윗면 그림의 한 변 [px]
GLYPH_COLOR = '#1b1c1f'
# 한 변 1 짜리 정육면체 (중심이 원점): 꼭짓점 8개, 삼각형 12개, 삼각형마다의 밝기 (윗면이 가장 밝다).
# 음영 대신 면마다 밝기를 달리해 입체로 보이게 한다.
_CUBE_V = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
_CUBE_F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                    [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
_CUBE_SHADE = [0.55, 0.55, 0.85, 0.85, 0.7, 0.7, 0.7, 0.7, 0.6, 0.6, 1.0, 1.0]
TABLE_COLOR = (120, 124, 132, 110)
OBJECT_COLORS = {'판': (115, 190, 140, 255), '상자': (165, 170, 180, 255), '컨베이어': (160, 205, 80, 255)}


# 글자 하나를 그린 그림 (RGBA). GLImageItem 은 data[x, y] 로 읽으므로 그림의 아래쪽이 y = 0 이 되게 뒤집어 둔다.
# 그래서 큐브의 +Y 쪽이 글자의 위가 된다.
def glyph_image(text, px=GLYPH_PX):
    img = QImage(px, px, QImage.Format_RGBA8888)
    img.fill(QColor(0, 0, 0, 0))
    painter = QPainter(img)
    painter.setPen(QColor(GLYPH_COLOR))
    painter.setFont(QFont('Sans', int(px * 0.6), QFont.Black))
    painter.drawText(img.rect(), Qt.AlignCenter, text)
    painter.end()
    buf = img.bits()
    buf.setsize(px * px * 4)
    arr = np.frombuffer(buf, np.uint8).reshape(px, px, 4).copy()
    return np.ascontiguousarray(arr[::-1].transpose(1, 0, 2))


# 물체 이름표. GLTextItem 은 글자를 항상 점에서 오른쪽으로 쓴다. centered 가 True 면 그 점이 글자의 가로 가운데가 되게 쓴다.
# 화면에 그릴 때 글자 너비의 절반만큼 왼쪽에서 시작하게 할 뿐이라, 화면을 돌려도 글자는 가로로 읽힌다.
class NameText(gl.GLTextItem):
    def __init__(self, centered, **kwds):
        super().__init__(**kwds)
        self._centered = centered

    def paint(self):
        if not self._centered:
            return super().paint()
        text, self.text = self.text, ''         # 부모가 그리지 않게 비워 두고 직접 그린다
        try:
            from OpenGL.GL import GL_MODELVIEW_MATRIX, GL_PROJECTION_MATRIX, glGetDoublev
            self.setupGLState()
            view = self.view()
            at = self._GLTextItem__project(self.pos, glGetDoublev(GL_MODELVIEW_MATRIX),
                                           glGetDoublev(GL_PROJECTION_MATRIX), [0, 0, view.width(), view.height()])
            at.setY(view.height() - at.y())
            at.setX(at.x() - QFontMetricsF(self.font).horizontalAdvance(text) / 2)
            painter = QPainter(view)
            painter.setPen(self.color)
            painter.setFont(self.font)
            painter.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
            painter.drawText(at, text)
            painter.end()
        finally:
            self.text = text


class RobotView(gl.GLViewWidget):
    # pts: 쓰지 않는다 (전에는 티칭 점을 노란 점으로 찍었다. 12/02 에 없앰). 부르는 쪽을 그대로 두려고 남겼다.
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
        self._tcp = gl.GLScatterPlotItem(size=12, color=TCP_COLOR)
        self.addItem(self._tcp)
        self._cubes = {}            # 큐브 id → 그 큐브를 그리는 항목들
        self._glyphs = {}           # 글자 → 윗면 그림 (한 번 그리면 기억해 둔다)

        for _, x0, x1, y0, y1 in TABLES:
            self._add_box((x0, y0, TABLE_Z - 2), (x1 - x0, y1 - y0, 2), TABLE_COLOR)
        for label, x0, x1, y0, y1, height in OBJECTS:
            color = next(c for key, c in OBJECT_COLORS.items() if label.startswith(key))
            self._add_box((x0, y0, TABLE_Z), (x1 - x0, y1 - y0, height), color)
            pos, centered = label_pos(label)
            short = label.split(' (')[0]        # 화면에는 괄호 앞까지만 쓴다: '상자 1 (글자)' → '상자 1'
            self.addItem(NameText(centered, pos=pos, text=short, color=(225, 225, 225, 255), font=QFont('Sans', 11)))
        self.set_joints([0, -90, 90, -90, -90, 0])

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

    # 관절 각도 [deg] 6개로 로봇 그림을 고친다.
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
        self._tcp.setData(pos=np.array([self.tcp_matrix()[:3, 3]]))

    # 지금 그려진 로봇의 손끝 자세 (4x4, base 좌표 mm).
    def tcp_matrix(self):
        return self.model.tcp(self._joints, TOOL_Z)

    # 그리퍼 벌림을 바꾼다. pct: 0 = 닫힘, 100 = 44 mm 열림. 값을 받지 못하면 부르지 않아도 된다 (70 % 로 그려 둔다).
    def set_gripper(self, pct):
        if pct != self._grip_pct:
            self._grip_pct = pct
            self.set_joints(self._joints)

    # 큐브를 그린다. cubes: [(id, 글, 색 '#rrggbb', 글자 큐브인지, 자세 4x4)], base 좌표 mm.
    #   글자 큐브면 글을 윗면에 그린다. 색 큐브는 색으로만 구분하고 글은 띄우지 않는다 (12/02: 색 이름이 서로 겹쳐서 없앰).
    # 목록에 없는 id 의 큐브는 지우고, 있던 큐브는 자리만 옮긴다.
    def set_cubes(self, cubes):
        alive = set()
        for cid, text, color, is_letter, T in cubes:
            alive.add(cid)
            look = (text, color, is_letter)
            parts = self._cubes.get(cid)
            if parts is None or parts['look'] != look:
                self._drop_cube(cid)
                parts = self._cubes[cid] = self._make_cube(text, color, is_letter)
                parts['look'] = look
            parts['mesh'].setTransform(pg.Transform3D(T))
            if parts['face'] is not None:
                parts['face'].setTransform(pg.Transform3D(T @ parts['face_local']))
        for cid in [c for c in self._cubes if c not in alive]:
            self._drop_cube(cid)

    # 큐브 하나를 그릴 항목들을 만들어 화면에 올린다.
    def _make_cube(self, text, color, is_letter):
        c = QColor(color)
        rgb = np.array([c.redF(), c.greenF(), c.blueF()])
        face_colors = np.array([[*(rgb * k), 1.0] for k in _CUBE_SHADE])
        mesh = gl.GLMeshItem(meshdata=gl.MeshData(vertexes=_CUBE_V * CUBE, faces=_CUBE_F, faceColors=face_colors),
                             smooth=False, shader=None, glOptions='opaque')
        self.addItem(mesh)
        parts = {'mesh': mesh, 'face': None}
        if is_letter and text:
            if text not in self._glyphs:
                self._glyphs[text] = glyph_image(text)
            k = CUBE / GLYPH_PX
            parts['face'] = gl.GLImageItem(self._glyphs[text], glOptions='translucent')
            parts['face_local'] = np.array([[k, 0, 0, -CUBE / 2], [0, k, 0, -CUBE / 2],
                                            [0, 0, 1, CUBE / 2 + 0.3], [0, 0, 0, 1]])   # 윗면에서 0.3 mm 띄운다
            self.addItem(parts['face'])
        return parts

    def _drop_cube(self, cid):
        parts = self._cubes.pop(cid, None)
        if parts is not None:
            for key in ('mesh', 'face'):
                if parts[key] is not None:
                    self.removeItem(parts[key])
