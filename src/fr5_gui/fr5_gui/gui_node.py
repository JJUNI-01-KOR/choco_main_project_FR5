# FR5 관제 GUI (권오민). 주문 입력, 진행 상태, 3D 로봇 화면, 알림, 비상 정지.
#
#   ros2 run fr5_gui gui_node
#   ros2 run fr5_gui fake_task        # 로봇 없이 화면을 시험할 때 같이 띄운다
#
# 화면: 왼쪽 어두운 패널(주문, 진행 상태, 비상 정지) + 가운데 3D 로봇 화면 + 아래 알림 기록 표.
# 3D 화면: 로봇, 스캔된 큐브(상자 1 글자, 상자 2 색), 집어 옮기는 큐브.
#          큐브가 어디 있는지는 cube_tracker 가 정한다.
# 비상 정지: 누르면 /emergency_stop 에 true 를 보내고 버튼이 "해제" 로 바뀐다. "해제" 를 눌러 false 를 보내기 전에는
#           새 주문을 보낼 수 없다. false 를 받아 정지를 푸는 쪽(task_manager)은 팀과 맞춰야 한다.
# 정리하기: 다 만든 뒤 로봇이 P_END_WAIT 에서 기다리는 동안(WAIT_CLEAR)에만 눌린다 (12/02). /task/cleanup 을 보내면
#           받는 쪽이 탑 → 글자 순서로 회수하고 홈으로 간다. 전에는 5초 뒤 저절로 회수해 볼 시간이 없었다.
# 홈: "홈으로" 를 누르면 /task/home 을 보낸다 (12/02). 대기 중일 때만 눌린다. 받는 쪽이 P_HOME 으로 보낸다.
# 그리퍼 열기: /task/gripper_open 을 보낸다 (12/02). 비상 정지로 멈췄을 때 쥐고 있던 큐브를 놓게 한다. 홈과 같은 조건.
# 구조: ROS2 노드는 별도 스레드(RosWorker)에서 돌고, 콜백은 시그널만 보내거나 최신 값만 적어 둔다.
#       화면(MainWindow)은 GUI 스레드에서만 위젯을 고친다.
# 토픽: /task/command (보냄), /emergency_stop (보냄), /task/cleanup (보냄), /task/home (보냄), /task/gripper_open (보냄), /task/status (받음), /joint_states (받음).
#       /joint_states 는 설계서 4.2 에 아직 없다. 로봇 화면용으로 팀과 정해야 한다 (이름 j1~j6, 단위 rad).
# 큐브 표시용으로 받는 값 (없어도 GUI 는 돈다. 그때는 큐브가 보이지 않을 뿐이다. 팀과 정해야 한다):
#       /joint_states 의 name 'gripper' : 그리퍼 위치 [%] (0~100). 일곱 번째 값으로 싣는다
#       /task/scan   (std_msgs/String)  : 스캔 결과 JSON (형식은 cube_tracker.parse_scan)
#       /task/grip   (std_msgs/Bool)    : 로봇의 잡힘 판정 (robot_io.grip_ok 결과)
import math
import sys
import time

import rclpy
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QFrame, QGridLayout,
                             QHBoxLayout, QHeaderView, QLabel, QMainWindow, QProgressBar,
                             QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout,
                             QWidget)
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Empty, String

from fr5_interfaces.msg import TaskCommand, TaskStatus

from fr5_gui.cube_tracker import CubeTracker, parse_scan
from fr5_gui.scene_layout import SCAN_AREAS, object_rect

# 색 이름과 버튼 색 (배경, 글자)
COLORS = {
    'red': ('#d93025', 'white'), 'orange': ('#f57c00', 'white'), 'yellow': ('#fbc02d', 'black'),
    'green': ('#2e7d32', 'white'), 'blue': ('#1565c0', 'white'), 'purple': ('#7b3fb5', 'white'),
}
MAX_LAYERS = 3
MODE_BOTH = getattr(TaskCommand, 'MODE_BOTH', 3)    # 통합 주문. msg 에 추가되기 전에는 3 을 쓴다
STATUS_TIMEOUT = 2.0        # 이 시간 [초] 동안 /task/status 가 없으면 연결 끊김으로 본다
PUSH_STATES = ('M1_PUSH', 'M2_PUSH')    # 손가락을 닫고 큐브를 미는 상태
READY_STATES = ('IDLE',)    # 새 주문을 받을 수 있는 상태
LOG_MAX = 500               # 알림 기록 줄 수 상한
VIEW_PERIOD_MS = 40         # 로봇 화면을 고치는 주기 (초당 25회)
GRIP_OK_RANGE = (55.0, 60.0)    # 잡힘 성공 범위 [%]. points.yaml 을 읽으면 그 값을 쓴다
LETTER_CUBE_COLOR = '#f2f2f2'   # 글자 큐브
UNKNOWN_CUBE_COLOR = '#8a8f98'  # 스캔 없이 집힌 큐브 (벨트)

# 상태 이름(설계서 8.3) → 화면에 보일 말
STATE_TEXT = {
    'IDLE': '대기', 'WAIT_CLEAR': '완성. 정리하기를 기다리는 중', 'HOME': '홈으로 이동', 'ERROR': '오류', 'ESTOP': '비상 정지', 'RECOVER': '복구 중',
    'M1_SCAN': '글자 큐브 찾는 중', 'M1_PUSH': '글자 큐브 밀기', 'M1_PICK': '글자 큐브 집기',
    'M1_PLACE': '글자 놓기', 'M1_VERIFY': '글자 검증', 'M1_FIX': '글자 고치기',
    'M1_RETURN': '글자 회수',
    'M2_COUNT': '색 큐브 세는 중', 'M2_SCAN': '색 큐브 찾는 중', 'M2_PUSH': '색 큐브 밀기',
    'M2_PICK': '색 큐브 집기', 'M2_PLACE_CONV': '벨트에 올리기', 'M2_WAIT_END': '벨트에서 기다리는 중', 'M2_PICK_END': '벨트 끝 집기',
    'M2_STACK': '탑 쌓기', 'M2_VERIFY': '탑 검증', 'M2_RETURN': '탑 회수',
}
# 알림 구분 → 글자 색
KIND_COLOR = {'정보': '#b8bcc4', '상태': '#b8bcc4', '주문': '#6cb6ff', '경고': '#ffc857', '정지': '#ff6b6b'}

STYLE = """
QWidget { background: #2b2d31; color: #e4e6ea; font-size: 15px; }
QFrame#header { background: #1b1c1f; }
QLabel#appTitle { background: transparent; font-size: 17px; font-weight: bold; }
QLabel#panelTitle { background: #3a3d43; font-weight: bold; padding: 8px; }
QLabel#section { color: #9aa0aa; font-size: 13px; font-weight: bold; padding-top: 10px;
                 border-bottom: 1px solid #474a51; padding-bottom: 4px; }
QLabel#field { background: #3a3d43; padding: 6px 10px; border-radius: 3px; }
QLabel#viewTitle { background: #1b1c1f; color: #c9cdd4; padding: 7px 12px; font-weight: bold; }
QPushButton { background: #3a3d43; border: 1px solid #50545c; border-radius: 4px; padding: 8px; }
QPushButton:hover { background: #454950; }
QPushButton:disabled { color: #6f747d; background: #33353a; border-color: #3f4248; }
QPushButton#layer:checked { background: #2f6fbe; border-color: #6cb6ff; font-weight: bold; }
QPushButton#start { font-size: 18px; font-weight: bold; }
QPushButton#start:enabled { background: #2f6fbe; border-color: #6cb6ff; }
QPushButton#tidy { font-size: 18px; font-weight: bold; }
QPushButton#tidy:enabled { background: #b8860b; border-color: #ffd978; color: white; }
QPushButton#home { font-size: 17px; font-weight: bold; }
QPushButton#home:enabled { background: #3d5a45; border-color: #6fbf8a; }
QPushButton#open { font-size: 17px; font-weight: bold; }
QPushButton#open:enabled { background: #4a4f63; border-color: #8f9bd6; }
QPushButton#estop { background: #c62828; color: white; font-size: 26px; font-weight: bold;
                    border: 2px solid #ff8a80; border-radius: 6px; }
QPushButton#estop:pressed { background: #8e0000; }
QPushButton#estop[stopped="true"] { background: #e08a00; border-color: #ffd180; }
QPushButton#estop[stopped="true"]:pressed { background: #a86500; }
QPushButton#small { padding: 3px 10px; font-size: 13px; background: #2b2d31; }
QProgressBar { background: #3a3d43; border: none; border-radius: 3px; text-align: center; color: white; }
QProgressBar::chunk { background: #2f6fbe; border-radius: 3px; }
QTableWidget { background: #1f2023; gridline-color: #34363b; border: none; font-size: 14px; }
QHeaderView::section { background: #3a3d43; color: #c9cdd4; border: none; padding: 5px; font-weight: bold; }
QSplitter::handle { background: #1b1c1f; }
QStatusBar { background: #1b1c1f; color: #9aa0aa; font-size: 13px; }
"""


# 주문(색, 층 수) → (글자열, 탑 색 목록). 예: ('yellow', 2) → ('YELLOW2', ['yellow', 'yellow'])
# 팀의 order.py 가 올라오면 그것을 불러 쓰도록 바꾼다 (설계서 9.1).
def make_order(color, layers):
    if color not in COLORS:
        raise ValueError(f'모르는 색: {color}')
    if not 1 <= layers <= MAX_LAYERS:
        raise ValueError(f'층 수는 1~{MAX_LAYERS}: {layers}')
    return color.upper() + str(layers), [color] * layers


# ROS2 노드를 별도 스레드에서 돌린다. 콜백은 위젯을 건드리지 않는다.
# 상태는 시그널로 보내고, 자주 오는 관절 각도는 최신 값만 적어 두면 화면이 타이머로 가져간다.
class RosWorker(QThread):
    status = pyqtSignal(str, int, int, str)     # state, done, total, warning
    scan = pyqtSignal(str)                      # /task/scan 의 JSON 글
    grip = pyqtSignal(bool)                     # /task/grip 의 잡힘 판정

    def __init__(self):
        super().__init__()
        self.node = Node('gui_node')
        self.joints = None                      # 최신 관절 각도 [deg] 6개 (받기 전에는 None)
        self.joints_time = 0.0
        self.joints_seq = 0                     # 관절 각도를 받을 때마다 는다
        self.gripper = None                     # 최신 그리퍼 위치 [%] (실려 오지 않으면 None)
        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._cmd_pub = self.node.create_publisher(TaskCommand, '/task/command', reliable)
        self._estop_pub = self.node.create_publisher(Bool, '/emergency_stop', reliable)
        self._home_pub = self.node.create_publisher(Empty, '/task/home', reliable)
        self._cleanup_pub = self.node.create_publisher(Empty, '/task/cleanup', reliable)
        self._open_pub = self.node.create_publisher(Empty, '/task/gripper_open', reliable)
        self.node.create_subscription(TaskStatus, '/task/status', self._on_status, 10)
        self.node.create_subscription(JointState, '/joint_states', self._on_joints, 10)
        self.node.create_subscription(String, '/task/scan', lambda m: self.scan.emit(m.data), reliable)
        self.node.create_subscription(Bool, '/task/grip', lambda m: self.grip.emit(m.data), reliable)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)

    def _on_status(self, msg):
        self.status.emit(msg.state, msg.done, msg.total, msg.warning)

    def _on_joints(self, msg):
        if len(msg.position) >= 6:
            names = list(msg.name)
            if 'gripper' in names and names.index('gripper') < len(msg.position):
                self.gripper = float(msg.position[names.index('gripper')])
            self.joints = tuple(math.degrees(p) for p in msg.position[:6])
            self.joints_time = time.monotonic()
            self.joints_seq += 1

    def run(self):
        self._executor.spin()

    # 주문을 보낸다. 보낸 글자열을 돌려준다.
    def send_order(self, color, layers):
        letters, stack_colors = make_order(color, layers)
        msg = TaskCommand()
        msg.mode = MODE_BOTH
        msg.letters = letters
        msg.stack_colors = stack_colors
        self._cmd_pub.publish(msg)
        return letters

    # 정리하라고 보낸다. 받는 쪽(task_manager)은 다 만들고 기다리는 중(WAIT_CLEAR)일 때만 회수를 시작한다.
    def send_cleanup(self):
        self._cleanup_pub.publish(Empty())

    # 홈으로 가라고 보낸다. 받는 쪽(task_manager)은 대기 중일 때만 P_HOME 으로 간다.
    def send_home(self):
        self._home_pub.publish(Empty())

    # 그리퍼를 열라고 보낸다. 받는 쪽(task_manager)은 대기 중일 때만 연다.
    def send_gripper_open(self):
        self._open_pub.publish(Empty())

    # 비상 정지를 보낸다. on=False 면 해제.
    def send_estop(self, on=True):
        self._estop_pub.publish(Bool(data=on))

    # 창을 닫을 때 부른다. 순서: 스핀 중지 → 스레드 종료 대기 → 노드 정리.
    def stop(self):
        self._executor.shutdown()
        self.wait()
        self.node.destroy_node()


class MainWindow(QMainWindow):
    def __init__(self, ros):
        super().__init__()
        self.ros = ros
        self.color = None
        self.layers = None
        self.state = None
        self.stopped = False            # 비상 정지가 걸려 있는지. 해제를 누를 때만 풀린다
        self.last_status = 0.0          # 마지막으로 /task/status 를 받은 시각
        self.last_warning = ''
        self._shown_joints = None
        self.pts = None                 # points.yaml (읽지 못하면 None)
        self._joints_seq = 0            # 화면에 반영한 마지막 관절 각도, 큐브 상태
        self._cubes_version = -1
        self.setWindowTitle('FR5 픽앤플레이스')
        self.resize(1600, 900)
        self.setStyleSheet(STYLE)

        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_header())
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(2)
        body.addWidget(self._build_side_panel())
        body.addWidget(self._build_center(), 1)
        outer.addLayout(body, 1)
        self.statusBar().showMessage('')

        ok_range = self.pts.get('GRIP_OK_RANGE', GRIP_OK_RANGE) if self.pts is not None else GRIP_OK_RANGE
        self.tracker = CubeTracker(ok_range, {area: object_rect(obj) for area, (_, obj) in SCAN_AREAS.items()})
        self.ros.status.connect(self.on_status)
        self.ros.scan.connect(self.on_scan)
        self.ros.grip.connect(self.on_grip)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self._timer.start(300)
        self._view_timer = QTimer(self)
        self._view_timer.timeout.connect(self.update_view)
        self._view_timer.start(VIEW_PERIOD_MS)
        self.refresh()
        self.log('정보', 'GUI 시작. 상태 머신을 기다리는 중')

    # ------------------------------------------------------------------ 화면 만들기
    # 맨 위 줄: 프로그램 이름과 연결 표시.
    def _build_header(self):
        frame = QFrame()
        frame.setObjectName('header')
        frame.setFixedHeight(44)
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(14, 0, 14, 0)
        title = QLabel('FR5 픽앤플레이스')
        title.setObjectName('appTitle')
        layout.addWidget(title)
        layout.addStretch(1)
        self.link_label = QLabel()
        self.link_label.setStyleSheet('background: transparent;')
        layout.addWidget(self.link_label)
        return frame

    def _section(self, layout, text):
        label = QLabel('▾  ' + text)
        label.setObjectName('section')
        layout.addWidget(label)

    # "이름 [값]" 한 줄을 만들고 값 라벨을 돌려준다.
    def _field(self, layout, name):
        row = QHBoxLayout()
        row.addWidget(QLabel(name))
        value = QLabel('-')
        value.setObjectName('field')
        value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        value.setFixedWidth(170)
        row.addWidget(value)
        layout.addLayout(row)
        return value

    # 왼쪽 패널: 색, 층 수, 주문 내용, 초기화/시작, 진행 상태, 비상 정지.
    def _build_side_panel(self):
        frame = QFrame()
        frame.setFixedWidth(340)
        outer = QVBoxLayout(frame)
        outer.setContentsMargins(0, 0, 0, 0)
        title = QLabel('주문')
        title.setObjectName('panelTitle')
        title.setAlignment(Qt.AlignCenter)
        outer.addWidget(title)
        layout = QVBoxLayout()
        layout.setContentsMargins(14, 4, 14, 14)
        layout.setSpacing(8)
        outer.addLayout(layout, 1)

        self._section(layout, '색')
        grid = QGridLayout()
        grid.setSpacing(6)
        self.color_group = QButtonGroup(self)
        for i, (name, (bg, fg)) in enumerate(COLORS.items()):
            b = QPushButton(name.upper())
            b.setCheckable(True)
            b.setMinimumHeight(44)
            b.setStyleSheet(f'QPushButton {{ background: {bg}; color: {fg}; border: 2px solid {bg}; }}'
                            f' QPushButton:checked {{ border: 4px solid white; font-weight: bold; }}'
                            f' QPushButton:disabled:!checked {{ background: #44474d; color: #7d828b;'
                            f' border-color: #44474d; }}')
            b.clicked.connect(lambda _, n=name: self.pick_color(n))
            self.color_group.addButton(b)
            grid.addWidget(b, i // 2, i % 2)
        layout.addLayout(grid)

        self._section(layout, '층 수')
        line = QHBoxLayout()
        line.setSpacing(6)
        self.layer_group = QButtonGroup(self)
        for n in range(1, MAX_LAYERS + 1):
            b = QPushButton(str(n))
            b.setObjectName('layer')
            b.setCheckable(True)
            b.setMinimumHeight(44)
            b.clicked.connect(lambda _, v=n: self.pick_layers(v))
            self.layer_group.addButton(b)
            line.addWidget(b)
        layout.addLayout(line)

        self._section(layout, '주문 내용')
        self.color_value = self._field(layout, '색')
        self.layers_value = self._field(layout, '층 수')
        self.order_label = self._field(layout, '글자 나열')
        self.clear_button = QPushButton('✕   초기화')
        self.clear_button.clicked.connect(self.clear_order)
        layout.addWidget(self.clear_button)
        self.start_button = QPushButton('▶   시작')
        self.start_button.setObjectName('start')
        self.start_button.setMinimumHeight(54)
        self.start_button.clicked.connect(self.start)
        layout.addWidget(self.start_button)
        # 정리하기: 다 만든 뒤 로봇이 기다리는 동안(WAIT_CLEAR)에만 눌린다. 누르면 탑 → 글자 순서로 회수하고 홈으로 간다.
        self.tidy_button = QPushButton('↩   정리하기')
        self.tidy_button.setObjectName('tidy')
        self.tidy_button.setMinimumHeight(54)
        self.tidy_button.clicked.connect(self.tidy_up)
        layout.addWidget(self.tidy_button)
        self.start_hint = QLabel('')
        self.start_hint.setWordWrap(True)
        self.start_hint.setStyleSheet('color: #9aa0aa; font-size: 13px;')
        layout.addWidget(self.start_hint)

        self._section(layout, '진행 상태')
        self.state_label = QLabel('-')
        self.state_label.setStyleSheet('font-size: 22px; font-weight: bold;')
        self.state_label.setWordWrap(True)
        layout.addWidget(self.state_label)
        self.state_code = QLabel('')
        self.state_code.setStyleSheet('color: #9aa0aa; font-family: monospace; font-size: 13px;')
        layout.addWidget(self.state_code)
        self.progress = QProgressBar()
        self.progress.setMinimumHeight(24)
        self.progress.setFormat('%v / %m')
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.warning_label = QLabel('')
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet('background: #5c4a14; color: #ffd978; padding: 8px; '
                                         'border-radius: 4px;')
        self.warning_label.hide()
        layout.addWidget(self.warning_label)

        layout.addStretch(1)
        # 홈: 대기 중일 때만 눌린다 (작업 중이거나 비상 정지 중에는 꺼진다).
        self.home_button = QPushButton('⌂   홈으로')
        self.home_button.setObjectName('home')
        self.home_button.setMinimumHeight(50)
        self.home_button.clicked.connect(self.go_home)
        # 그리퍼 열기: 비상 정지로 멈췄을 때 쥐고 있던 큐브를 놓게 한다. 큐브를 손으로 받치고 누른다. 홈과 같은 조건에서만 눌린다.
        self.open_button = QPushButton('✋   그리퍼 열기')
        self.open_button.setObjectName('open')
        self.open_button.setMinimumHeight(50)
        self.open_button.clicked.connect(self.open_gripper)
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(self.home_button)
        row.addWidget(self.open_button)
        layout.addLayout(row)
        # 비상 정지: 어떤 상태에서도 눌리고 확인 창을 띄우지 않는다. 누른 뒤에는 "해제" 버튼이 된다.
        self.estop_button = QPushButton('비상 정지')
        self.estop_button.setObjectName('estop')
        self.estop_button.setMinimumHeight(92)
        self.estop_button.clicked.connect(self.estop)
        layout.addWidget(self.estop_button)
        return frame

    # 가운데: 위에 3D 로봇 화면, 아래에 알림 기록 표. 사이 경계를 끌어 크기를 바꿀 수 있다.
    def _build_center(self):
        split = QSplitter(Qt.Vertical)
        top = QWidget()
        top_layout = QVBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(0)
        bar = QFrame()
        bar.setObjectName('header')
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(0, 0, 8, 0)
        title = QLabel('로봇 화면')
        title.setObjectName('viewTitle')
        bar_layout.addWidget(title)
        hint = QLabel('왼쪽 끌기: 회전   휠: 확대   가운데 끌기: 이동')
        hint.setStyleSheet('background: transparent; color: #7d828b; font-size: 13px;')
        bar_layout.addWidget(hint)
        bar_layout.addStretch(1)
        top_layout.addWidget(bar)
        self.view = self._make_view()
        top_layout.addWidget(self.view, 1)
        split.addWidget(top)

        self.log_table = QTableWidget(0, 3)
        self.log_table.setHorizontalHeaderLabels(['시각', '구분', '내용'])
        self.log_table.verticalHeader().hide()
        self.log_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.log_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.log_table.setColumnWidth(0, 100)
        self.log_table.setColumnWidth(1, 80)
        self.log_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.log_table.verticalHeader().setDefaultSectionSize(26)
        split.addWidget(self.log_table)
        split.setStretchFactor(0, 1)
        split.setSizes([680, 190])
        return split

    # 3D 로봇 화면을 만든다. 라이브러리나 로봇 모델이 없으면 이유를 적은 빈 화면을 돌려준다.
    def _make_view(self):
        try:
            from fr5_gui.robot_view import RobotView
            try:
                from fr5_task.points import Points
                self.pts = Points()
            except Exception:
                self.pts = None
            return RobotView(self.pts)
        except Exception as e:
            label = QLabel(f'로봇 화면을 띄울 수 없다\n{e}')
            label.setAlignment(Qt.AlignCenter)
            label.setStyleSheet('background: #1b1c1f; color: #7d828b; font-size: 18px;')
            return label

    # ------------------------------------------------------------------ 동작
    # 알림 기록에 한 줄 더한다. kind 는 KIND_COLOR 의 이름.
    def log(self, kind, text):
        row = self.log_table.rowCount()
        self.log_table.insertRow(row)
        color = QColor(KIND_COLOR.get(kind, '#b8bcc4'))
        for col, value in enumerate((time.strftime('%H:%M:%S'), kind, text)):
            item = QTableWidgetItem(value)
            item.setForeground(color)
            self.log_table.setItem(row, col, item)
        while self.log_table.rowCount() > LOG_MAX:      # 오래 켜 둬도 끝없이 늘지 않게
            self.log_table.removeRow(0)
        self.log_table.scrollToBottom()

    # 알림 기록 전체를 글자로 (시험용).
    def log_text(self):
        t = self.log_table
        return '\n'.join('  '.join(t.item(r, c).text() for c in range(3)) for r in range(t.rowCount()))

    def pick_color(self, name):
        self.color = name
        self.refresh()

    def pick_layers(self, n):
        self.layers = n
        self.refresh()

    # 고른 색과 층 수를 지운다.
    def clear_order(self):
        self.color = None
        self.layers = None
        for group in (self.color_group, self.layer_group):
            group.setExclusive(False)
            for b in group.buttons():
                b.setChecked(False)
            group.setExclusive(True)
        self.refresh()

    def connected(self):
        return time.monotonic() - self.last_status < STATUS_TIMEOUT

    # 새 주문을 보낼 수 있는 상태인지와, 안 되면 그 이유.
    def can_start(self):
        if self.stopped:
            return False, '비상 정지 중이다. 해제를 누른다'
        if not self.connected():
            return False, '상태 머신과 연결되지 않았다'
        if self.state == 'WAIT_CLEAR':
            return False, '다 만들었다. 다 봤으면 정리하기를 누른다'
        if self.state not in READY_STATES:
            return False, '작업 중에는 새 주문을 받지 않는다'
        if self.color is None or self.layers is None:
            return False, '색과 층 수를 고른다'
        return True, ''

    # 홈으로 보낼 수 있는 상태인지: 연결됨, 대기 중, 비상 정지 아님. 색과 층 수는 안 골라도 된다.
    def can_home(self):
        return not self.stopped and self.connected() and self.state in READY_STATES

    def go_home(self):
        if not self.can_home():
            return
        self.ros.send_home()
        self.log('주문', '홈으로 이동 보냄')

    # 정리하기를 누를 수 있는 상태인지: 연결됨, 다 만들고 기다리는 중, 비상 정지 아님.
    def can_tidy(self):
        return not self.stopped and self.connected() and self.state == 'WAIT_CLEAR'

    def tidy_up(self):
        if not self.can_tidy():
            return
        self.ros.send_cleanup()
        self.log('주문', '정리하기 보냄')

    def open_gripper(self):
        if not self.can_home():
            return
        self.ros.send_gripper_open()
        self.log('주문', '그리퍼 열기 보냄')

    def start(self):
        ok, _ = self.can_start()
        if not ok:
            return
        self.tracker.clear_outside()        # 지난 주문에서 판 위에 남은 큐브 그림을 지운다
        letters = self.ros.send_order(self.color, self.layers)
        self.log('주문', f'{self.color.upper()} {self.layers} 보냄 (글자 {letters})')

    # 비상 정지 버튼. 정지 중이 아니면 정지를, 정지 중이면 해제를 보낸다.
    def estop(self):
        if self.stopped:
            self.ros.send_estop(False)
            self.stopped = False
            self.log('정보', '비상 정지 해제 보냄')
        else:
            self.ros.send_estop(True)
            self.stopped = True
            self.log('정지', '비상 정지 보냄')
        self.refresh()

    # /task/status 를 받을 때마다 불린다 (GUI 스레드).
    def on_status(self, state, done, total, warning):
        self.last_status = time.monotonic()
        if state != self.state:
            self.log('정지' if state in ('ESTOP', 'ERROR') else '상태', STATE_TEXT.get(state, state))
            if state == 'ESTOP':            # 다른 곳에서 걸린 정지도 해제를 눌러야 풀린다
                self.stopped = True
            self.state = state
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(min(done, max(total, 1)))
        if warning != self.last_warning:
            self.last_warning = warning
            if warning:
                self.log('경고', warning)
        self.refresh()

    # /task/scan 을 받을 때마다 불린다 (GUI 스레드). 그 구역의 큐브를 스캔 결과로 바꾸고 무엇이 보였는지 적는다.
    def on_scan(self, text):
        try:
            area, items = parse_scan(text)
        except ValueError as e:
            self.log('경고', str(e))
            return
        self.tracker.set_scan(area, items)
        count = {}
        for it in items:
            count[it['label']] = count.get(it['label'], 0) + 1
        seen = ', '.join(f'{k} {v}' if v > 1 else k for k, v in count.items()) or '없음'
        self.log('정보', f'{SCAN_AREAS.get(area, (area,))[0]} 스캔: 큐브 {len(items)}개 — {seen}')

    # /task/grip 을 받을 때마다 불린다 (GUI 스레드). 잡았으면 가까운 큐브가 손에 붙는다.
    def on_grip(self, ok):
        cube = self.tracker.grip_result(ok)
        if not ok:
            self.log('경고', '큐브를 잡지 못함')
        elif cube is not None and cube.label:
            self.log('상태', f'{cube.label} 집음')

    # 화면에 그릴 큐브 목록 (robot_view.set_cubes 의 형식).
    def cube_shapes(self):
        out = []
        for c in self.tracker.cubes:
            if c.kind == 'color':
                out.append((c.id, c.label.upper(), COLORS[c.label.lower()][0], False, c.T))
            elif c.kind == 'letter':
                out.append((c.id, c.label, LETTER_CUBE_COLOR, True, c.T))
            else:
                out.append((c.id, '', UNKNOWN_CUBE_COLOR, False, c.T))
        return out

    # 로봇 화면을 최신 값으로 고친다 (VIEW_PERIOD_MS 마다). 값이 그대로인 것은 다시 그리지 않는다.
    #   관절 각도 → 로봇 그림, 그리퍼 벌림. 새 표본마다 큐브 추적도 한 걸음 나아간다
    def update_view(self):
        if not hasattr(self.view, 'set_joints'):
            return
        joints = self.ros.joints
        if joints is not None and joints != self._shown_joints:
            self._shown_joints = joints
            self.view.set_joints(joints)
        if self.ros.joints_seq != self._joints_seq:
            self._joints_seq = self.ros.joints_seq
            if self.ros.gripper is not None:
                self.view.set_gripper(self.ros.gripper)
            # 밀기 중에는 손가락을 닫고 움직인다. 그리퍼 값으로 잡힘을 판정하지 않는다 (12/02: 회색 큐브가 생겨 공중에 떴다)
            self.tracker.update(self.view.tcp_matrix(), self.ros.gripper,
                                can_grab=self.state not in PUSH_STATES)
        if self.tracker.version != self._cubes_version:
            self._cubes_version = self.tracker.version
            self.view.set_cubes(self.cube_shapes())

    # 화면을 지금 상태에 맞춘다. 타이머로도 불려 연결 끊김을 잡아낸다.
    def refresh(self):
        linked = self.connected()
        self.link_label.setText('●  상태 머신 연결됨' if linked else '●  연결 끊김')
        self.link_label.setStyleSheet(f'background: transparent; font-weight: bold; '
                                      f'color: {"#5fd38d" if linked else "#ff6b6b"};')
        if linked and self.state:
            self.state_label.setText(STATE_TEXT.get(self.state, self.state))
            self.state_code.setText(self.state)
        else:
            self.state_label.setText('-')
            self.state_code.setText('')
        self.warning_label.setText(self.last_warning)
        self.warning_label.setVisible(bool(self.last_warning) and linked)
        self.color_value.setText(self.color.upper() if self.color else '-')
        self.layers_value.setText(str(self.layers) if self.layers else '-')
        if self.color and self.layers:
            self.order_label.setText(make_order(self.color, self.layers)[0])
        else:
            self.order_label.setText('-')
        text = '해제' if self.stopped else '비상 정지'
        if self.estop_button.text() != text:
            self.estop_button.setText(text)
            self.estop_button.setProperty('stopped', self.stopped)
            self.estop_button.style().unpolish(self.estop_button)     # 바뀐 속성으로 색을 다시 입힌다
            self.estop_button.style().polish(self.estop_button)
        ok, why = self.can_start()
        self.start_button.setEnabled(ok)
        self.start_hint.setText(why)
        self.home_button.setEnabled(self.can_home())
        self.tidy_button.setEnabled(self.can_tidy())
        self.open_button.setEnabled(self.can_home())
        busy = linked and self.state not in READY_STATES
        for b in self.color_group.buttons() + self.layer_group.buttons() + [self.clear_button]:
            b.setEnabled(not busy)
        joints_live = time.monotonic() - self.ros.joints_time < STATUS_TIMEOUT
        self.statusBar().showMessage(
            f'단계: {self.state if linked and self.state else "-"}     '
            f'관절 각도: {"받는 중" if joints_live else "없음 (로봇 화면이 멈춰 있다)"}')

    def closeEvent(self, event):
        self._timer.stop()
        self._view_timer.stop()
        self.ros.stop()
        event.accept()


def main():
    rclpy.init()
    app = QApplication(sys.argv)
    ros = RosWorker()
    win = MainWindow(ros)
    ros.start()
    win.showMaximized()
    code = app.exec_()
    rclpy.shutdown()
    sys.exit(code)


if __name__ == '__main__':
    main()
