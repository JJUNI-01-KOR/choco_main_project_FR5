# 가짜 상태 머신 (권오민). 로봇 없이 GUI 를 시험할 때만 쓴다. 로봇은 건드리지 않는다.
#
# /task/command 로 주문을 받으면 실제와 같은 순서(글자 나열 → 쌓기 → 회수 → 홈)를 가짜로 돌리면서
# task_manager 가 내보내는(또는 내보낼) 토픽을 똑같이 흘려보낸다. 순서는 fake_plan 이 만든다.
#   /task/status   상태, 진행
#   /joint_states  관절 각도 j1~j6 [rad] + 'gripper' 그리퍼 위치 [%]
#   /task/scan     스캔 결과 JSON (상자 1, 상자 2, 벨트)
#   /task/grip     잡힘 판정
# /emergency_stop 에 true 를 받으면 그 자리에서 멈추고, false(해제)를 받을 때까지 풀리지 않는다.
# 다 만들면 WAIT_CLEAR 로 서서 /task/cleanup (GUI 의 "정리하기")을 기다렸다가 회수한다 (12/02).
# /task/home 을 받으면 대기 중일 때만 홈 자세로 간다 (12/02. 비상 정지로 멈춘 자리에서 홈으로 돌릴 때 쓴다).
# /task/gripper_open 을 받으면 대기 중일 때만 그리퍼를 연다 (12/02. 쥐고 멈춘 큐브를 놓을 때 쓴다).
#
#   ros2 run fr5_gui fake_task
#   ros2 run fr5_gui fake_task --ros-args -p shortage:=1      # 색 큐브 1개가 모자라 벨트에서 받는 상황
#   ros2 run fr5_gui fake_task --ros-args -p box:=1 -p belt:=red,green,red
#                                   # 상자 2 에 주문 색이 1개뿐이고 벨트에 빨강, 초록, 빨강 순으로 오는 상황
#   ros2 run fr5_gui fake_task --ros-args -p miss:=1          # 첫 집기를 한 번 못 잡는 상황
#   ros2 run fr5_gui fake_task --ros-args -p speed:=2.0       # 두 배 빨리
import json
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Empty, String

from fr5_interfaces.msg import TaskCommand, TaskStatus

from fr5_gui.fake_plan import OPEN_PCT, Planner
from fr5_gui.robot_model import RobotModel, find_description

JOINT_NAMES = ['j1', 'j2', 'j3', 'j4', 'j5', 'j6']
JOINT_SPEED = 90.0          # 가짜 로봇의 관절 속도 [deg/s]
WRIST_FASTER = 2.5          # 손목(J6)은 다른 관절보다 이만큼 빨리 돈다 (팔은 거의 서 있는데 손목만 오래 도는 것을 줄인다)
MOVE_MIN_SEC = 0.35         # 아무리 짧은 이동도 이만큼은 걸린다
GRIP_SEC = 0.5              # 그리퍼가 움직이는 시간
TICK = 0.05                 # 관절 각도와 상태를 내보내는 주기 [s]


class FakeTask(Node):
    def __init__(self):
        super().__init__('fake_task')
        self.declare_parameter('shortage', 0)       # 상자 2 에 모자라 벨트에서 받을 개수
        self.declare_parameter('miss', 0)           # 처음 몇 번의 집기를 한 번씩 못 잡게 할지
        self.declare_parameter('box', -1)           # 상자 2 에 있는 주문 색 큐브 수 (-1 이면 shortage 로 정한다)
        self.declare_parameter('belt', '')          # 벨트에 오는 색 순서 (예: red,green,red). 비우면 주문 색만 온다
        self.declare_parameter('speed', 1.0)        # 전체 빠르기 배수
        desc = find_description()
        if desc is None:
            raise RuntimeError('fairino_description 패키지를 찾을 수 없다 (가짜 로봇의 자세를 계산할 수 없다)')
        from fr5_task.points import Points
        self.planner = Planner(RobotModel(desc), Points())

        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(TaskStatus, '/task/status', 10)
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.scan_pub = self.create_publisher(String, '/task/scan', reliable)
        self.grip_pub = self.create_publisher(Bool, '/task/grip', reliable)
        self.create_subscription(TaskCommand, '/task/command', self.on_command, reliable)
        self.create_subscription(Bool, '/emergency_stop', self.on_estop, reliable)
        self.create_subscription(Empty, '/task/cleanup', self.on_cleanup, reliable)
        self.create_subscription(Empty, '/task/home', self.on_home, reliable)
        self.create_subscription(Empty, '/task/gripper_open', self.on_gripper_open, reliable)

        self.joints = list(self.planner.home)
        self.grip = OPEN_PCT
        self.state, self.done, self.total, self.warning = 'IDLE', 0, 0, ''
        self.steps = []
        self.step = None            # 지금 하고 있는 단계
        self.elapsed = 0.0          # 그 단계를 시작한 뒤 지난 시간 [s] (빠르기 배수를 곱한 값)
        self.create_timer(TICK, self.tick)
        self.get_logger().info('가짜 상태 머신 시작. 로봇은 움직이지 않는다')

    def on_command(self, msg):
        if self.state != 'IDLE':
            self.get_logger().warn('작업 중이라 주문을 무시한다')
            return
        try:
            box, belt = self.get_parameter('box').value, self.get_parameter('belt').value
            self.steps = self.planner.plan(msg.letters, list(msg.stack_colors),
                                           shortage=self.get_parameter('shortage').value,
                                           miss=self.get_parameter('miss').value,
                                           box=None if box < 0 else box,
                                           belt=belt.split(',') if belt.strip() else None)
        except Exception as e:      # 모르는 글자·색, 티칭값 누락 등
            self.steps = []
            self.warning = f'주문 오류: {e}'
            self.get_logger().error(self.warning)
            return
        self.step = None
        self.done, self.warning = 0, ''
        self.total = len(msg.letters) + len(msg.stack_colors)
        self.get_logger().info(f'주문: {msg.letters} {list(msg.stack_colors)} (mode {msg.mode}), {len(self.steps)}단계')

    # 정리하기. 다 만들고 기다리는 단계(wait_clear)일 때만 받아 다음 단계(회수)로 넘긴다.
    def on_cleanup(self, msg):
        if self.step is not None and self.step['kind'] == 'wait_clear':
            self.step['go'] = True
            self.get_logger().info('정리하기 받음. 회수를 시작한다')
        else:
            self.get_logger().warn('정리하기를 기다리는 중이 아니라 무시한다')

    # 홈으로. 대기 중일 때만 받는다. 상태를 HOME 으로 바꾸고 홈 자세로 간 뒤 IDLE 로 돌아온다.
    def on_home(self, msg):
        if self.state != 'IDLE':
            self.get_logger().warn('대기 중이 아니라 홈 명령을 무시한다')
            return
        self.step = None
        self.done, self.total, self.warning = 0, 0, ''
        self.steps = [{'kind': 'state', 'state': 'HOME', 'warning': ''},
                      {'kind': 'move', 'q': list(self.planner.home)},
                      {'kind': 'state', 'state': 'IDLE', 'warning': ''}]
        self.get_logger().info('홈으로 이동')

    # 그리퍼 열기. 대기 중일 때만 받는다. 화면에서는 쥐고 있던 큐브가 그 자리에 놓인다.
    def on_gripper_open(self, msg):
        if self.state != 'IDLE':
            self.get_logger().warn('대기 중이 아니라 그리퍼 열기를 무시한다')
            return
        self.step = None
        self.steps = [{'kind': 'grip', 'pct': OPEN_PCT, 'result': None, 'count': 0}]
        self.get_logger().info('그리퍼 열기')

    def on_estop(self, msg):
        if msg.data:
            self.steps, self.step = [], None
            self.state, self.warning = 'ESTOP', ''
            self.get_logger().warn('비상 정지 받음')
        elif self.state == 'ESTOP':
            self.state, self.done, self.total = 'IDLE', 0, 0
            self.get_logger().info('비상 정지 해제 받음. 대기로 돌아간다')

    # 단계를 시작할 때 한 번 부른다.
    def begin(self, step):
        kind = step['kind']
        if kind == 'state':
            self.state, self.warning = step['state'], step['warning']
        elif kind == 'move':
            turn = [abs(b - a) for a, b in zip(self.joints, step['q'])]
            far = max(max(turn[:5]), turn[5] / WRIST_FASTER)
            step['from'], step['sec'] = list(self.joints), max(far / JOINT_SPEED, MOVE_MIN_SEC)
        elif kind == 'grip':
            step['from'], step['sec'] = self.grip, GRIP_SEC
        elif kind == 'scan':
            self.scan_pub.publish(String(data=json.dumps({'area': step['area'], 'cubes': step['cubes']})))

    # 하고 있는 단계를 지난 시간만큼 나아가게 한다. 끝났으면 True.
    def advance(self, step):
        kind = step['kind']
        if kind in ('state', 'scan'):
            return True
        if kind == 'wait_clear':            # 정리하기가 올 때까지 선다
            return step.get('go', False)
        u = min(self.elapsed / step['sec'], 1.0)
        if kind == 'move':
            k = 0.5 - 0.5 * math.cos(math.pi * u)       # 천천히 출발해 천천히 멈춘다
            self.joints = [a + (b - a) * k for a, b in zip(step['from'], step['q'])]
        elif kind == 'grip':
            self.grip = step['from'] + (step['pct'] - step['from']) * u
            if u >= 1.0:
                if step['result'] is not None:
                    self.grip_pub.publish(Bool(data=step['result']))
                self.done += step['count']
        return u >= 1.0

    # TICK 마다: 단계를 나아가게 하고 상태와 관절 각도를 내보낸다. ESTOP 중에는 남은 단계가 없어 그대로 선다.
    def tick(self):
        self.elapsed += TICK * float(self.get_parameter('speed').value)
        while True:
            if self.step is None:
                if not self.steps:
                    break
                self.step = self.steps.pop(0)
                self.elapsed = 0.0
                self.begin(self.step)
            if not self.advance(self.step):
                break
            self.step = None
        self.pub.publish(TaskStatus(state=self.state, done=self.done, total=self.total, warning=self.warning))
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = JOINT_NAMES + ['gripper']
        js.position = [math.radians(j) for j in self.joints] + [self.grip]
        self.joint_pub.publish(js)


def main():
    rclpy.init()
    node = FakeTask()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
