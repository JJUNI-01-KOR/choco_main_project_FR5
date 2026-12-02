"""task_manager: 주문 한 건을 처음부터 끝까지 돌리는 상태 머신 노드 (김찬중, 설계서 8장·통합설계 11/24).

GUI(/task/command)나 실행 인자(order)로 주문을 받아
  글자 배열(판 1) → 상자 2 에서 쌓기(판 2) → 모자라면 벨트에서 받기 → 회수 → 홈
순서로 돌리고, 진행 상황을 /task/status 로 내보낸다. 순서는 order_flow.py, 실제 동작은 order_parts.py 에 있다.

카메라는 이 노드가 혼자 연다. vision_node, stack_test(use_camera), 16_pick_run.py 와 같이 켜지 않는다.

사용법
  # 로봇·카메라·벨트 없이 흐름만 확인 (상자 2 에 1개, 벨트에 빨강·노랑이 온다고 가정)
  ros2 run fr5_task task_manager --ros-args -p dry_run:=true -p order:=YELLOW2 -p fake_box:=1 -p fake_belt:=red,yellow

  # 실물, 쌓기만 (글자 모델 없이). conveyor_node 를 먼저 켠다
  ros2 run fr5_task task_manager --ros-args -p order:=YELLOW2 -p parts:=stack

  # 실물, 글자만 (글자 모델은 torch 가 필요해서 가상환경 파이썬으로)
  ros2 run --prefix ~/venvs/choco_yolo/bin/python fr5_task task_manager --ros-args -p order:=RED1 -p parts:=letters \
      -p letter_model:=$HOME/choco_ws/models/letter_obb.pt -p orient_model:=<방향 모델 경로>

  # 실물, GUI 주문을 기다린다 (order 를 주지 않는다)
  ros2 run fr5_task task_manager --ros-args -p letter_model:=... -p orient_model:=...

  밀기(push_model)와 글자 모델은 torch 가 필요하다. 시스템 파이썬에는 없으니 가상환경 파이썬으로 실행한다:
  ros2 run --prefix ~/venvs/choco_yolo/bin/python fr5_task task_manager --ros-args ... -p push_model:=...

토픽
  받음: /task/command (TaskCommand), /emergency_stop (Bool, true 정지·false 해제), /conveyor/sensor (Bool),
        /task/cleanup (Empty, GUI 의 "정리하기" 버튼. 다 만들고 기다리는 중(WAIT_CLEAR)일 때 회수를 시작한다. 12/02 권오민),
        /task/home (Empty, GUI 의 "홈으로" 버튼. 대기 중일 때만 P_HOME 으로 간다. 12/02 권오민),
        /task/gripper_open (Empty, GUI 의 "그리퍼 열기" 버튼. 대기 중일 때만 연다. 12/02 권오민)
  보냄: /task/status (TaskStatus, 0.5초마다), /conveyor/cmd (String, S 가동·X 정지),
        /joint_states (j1~j6 rad + gripper %, GUI 로봇 화면용)
"""
import math
import os
import queue
import threading
import time

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Empty, String

from fr5_interfaces.msg import TaskCommand, TaskStatus

from .marker_gate import MarkerGate
from .order_flow import Order, OrderFlow, parse_order
from .order_parts import Parts
from .points import Points
from .robot_io import DEFAULT_IP, EStop, RobotIO

MODE_BOTH = getattr(TaskCommand, 'MODE_BOTH', 3)
JOINT_NAMES = ['j1', 'j2', 'j3', 'j4', 'j5', 'j6']
HOME = object()         # 주문 줄(orders)에 넣는 "홈으로" 표시 (12/02 권오민)
OPEN = object()         # 주문 줄(orders)에 넣는 "그리퍼 열기" 표시 (12/02 권오민)


class TaskManager(Node):
    def __init__(self):
        super().__init__('task_manager')
        self.declare_parameter('order', '')             # 예: YELLOW2. 주면 한 번 돌리고 끝낸다. 비우면 GUI 주문을 기다린다
        self.declare_parameter('parts', 'both')         # both / letters / stack (order 를 줄 때만 쓴다)
        self.declare_parameter('return_after', True)    # 다 만든 뒤 탑을 상자 2 로 되돌린다
        self.declare_parameter('hold_sec', 5.0)         # 되돌리기 전에 결과를 보여 주는 시간 (clear_button 이 꺼져 있거나 order 로 실행할 때)
        self.declare_parameter('clear_button', True)    # GUI 주문은 다 만든 뒤 "정리하기" 를 기다렸다가 되돌린다 (12/02 권오민)
        self.declare_parameter('home_first', True)
        self.declare_parameter('vel_move', 0.0)         # 0 이면 points.yaml 의 값
        self.declare_parameter('letter_model', '')      # 글자 검출 모델 (letter_obb.pt). 비우면 글자 배열은 못 한다
        self.declare_parameter('orient_model', '')      # 글자 방향 모델
        self.declare_parameter('push_model', '')        # 밀기 정책 (push_policy.pt). 비우면 밀지 않는다
        self.declare_parameter('stack_depth', True)     # 판 2 탑 높이를 depth 로 재서 다음 층 높이를 정한다 (11/30)
        self.declare_parameter('dry_run', False)        # 로봇·카메라 없이 로그만
        self.declare_parameter('fake_conveyor', False)  # 벨트 없이 (dry_run 이면 자동으로 켜진다)
        self.declare_parameter('fake_box', 1)           # dry_run: 상자 2 에 있는 주문 색 큐브 수
        self.declare_parameter('fake_belt', '')         # dry_run: 벨트에 오는 색 순서 (예: red,yellow)
        self.declare_parameter('ip', DEFAULT_IP)
        self.declare_parameter('points_file', '')

        self.robot = None
        self.arrived = threading.Event()
        self.estop = threading.Event()
        self.tidy = threading.Event()           # GUI 의 "정리하기" 가 왔는지
        self.orders = queue.Queue()
        self.busy = False
        self.status = ('IDLE', 0, 0, '')        # state, done, total, warning

        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.status_pub = self.create_publisher(TaskStatus, '/task/status', 10)
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.cmd_pub = self.create_publisher(String, '/conveyor/cmd', 10)
        self.create_subscription(TaskCommand, '/task/command', self.on_command, reliable)
        self.create_subscription(Bool, '/emergency_stop', self.on_estop, reliable)
        self.create_subscription(Empty, '/task/cleanup', self.on_cleanup, reliable)
        self.create_subscription(Empty, '/task/home', self.on_home, reliable)
        self.create_subscription(Empty, '/task/gripper_open', self.on_gripper_open, reliable)
        self.create_subscription(Bool, '/conveyor/sensor', self.on_sensor, 10)
        self.create_timer(0.5, self.publish_status)
        self.create_timer(0.05, self.publish_joints)    # 12/01 권오민: 0.2 → 0.05. GUI 가 그리퍼 값이 머무는 횟수로 잡힘을 가린다

    # ---------------------------------------------------------------- 받기
    def on_command(self, msg):
        if self.busy or self.estop.is_set():
            self.get_logger().warn('작업 중이거나 비상 정지 상태라 주문을 무시한다')
            return
        try:
            order = parse_order(msg.letters if msg.mode != TaskCommand.MODE_STACK else '',
                                list(msg.stack_colors) if msg.mode != TaskCommand.MODE_LETTER else [])
        except ValueError as e:
            self.report('IDLE', 0, 0, f'주문 오류: {e}')
            return
        self.busy = True
        self.orders.put(order)

    # GUI 의 "정리하기" 버튼 (12/02 권오민). 다 만들고 기다리는 중일 때만 받는다.
    def on_cleanup(self, msg):
        if self.status[0] != 'WAIT_CLEAR':
            self.get_logger().warn('정리하기를 기다리는 중이 아니라 무시한다')
            return
        self.tidy.set()

    # 정리하기가 올 때까지 기다린다 (동작 스레드가 부른다). 비상 정지가 걸리면 기다리기를 그만둔다:
    # 그 뒤의 첫 로봇 동작에서 EStop 이 나서 주문이 중단된다.
    def wait_clear(self):
        self.tidy.clear()
        while rclpy.ok() and not self.estop.is_set():
            if self.tidy.wait(0.2):
                return

    # GUI 의 "홈으로" 버튼 (12/02 권오민). 주문과 같은 줄에 넣어 동작 스레드가 차례로 처리한다.
    def on_home(self, msg):
        if self.busy or self.estop.is_set():
            self.get_logger().warn('작업 중이거나 비상 정지 상태라 홈 명령을 무시한다')
            return
        self.busy = True
        self.orders.put(HOME)

    # GUI 의 "그리퍼 열기" 버튼 (12/02 권오민). 비상 정지로 멈췄을 때 쥐고 있던 큐브를 놓게 한다.
    def on_gripper_open(self, msg):
        if self.busy or self.estop.is_set():
            self.get_logger().warn('작업 중이거나 비상 정지 상태라 그리퍼 열기를 무시한다')
            return
        self.busy = True
        self.orders.put(OPEN)

    def on_sensor(self, msg):
        if msg.data:
            self.arrived.set()

    def on_estop(self, msg):
        if msg.data:
            self.estop.set()
            self.arrived.set()                  # 벨트 도착을 기다리는 중이면 깨운다
            self.conveyor('X')
            if self.robot is not None:
                self.robot.stop()
            self.report('ESTOP', self.status[1], self.status[2], '')
            self.get_logger().warn('비상 정지')
        elif self.estop.is_set():
            self.estop.clear()
            if self.robot is not None:
                self.robot.clear_stop()
            if not self.busy:                   # 동작 스레드가 아직 정리 중이면 끝난 뒤 그쪽에서 IDLE 로 바꾼다
                self.report('IDLE', 0, 0, '')
            self.get_logger().info('비상 정지 해제')

    # ---------------------------------------------------------------- 보내기
    def report(self, state, done, total, warning):
        if self.estop.is_set() and state != 'ESTOP':
            return                              # 정지 중에는 ESTOP 표시를 덮어쓰지 않는다
        if (state, warning) != (self.status[0], self.status[3]):
            self.get_logger().info(f'[{state}] {done}/{total} {warning}')
        self.status = (state, done, total, warning)
        self.publish_status()

    def publish_status(self):
        state, done, total, warning = self.status
        self.status_pub.publish(TaskStatus(state=state, done=done, total=total, warning=warning))

    # GUI 의 로봇 화면용. 로봇 상태 패킷(별도 수신 스레드가 채운다)에서 읽기만 한다.
    # 일곱 번째 값 'gripper' 는 그리퍼 위치 [%] (12/01 권오민). GUI 가 이 값으로 손가락을 그리고, 집은 큐브를 손에 붙인다.
    def publish_joints(self):
        sdk = getattr(self.robot, 'robot', None)
        try:
            deg = [float(v) for v in sdk.robot_state_pkg.jt_cur_pos[:6]]
        except Exception:
            return
        msg = JointState(name=list(JOINT_NAMES), position=[math.radians(v) for v in deg])
        try:
            msg.name.append('gripper')
            msg.position.append(float(sdk.robot_state_pkg.gripper_position))
        except Exception:           # 그리퍼 값이 없으면 관절만 보낸다
            msg.name, msg.position = list(JOINT_NAMES), msg.position[:6]
        msg.header.stamp = self.get_clock().now().to_msg()
        self.joint_pub.publish(msg)

    def conveyor(self, cmd):
        self.cmd_pub.publish(String(data=cmd))

    def wait_arrived(self, timeout):
        return self.arrived.wait(timeout) and not self.estop.is_set()


# 로봇·카메라·세 파트를 준비해 Parts 를 만든다. 반환: (parts, vision).
def build(node, pts, robot, log, need_letters):
    get = lambda name: node.get_parameter(name).value       # noqa: E731
    dry = get('dry_run')
    fake_belt = dry or get('fake_conveyor')

    if dry:
        from .order_vision import FakePicker, FakeVision
        color = (get('order') or 'YELLOW1').rstrip('0123456789').lower()
        vision = FakeVision(color, box=int(get('fake_box')),
                            belt=[c.strip() for c in get('fake_belt').split(',') if c.strip()])
        picker = FakePicker(robot, pts)
        letter_scan, pusher = (lambda: []), None        # 가짜 상자 1 은 비어 있다
        if pts.get('BOX2_CAM_A') is None:
            pts._flat.update(BOX2_CAM_A=[[0.0, -1.0], [-1.0, 0.0]], BOX2_CAM_T=[0.0, 0.0],
                             GRIP_AXIS_DEG=0, GRIP_TURN_SIGN=1)
    else:
        from .order_vision import Vision
        letter_model = get('letter_model') if need_letters else ''
        if need_letters and not (letter_model and get('orient_model')):
            raise RuntimeError('글자 배열에는 letter_model 과 orient_model 이 필요하다 (쌓기만 하려면 parts:=stack)')
        vision = Vision(pts, log=log, letter_model=letter_model, orient_model=get('orient_model'))
        picker = letter_scan = pusher = None
        push_model = os.path.expanduser(get('push_model')) if get('push_model') else ''
        if letter_model:
            from .letter_pick import LetterPick
            picker = LetterPick(robot, pts, vision.letters, log=log)
            letter_scan = picker.scan           # 글자 회수 때 상자 1 의 빈 곳을 찾는다
            if push_model:                      # torch 가 필요해서 쓸 때만 불러온다
                from .push_policy import make_push_picker
                picker = make_push_picker(picker, robot, pts, push_model, log=log)
        if push_model:                          # 상자 2 도 같은 밀기 정책 (권오민 supply_push)
            from .supply_push import SupplyPush
            pusher = SupplyPush(robot, pts, push_model, log=log)

    def start_belt():
        node.arrived.clear()
        node.conveyor('S')
        if fake_belt and (not dry or vision.belt):          # 가짜 벨트: 1초 뒤 도착한 것으로 친다
            threading.Timer(0.2 if dry else 1.0, node.arrived.set).start()

    wait = node.wait_arrived
    if dry:                                     # 흐름만 볼 때는 도착 제한 시간(12초)을 다 기다리지 않는다
        wait = lambda timeout: node.wait_arrived(min(timeout, 1.0))     # noqa: E731
    gate = None
    if pts.get('P_MARKER_ALL') is not None:     # 마커를 확인하고 상자로 간다. 티칭점이 없으면 확인하지 않는다
        gate = MarkerGate(robot, pts, vision.markers, log=log)
    parts = Parts(robot, pts, marker_gate=gate, picker=picker, letter_scan=letter_scan, box_detect=vision.box2, pusher=pusher,
                  belt_fix=vision.belt_fixer(),
                  start_belt=start_belt, stop_belt=lambda: node.conveyor('X'),
                  wait_arrived=wait, log=log, measure_stack=vision.stack_height if get('stack_depth') else None,
                  correct_stack=vision.stack_fixer() if pts.get('STACK_FIX', True) else None)
    return parts, vision


def run(node):
    log = node.get_logger().info
    get = lambda name: node.get_parameter(name).value       # noqa: E731
    pts = Points(get('points_file') or None)
    once = (get('order') or '').strip()
    which = get('parts')
    if which not in ('both', 'letters', 'stack'):
        raise RuntimeError('parts 는 both / letters / stack 중 하나')

    first = None
    if once:                                    # 실행 인자 주문: 색 이름 + 숫자 (예: YELLOW2)
        word = once.upper().rstrip('0123456789')
        count = int(once[len(word):] or 1)
        first = parse_order(once if which != 'stack' else '', [word.lower()] * count if which != 'letters' else [])

    robot = RobotIO(pts, ip=get('ip'), dry_run=get('dry_run'), log=log)
    if get('vel_move') > 0:
        robot.vel_move = float(get('vel_move'))
        robot.vel_cap = float(get('vel_move'))      # 구간 속도(VEL_*)도 이 값을 넘지 않게 (supply_test 와 같음)
    node.robot = robot
    robot.connect()
    parts, vision = build(node, pts, robot, log, need_letters=first is None or bool(first.word))
    flow = OrderFlow(parts, report=node.report, log=log, max_other=int(pts.get('CONV_MAX_OTHER', 6)),
                     hold_s=0.0 if get('dry_run') else float(get('hold_sec')),
                     # 실행 인자(order)로 준 주문은 누를 사람이 없으니 기다리지 않는다
                     wait_clear=node.wait_clear if get('clear_button') and not once else None)
    try:
        if get('home_first'):
            node.report('HOME', 0, 0, '')
            robot.move_point('P_HOME')
        node.report('IDLE', 0, 0, '')
        if first is not None:
            node.busy = True
            node.orders.put(first)
        else:
            log('준비 끝. GUI 주문을 기다린다 (/task/command)')
        while rclpy.ok():
            try:
                order = node.orders.get(timeout=0.2)
            except queue.Empty:
                continue
            if order is HOME:
                run_manual(node, '홈 이동', lambda: go_home(robot, pts), state='HOME')
            elif order is OPEN:
                run_manual(node, '그리퍼 열기', lambda: open_gripper(robot, pts))
            else:
                run_order(node, flow, order, do_return=get('return_after'))
            node.busy = False
            if once:
                break
    finally:
        vision.stop()


# 홈으로 보낸다 (12/02 권오민). 비상 정지로 주문이 끊기면 로봇이 상자 안이나 판 바로 위에 낮게 서 있을 수 있다.
# 거기서 곧장 P_HOME 으로 관절 이동하면 상자 벽이나 탑을 칠 수 있어서, 낮으면 먼저 제자리에서 곧게 올라간다.
# 올라가는 높이는 큐브를 들고 상자 밖으로 나갈 때와 같다 (Z_TRAY_PICK + CARRY_OFFSET).
def go_home(robot, pts):
    safe_z = float(pts['Z_TRAY_PICK']) + float(pts.get('CARRY_OFFSET', 150))
    pose = robot.tcp_pose()
    if pose[2] < safe_z:
        robot.movel(pose[:2] + [safe_z] + pose[3:], what='홈 전 상승')
    robot.move_point('P_HOME')


# 그리퍼를 끝까지 연다 (12/02 권오민). 쥐고 있던 큐브가 튀지 않게 탑에 놓을 때와 같은 속도로 천천히 연다.
# 로봇은 움직이지 않는다. 큐브가 떨어지므로 사람이 손으로 받치고 누른다.
def open_gripper(robot, pts):
    robot.gripper(100, speed=pts.get('PLACE_OPEN_SPEED_PCT', 10), what='그리퍼 열기 (GUI)')


# GUI 버튼으로 온 손 조작 한 건 (홈 이동, 그리퍼 열기). 비상 정지·로봇 오류는 주문과 같게 다룬다.
# what: 로그에 쓸 이름. action: 할 일. state: 하는 동안 알릴 상태 (없으면 상태를 바꾸지 않는다).
def run_manual(node, what, action, state=None):
    logger = node.get_logger()
    try:
        if state:
            node.report(state, 0, 0, '')
        action()
        node.report('IDLE', 0, 0, '')
    except EStop:
        logger.error(f'비상 정지로 {what} 중단. 주변을 확인하고 GUI 에서 해제한다')
        while node.estop.is_set() and rclpy.ok():
            time.sleep(0.2)
        node.report('IDLE', 0, 0, f'비상 정지로 {what} 중단됨')
    except Exception as e:
        logger.error(f'{what} 중단: {e}')
        node.report('ERROR', 0, 0, f'{e}. 로봇을 확인하고 task_manager 를 다시 켜세요')
        raise


# 주문 한 건. 비상 정지·로봇 오류면 로봇을 더 움직이지 않고 상태만 알린다.
def run_order(node, flow, order: Order, do_return):
    logger = node.get_logger()
    try:
        flow.run(order, do_return=do_return)
    except EStop:
        logger.error('비상 정지로 주문 중단. 주변을 확인하고 GUI 에서 해제한 뒤 다시 주문한다')
        while node.estop.is_set() and rclpy.ok():           # 해제될 때까지 새 주문을 받지 않는다
            time.sleep(0.2)
        node.report('IDLE', 0, 0, '비상 정지로 중단됨. 판 위 큐브를 치우고 다시 주문하세요')
    except Exception as e:       # 로봇 오류, 티칭·모델 누락 등
        logger.error(f'주문 중단: {e}')
        node.conveyor('X')
        node.report('ERROR', flow.done, flow.total, f'{e}. 로봇을 확인하고 task_manager 를 다시 켜세요')
        raise


def main():
    rclpy.init()
    node = TaskManager()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    done = threading.Event()

    # 로봇 동작(블로킹)은 별도 스레드, ROS 콜백은 메인 스레드에서 돌린다 (설계서 4.3)
    def work():
        try:
            time.sleep(0.5)     # 퍼블리셔 연결 대기
            run(node)
        except Exception as e:
            node.get_logger().error(f'종료: {e}')
            time.sleep(2.0)     # ERROR 상태가 GUI 에 보일 시간
        finally:
            done.set()

    threading.Thread(target=work, daemon=True).start()
    try:
        while rclpy.ok() and not done.is_set():
            executor.spin_once(timeout_sec=0.1)
    except KeyboardInterrupt:
        if node.robot is not None:
            node.robot.stop()
    finally:
        try:
            node.conveyor('X')
            time.sleep(0.2)
        except Exception:
            pass
        if node.robot is not None:
            node.robot.close()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
