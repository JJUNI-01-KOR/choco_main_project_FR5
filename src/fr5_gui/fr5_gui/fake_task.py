# 가짜 상태 머신 (권오민). 로봇 없이 GUI 를 시험할 때만 쓴다. 로봇은 건드리지 않는다.
#
# /task/command 로 주문을 받으면 실제 순서와 비슷하게 /task/status 를 흘려보내고,
# 단계마다 티칭된 스캔 자세 사이를 오가는 관절 각도를 /joint_states 로 내보낸다 (화면의 로봇이 움직인다).
# /emergency_stop 에 true 를 받으면 그 자리에서 멈추고, false(해제)를 받을 때까지 풀리지 않는다.
#
#   ros2 run fr5_gui fake_task
#   ros2 run fr5_gui fake_task --ros-args -p shortage:=1      # 색 큐브 1개가 모자란 상황
#   ros2 run fr5_gui fake_task --ros-args -p step_sec:=0.3    # 빨리 넘기기
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool

from fr5_interfaces.msg import TaskCommand, TaskStatus

JOINT_NAMES = ['j1', 'j2', 'j3', 'j4', 'j5', 'j6']
JOINT_SPEED = 60.0          # 가짜 로봇의 관절 속도 [deg/s]
TICK = 0.05                 # 관절 각도를 내보내는 주기 [s]

# 상태마다 가짜 로봇이 가 있을 자세 (points.yaml 의 관절값 점). 실제 동작과 같지는 않고 어디쯤인지만 보여준다.
STATE_POSE = {
    'IDLE': 'P_HOME', 'HOME': 'P_HOME',
    'M1_SCAN': 'P_SCAN_BOX1_0', 'M1_PUSH': 'P_SCAN_BOX1_0', 'M1_PICK': 'P_SCAN_BOX1_0',
    'M1_PLACE': 'P_SCAN_PLATE1', 'M1_VERIFY': 'P_SCAN_PLATE1', 'M1_FIX': 'P_SCAN_PLATE1',
    'M1_RETURN': 'P_SCAN_PLATE1',
    'M2_COUNT': 'P_SCAN_BOX2_0', 'M2_SCAN': 'P_SCAN_BOX2_0', 'M2_PUSH': 'P_SCAN_BOX2_0',
    'M2_PICK': 'P_SCAN_BOX2_0',
    'M2_WAIT_END': 'P_CONV_END_WAIT', 'M2_PICK_END': 'P_CONV_END_WAIT',
    'M2_STACK': 'P_SCAN_PLATE2', 'M2_VERIFY': 'P_SCAN_PLATE2', 'M2_RETURN': 'P_SCAN_PLATE2',
}


# 주문 하나가 지나갈 단계 목록 [(상태, 끝난 개수, 경고)] 을 만든다. shortage 는 벨트에서 받을 개수.
def plan_steps(letters, colors, shortage):
    steps, done = [], 0
    steps.append(('M1_SCAN', done, ''))
    for _ in letters:
        steps.append(('M1_PICK', done, ''))
        done += 1
        steps.append(('M1_PLACE', done, ''))
    steps.append(('M1_VERIFY', done, ''))
    steps.append(('M2_COUNT', done, ''))
    in_box = len(colors) - min(shortage, len(colors))
    for i, color in enumerate(colors):
        if i < in_box:
            steps += [('M2_SCAN', done, ''), ('M2_PICK', done, '')]
        else:
            warn = f'{color} {len(colors) - in_box}개 부족. 벨트에서 받는 중'
            steps += [('M2_WAIT_END', done, warn), ('M2_PICK_END', done, warn)]
        done += 1
        steps.append(('M2_STACK', done, ''))
    steps += [('M2_VERIFY', done, ''), ('M2_RETURN', done, ''), ('M1_RETURN', done, ''),
              ('HOME', done, ''), ('IDLE', done, '')]
    return steps


# 관절 각도를 목표 쪽으로 max_step [deg] 이내만 옮긴 값. 모든 관절이 같은 비율로 움직인다.
def step_toward(joints, target, max_step):
    diff = [t - j for j, t in zip(joints, target)]
    far = max(abs(d) for d in diff)
    if far <= max_step:
        return list(target)
    return [j + d * max_step / far for j, d in zip(joints, diff)]


# points.yaml 에서 STATE_POSE 에 쓰이는 관절값을 읽는다. 읽지 못하면 빈 dict (그때는 관절을 내보내지 않는다).
def load_poses(log):
    try:
        from fr5_task.points import Points
        pts = Points()
        return {name: pts.joints(name) for name in set(STATE_POSE.values())}
    except Exception as e:
        log.warn(f'points.yaml 을 읽지 못해 관절 각도는 내보내지 않는다: {e}')
        return {}


class FakeTask(Node):
    def __init__(self):
        super().__init__('fake_task')
        self.declare_parameter('shortage', 0)
        self.declare_parameter('step_sec', 0.8)
        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(TaskStatus, '/task/status', 10)
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.create_subscription(TaskCommand, '/task/command', self.on_command, reliable)
        self.create_subscription(Bool, '/emergency_stop', self.on_estop, reliable)
        self.poses = load_poses(self.get_logger())
        self.joints = list(self.poses.get('P_HOME', [0.0] * 6))
        self.steps = []
        self.total = 0
        self.current = ('IDLE', 0, '')
        self.since_step = 0.0
        self.create_timer(TICK, self.tick)
        self.get_logger().info('가짜 상태 머신 시작. 로봇은 움직이지 않는다')

    def on_command(self, msg):
        if self.current[0] != 'IDLE':
            self.get_logger().warn('작업 중이라 주문을 무시한다')
            return
        shortage = self.get_parameter('shortage').value
        self.steps = plan_steps(msg.letters, list(msg.stack_colors), shortage)
        self.total = len(msg.letters) + len(msg.stack_colors)
        self.since_step = 0.0
        self.get_logger().info(f'주문: {msg.letters} {list(msg.stack_colors)} (mode {msg.mode})')

    def on_estop(self, msg):
        if msg.data:
            self.steps = []
            self.current = ('ESTOP', self.current[1], '')
            self.get_logger().warn('비상 정지 받음')
        elif self.current[0] == 'ESTOP':
            self.current = ('IDLE', 0, '')
            self.total = 0
            self.get_logger().info('비상 정지 해제 받음. 대기로 돌아간다')

    # 가짜 로봇이 지금 상태의 자세에 도착했는지.
    def arrived(self):
        target = self.poses.get(STATE_POSE.get(self.current[0], ''))
        return target is None or max(abs(t - j) for j, t in zip(self.joints, target)) < 0.01

    # TICK 마다: 관절을 조금 움직이고, 도착했고 시간이 지났으면 다음 단계로 넘기고, 상태를 내보낸다.
    # ESTOP 중에는 남은 단계가 없어 해제를 받을 때까지 그대로 선다.
    def tick(self):
        target = self.poses.get(STATE_POSE.get(self.current[0], ''))
        if target is not None:              # ESTOP 은 목표 자세가 없어 그 자리에 선다
            self.joints = step_toward(self.joints, target, JOINT_SPEED * TICK)
        if self.steps:
            self.since_step += TICK
            if self.since_step >= self.get_parameter('step_sec').value and self.arrived():
                self.since_step = 0.0
                self.current = self.steps.pop(0)
        msg = TaskStatus()
        msg.state, msg.done, msg.warning = self.current
        msg.total = self.total
        self.pub.publish(msg)
        if self.poses:
            js = JointState()
            js.header.stamp = self.get_clock().now().to_msg()
            js.name = JOINT_NAMES
            js.position = [math.radians(j) for j in self.joints]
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
