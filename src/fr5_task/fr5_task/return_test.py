# 회수 단독 시험 (권오민). 판 2 의 탑을 위층부터 집어 상자 2 에 내려놓는다. 티칭값만 쓴다 (카메라 없음).
#
#   # 로봇 없이 흐름만 확인
#   ros2 run fr5_task return_test --ros-args -p dry_run:=true -p layers:=3
#
#   # 실물: 처음에는 1층짜리 탑으로, 속도를 낮춰서
#   ros2 run fr5_task return_test --ros-args -p layers:=1 -p vel_move:=10.0 -p step:=true
#   ros2 run fr5_task return_test --ros-args -p layers:=3
#
# 탑 전체를 멈추지 않고 한 번에 되돌린다. step:=true 를 주면 층마다 Enter 를 눌러야 넘어간다.
# 결과는 records/날짜.csv 에 한 줄 남긴다 (stack_test 와 같은 파일, state 는 M2_RETURN).
import csv
import os
import threading
import time
from datetime import datetime

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Bool

from .points import Points
from .return_tray import ReturnTray
from .robot_io import DEFAULT_IP, EStop, RobotError, RobotIO


class ReturnTest(Node):
    def __init__(self):
        super().__init__('return_test')
        self.declare_parameter('layers', 1)         # 지금 쌓여 있는 층 수
        self.declare_parameter('step', False)       # true 면 층마다 Enter 를 기다린다 (처음 시험할 때)
        self.declare_parameter('dry_run', False)
        self.declare_parameter('vel_move', 0.0)     # 0 이면 points.yaml 의 값
        self.declare_parameter('ip', DEFAULT_IP)
        self.declare_parameter('points_file', '')
        self.robot = None
        self.create_subscription(Bool, '/emergency_stop', self.on_estop, 10)

    # 비상 정지 토픽이 오면 로봇을 바로 멈춘다.
    def on_estop(self, msg):
        if msg.data and self.robot is not None:
            self.robot.stop()


# 회수를 한 번 돌린다. 로봇 동작이 블로킹이라 별도 스레드에서 부른다.
def run(node):
    log = node.get_logger().info
    layers = node.get_parameter('layers').value
    step = node.get_parameter('step').value
    pts = Points(node.get_parameter('points_file').value or None)

    robot = RobotIO(pts, ip=node.get_parameter('ip').value,
                    dry_run=node.get_parameter('dry_run').value, log=log)
    vel_move = node.get_parameter('vel_move').value
    if vel_move > 0:
        robot.vel_move = float(vel_move)
    node.robot = robot
    robot.connect()
    log(f'회수 시작: {layers}층, 이동 속도 {robot.vel_move:.0f}%, 집기 속도 {robot.vel_pick:.0f}%')

    # step 이면 층마다 Enter 를 기다린다. q 를 넣으면 거기서 멈춘다.
    def confirm(layer):
        if not step:
            return True
        return input(f'\n[{layer}층] 집으려면 Enter, 그만하려면 q + Enter: ').strip().lower() != 'q'

    result = ReturnTray(robot, pts, confirm=confirm, log=log).return_stack(layers)
    write_log(layers, result)
    if result.ok:
        log(f'회수 끝: {result.returned}층 순서로 {result.duration_s:.1f}초, 다시 잡기 {result.retries}회')
    else:
        log(f'회수 중단: {result.status}, 되돌린 층 {result.returned}, 못 잡은 층 {result.failed_layer or "-"}')


# records/날짜.csv 에 결과 한 줄을 남긴다 (stack_test 와 같은 열).
def write_log(layers, result):
    os.makedirs('records', exist_ok=True)
    path = os.path.join('records', datetime.now().strftime('%Y-%m-%d') + '.csv')
    new = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(['time', 'mode', 'state', 'target', 'success', 'retry', 'duration_s', 'note'])
        writer.writerow([datetime.now().isoformat(timespec='seconds'), 2, 'M2_RETURN', f'layers{layers}',
                         int(result.ok), result.retries, f'{result.duration_s:.1f}', result.status])


def main():
    rclpy.init()
    node = ReturnTest()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    done = threading.Event()

    # 로봇 동작(블로킹)은 별도 스레드, ROS 콜백은 메인 스레드에서 돌린다 (설계서 4.3)
    def work():
        try:
            time.sleep(0.5)
            run(node)
        except EStop:
            node.get_logger().error('비상 정지로 중단')
        except RobotError as e:
            node.get_logger().error(f'로봇 오류: {e}')
        except Exception as e:
            node.get_logger().error(f'오류: {e}')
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
        if node.robot is not None:
            node.robot.close()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
