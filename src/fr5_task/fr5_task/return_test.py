# 회수 단독 시험 (권오민). 판 2 의 탑을 위층부터 집어 상자 2 에 내려놓는다. 티칭값만 쓴다 (카메라 없음).
#
#   # 로봇 없이 흐름만 확인
#   ros2 run fr5_task return_test --ros-args -p dry_run:=true -p layers:=3
#
#   # 실물: 처음에는 1층짜리 탑으로, 속도를 낮춰서
#   ros2 run fr5_task return_test --ros-args -p layers:=1 -p vel_move:=10.0 -p step:=true
#   ros2 run fr5_task return_test --ros-args -p layers:=3
#   # 공급(supply_test)이 집었던 자리에 되돌려 놓기 (records/pick_history.json)
#   ros2 run fr5_task return_test --ros-args -p layers:=2 -p use_history:=true
#   # 상자 2 를 찍어 빈 곳에 놓기 (vision_node 가 켜져 있어야 한다. 넓은 곳이 모자라면 좁은 곳, 그것도 없으면 멈춘다).
#   # 바로 탑을 집고, 큐브를 든 채 상자 2 를 찍는다 (층마다)
#   ros2 run fr5_task return_test --ros-args -p layers:=3 -p scan:=true -p use_history:=true
#   # 판 1 에 배열된 RED1 을 상자 1 로 (P_BOX1_DROP 티칭이 있어야 한다)
#   ros2 run fr5_task return_test --ros-args -p word:=RED -p digit:="'1'" -p vel_move:=10.0 -p step:=true
#
# 탑 전체를 멈추지 않고 한 번에 되돌린다. step:=true 를 주면 층마다 Enter 를 눌러야 넘어간다.
# 결과는 records/날짜.csv 에 한 줄 남긴다 (stack_test 와 같은 파일, state 는 M2_RETURN, 글자는 M1_RETURN).
import csv
import json
import os
import threading
import time
from datetime import datetime

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Bool

from fr5_interfaces.srv import DetectCubes

from .points import Points
from .return_tray import ReturnTray
from .robot_io import DEFAULT_IP, EStop, RobotError, RobotIO
from .supply import Supply


class ReturnTest(Node):
    def __init__(self):
        super().__init__('return_test')
        self.declare_parameter('layers', 1)         # 지금 쌓여 있는 층 수
        self.declare_parameter('word', '')          # 주면 탑 대신 판 1 에 배열된 이 단어를 되돌린다 (예: RED)
        self.declare_parameter('digit', '')         # 같이 되돌릴 숫자 큐브 (예: '1'). 없으면 글자만
        self.declare_parameter('use_history', False)    # true 면 공급이 집었던 자리(records/pick_history.json)에 놓는다
        self.declare_parameter('scan', False)       # true 면 탑 회수 전에 상자 2 를 찍어 빈 곳을 골라 놓는다 (vision_node 필요)
        self.declare_parameter('step', False)       # true 면 층마다 Enter 를 기다린다 (처음 시험할 때)
        self.declare_parameter('dry_run', False)
        self.declare_parameter('vel_move', 0.0)     # 0 이면 points.yaml 의 값
        self.declare_parameter('ip', DEFAULT_IP)
        self.declare_parameter('points_file', '')
        self.robot = None
        self.client = self.create_client(DetectCubes, '/detect_cubes')
        self.create_subscription(Bool, '/emergency_stop', self.on_estop, 10)

    # 비상 정지 토픽이 오면 로봇을 바로 멈춘다.
    def on_estop(self, msg):
        if msg.data and self.robot is not None:
            self.robot.stop()

    # vision_node 에 상자 2 큐브 목록을 묻는다. 답이 없으면 None (supply_test 와 같은 방식).
    # 로봇 스레드에서 부른다. 응답은 메인 스레드(실행기)가 받아 준다.
    def detect(self):
        log = self.get_logger().warn
        if not self.client.wait_for_service(timeout_sec=3.0):
            log('/detect_cubes 서비스가 없음 (vision_node 가 켜져 있는지 확인)')
            return None
        done = threading.Event()
        future = self.client.call_async(DetectCubes.Request(area=DetectCubes.Request.BOX2, target=''))
        future.add_done_callback(lambda _: done.set())
        if not done.wait(10.0):
            log('/detect_cubes 응답 없음 (10초)')
            return None
        response = future.result()
        if not response.success:
            log(f'/detect_cubes 실패: {response.message}')
            return None
        return list(response.cubes)


# 상자 2 스캔 자세로 가서 찍고, 큐브 중심의 로봇 좌표 [(x, y)] 를 돌려준다. 카메라에서 답이 없으면 None.
# dry_run 은 카메라를 쓰지 않고 상자가 비어 있다고 본다.
def scan_box2(node, robot, pts, log):
    detect = (lambda: []) if robot.dry_run else node.detect
    targets = Supply(robot, pts, detect=detect, log=log).scan('P_SCAN_BOX2_0')
    if targets is None:
        return None
    log(f'상자 2 에 큐브 {len(targets)}개가 보임')
    return [(t.x, t.y) for t in targets]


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
        robot.vel_cap = float(vel_move)     # 구간별 속도(VEL_*)도 이 값을 넘지 않게 한다 (return_tray.speed)
    node.robot = robot
    robot.connect()
    word = node.get_parameter('word').value
    digit = str(node.get_parameter('digit').value)
    drop_xy = None
    if node.get_parameter('use_history').value:
        path = os.path.join('records', 'pick_history.json')
        if os.path.exists(path):
            drop_xy = json.load(open(path))
            log(f'집었던 자리 {len(drop_xy)}곳에 되돌려 놓는다')
        else:
            log(f'{path} 가 없어 P_BOX2_DROP 쪽 자리에 놓는다')
    what = f'글자 {word}{digit}' if word else f'{layers}층'
    log(f'회수 시작: {what}, 이동 속도 {robot.vel_move:.0f}%, 집기 속도 {robot.vel_pick:.0f}%')

    # step 이면 층마다 Enter 를 기다린다. q 를 넣으면 거기서 멈춘다.
    def confirm(layer):
        if not step:
            return True
        return input(f'\n[{layer}번] 집으려면 Enter, 그만하려면 q + Enter: ').strip().lower() != 'q'

    # scan 이면 시작 전 스캔 없이 바로 탑을 집고, 큐브를 든 채 상자 2 를 찍어 빈 곳을 고른다
    rescan = None
    if node.get_parameter('scan').value and not word:
        rescan = lambda: scan_box2(node, robot, pts, log)       # noqa: E731

    tray = ReturnTray(robot, pts, confirm=confirm, log=log)
    if word:
        result = tray.return_letters(word, digit)
    else:
        result = tray.return_stack(layers, drop_xy=drop_xy, rescan=rescan)
    write_log(f'{word}{digit}' if word else f'layers{layers}', 'M1_RETURN' if word else 'M2_RETURN', result)
    if result.ok:
        log(f'회수 끝: {result.returned} 순서로 {result.duration_s:.1f}초, 다시 잡기 {result.retries}회')
    else:
        failed = '-' if result.failed_layer is None else result.failed_layer
        log(f'회수 중단: {result.status}, 되돌린 것 {result.returned}, 못 잡은 것 {failed}')


# records/날짜.csv 에 결과 한 줄을 남긴다 (stack_test 와 같은 열).
def write_log(target, state, result):
    os.makedirs('records', exist_ok=True)
    path = os.path.join('records', datetime.now().strftime('%Y-%m-%d') + '.csv')
    new = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(['time', 'mode', 'state', 'target', 'success', 'retry', 'duration_s', 'note'])
        writer.writerow([datetime.now().isoformat(timespec='seconds'), 1 if state == 'M1_RETURN' else 2, state, target,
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
