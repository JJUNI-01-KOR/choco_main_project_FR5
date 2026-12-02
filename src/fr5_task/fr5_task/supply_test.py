# 공급 단독 시험 (권오민). 상자 2 에서 주문한 색 큐브를 집어 판 2 탑에 쌓는다.
#
#   # 로봇·카메라 없이 흐름만 확인
#   ros2 run fr5_task supply_test --ros-args -p dry_run:=true -p color:=yellow -p count:=2
#
#   # 실물: 다른 터미널에서 vision_node 를 먼저 켠다 (카메라는 vision_node 가 연다)
#   ros2 run fr5_vision vision_node
#   # 스캔만: 스캔 자세로 가서 한 번 찍고 끝낸다 (집지 않음). GUI 를 켜 두면 상자 2 에 큐브가 뜬다 (12/01)
#   ros2 run fr5_task supply_test --ros-args -p scan_only:=true -p vel_move:=10.0
#   # 처음에는 집었다가 그 자리에 다시 내려놓기만 한다 (탑으로 가지 않음)
#   ros2 run fr5_task supply_test --ros-args -p color:=yellow -p count:=1 -p pick_only:=true -p vel_move:=10.0
#   # 상자 2 안에서 옮기기: 하나 집고 → 쥔 채 상자 2 를 다시 찍어 → 빈 곳 가운데에 놓는다 (판 2 로 가지 않음)
#   # color:=any 면 잡을 수 있는 큐브 중 아무거나 (주변이 가장 트인 것)
#   ros2 run fr5_task supply_test --ros-args -p color:=any -p relocate:=true -p vel_move:=10.0
#   # 집어서 탑에 쌓기
#   ros2 run fr5_task supply_test --ros-args -p color:=yellow -p count:=2
#   # 한 바퀴: 쌓은 뒤 Enter 를 받고 상자 2 를 찍어 빈 곳에 되돌린 다음 P_HOME 으로 (stack_cycle)
#   ros2 run fr5_task supply_test --ros-args -p color:=yellow -p count:=2 -p cycle:=true -p vel_move:=10.0
#   # 막힌 큐브를 밀어서 집기 (김예은의 밀기 정책을 상자 2 에 씀, supply_push.py). torch 가 필요해서 가상환경 파이썬으로 실행한다
#   ~/venvs/choco_yolo/bin/python -m fr5_task.supply_test --ros-args -p color:=yellow -p count:=1 -p cycle:=true \
#       -p push_model:=$HOME/choco_ws/models/push_policy.pt -p vel_move:=10.0
#
# 큐브가 모자라면 모자란 개수를 로그로 알려 주고 끝낸다 (그만큼 벨트에서 받는 것은 김찬중 파트).
# 집은 자리는 records/pick_history.json 에 남긴다. 회수(return_test)가 그 자리에 되돌려 놓을 때 쓴다.
# 결과는 records/날짜.csv 에 한 줄 남긴다 (state 는 M2_PICK).
import csv
import json
import math
import os
import threading
import time
from datetime import datetime
from types import SimpleNamespace

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Bool

from fr5_interfaces.srv import DetectCubes

from .conv_arrange import ConvArrange
from .points import Points
from .return_tray import ReturnTray
from .robot_io import DEFAULT_IP, EStop, RobotError, RobotIO, offset_pose
from .stack_cycle import run_stack_cycle
from .supply import Supply

HISTORY_FILE = os.path.join('records', 'pick_history.json')


class SupplyTest(Node):
    def __init__(self):
        super().__init__('supply_test')
        self.declare_parameter('color', 'yellow')       # 주문 색
        self.declare_parameter('count', 1)              # 주문 개수 (층 수, 1~3)
        self.declare_parameter('first_layer', 1)        # 첫 큐브를 놓을 층 (탑이 비어 있으면 1)
        self.declare_parameter('scan_only', False)      # true 면 스캔 자세에서 한 번 찍고 끝낸다 (집지 않음, GUI 표시 확인용)
        self.declare_parameter('pick_only', False)      # true 면 집었다가 그 자리에 다시 내려놓는다
        self.declare_parameter('relocate', False)       # true 면 집은 뒤 상자 2 를 다시 찍어 빈 곳에 옮겨 놓는다 (판 2 로 안 감)
        self.declare_parameter('push_model', '')        # 밀기 정책 모델 경로. 주면 막힌 큐브를 밀어서 집는다 (torch 필요)
        self.declare_parameter('cycle', False)          # true 면 쌓은 뒤 상자 2 로 회수까지 한다 (pick_only 와 같이 못 씀)
        self.declare_parameter('dry_run', False)        # true 면 로봇 없이 로그만, 카메라도 가짜
        self.declare_parameter('vel_move', 0.0)         # 0 이면 points.yaml 의 값
        self.declare_parameter('ip', DEFAULT_IP)
        self.declare_parameter('points_file', '')
        self.robot = None
        self.client = self.create_client(DetectCubes, '/detect_cubes')
        self.create_subscription(Bool, '/emergency_stop', self.on_estop, 10)

    # 비상 정지 토픽이 오면 로봇을 바로 멈춘다.
    def on_estop(self, msg):
        if msg.data and self.robot is not None:
            self.robot.stop()

    # vision_node 에 상자 2 큐브 목록을 묻는다. 답이 없으면 None.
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


# dry_run 용 가짜 카메라: 주문 색 큐브 두 개와 다른 색 하나가 보인다고 답한다.
def fake_detect(color):
    def detect():
        cube = lambda label, x, y: SimpleNamespace(label=label, x=x, y=y, z=390.0, yaw=10.0,      # noqa: E731
                                                   grip_ok_0=True, grip_ok_90=True)
        return [cube(color, -40.0, 0.0), cube(color, 40.0, 30.0), cube('red' if color != 'red' else 'blue', 0.0, -60.0)]
    return detect


# 공급을 한 번 돌린다. 로봇 동작이 블로킹이라 별도 스레드에서 부른다.
def run(node):
    log = node.get_logger().info
    color = node.get_parameter('color').value
    count = node.get_parameter('count').value
    dry_run = node.get_parameter('dry_run').value
    pick_only = node.get_parameter('pick_only').value
    pts = Points(node.get_parameter('points_file').value or None)

    robot = RobotIO(pts, ip=node.get_parameter('ip').value, dry_run=dry_run, log=log)
    vel_move = node.get_parameter('vel_move').value
    if vel_move > 0:
        robot.vel_move = float(vel_move)
        robot.vel_cap = float(vel_move)     # 구간별 속도(VEL_*)도 이 값을 넘지 않게 한다 (return_tray.speed)
    node.robot = robot
    robot.connect()

    # 쌓기는 김찬중 파트의 함수를 그대로 부른다 (설계서 9.2). 벨트는 쓰지 않는다
    arrange = ConvArrange(robot, pts, wait_arrived=lambda timeout: False, log=log)
    pusher = None
    push_model = node.get_parameter('push_model').value
    if push_model:
        from .supply_push import SupplyPush     # torch 를 불러오므로 밀기를 켤 때만
        pusher = SupplyPush(robot, pts, os.path.expanduser(push_model), log=log)
    supply = Supply(robot, pts, detect=fake_detect(color) if dry_run else node.detect,
                    stack=None if pick_only else arrange._place_on_stack, log=log, pusher=pusher)
    if dry_run and pts.get('BOX2_CAM_A') is None:
        log('[dry_run] 카메라 변환값이 아직 없어 시험용 값으로 돌린다')
        pts._flat.update(BOX2_CAM_A=[[0.0, -1.0], [-1.0, 0.0]], BOX2_CAM_T=[0.0, 0.0],
                         GRIP_AXIS_DEG=0, GRIP_TURN_SIGN=1)

    # scan_only: 스캔 자세에서 한 번 찍어 본 큐브를 적고 끝낸다. 결과는 supply.scan 이 /task/scan 으로도 내보낸다
    if node.get_parameter('scan_only').value:
        seen = supply.scan('P_SCAN_BOX2_0')
        if seen is None:
            log('카메라에서 답이 없음')
            return
        log(f'스캔만: 상자 2 에 큐브 {len(seen)}개')
        for t in seen:
            log(f'  {t.label}: ({t.x:.1f}, {t.y:.1f}), 방향 {t.yaw:.1f}°' + ('' if t.graspable else ' (막힘)'))
        time.sleep(1.0)         # 알림이 GUI 로 나갈 시간
        return

    # pick_only: 집어서 접근 높이까지 든 뒤 그 자리에 다시 내려놓는다
    def put_back(layer):
        here = robot.tcp_pose()
        down = offset_pose(here, dz=-float(pts.get('APPROACH_OFFSET', 80.0)))
        robot.movel(down, vel=robot.vel_pick, what='다시 내려놓기')
        robot.open()
        robot.movel(here, vel=robot.vel_pick, what='위로')
    if pick_only:
        supply._hand_over = put_back

    # relocate: 집은 큐브를 쥔 채 상자 2 를 다시 찍어 빈 곳 가운데에 놓는다. 놓을 곳을 못 정하면 집었던 자리에 도로 놓는다
    relocate = node.get_parameter('relocate').value
    tray = ReturnTray(robot, pts, log=log)

    def move_in_box(layer):
        here = robot.tcp_pose()                     # 집은 자리 위 (큐브를 쥔 채)

        def look():
            cubes = supply.scan('P_SCAN_BOX2_0')
            if cubes is None:
                return None
            log(f'상자 2 에 큐브 {len(cubes)}개가 보임 (큐브를 쥔 채 찍음)')
            return [(c.x, c.y) for c in cubes]
        status = tray.drop_held_in_box2(look, back=here[:2])
        if status != 'OK':
            log(f'놓을 자리를 정하지 못함 ({status}) → 집었던 자리에 도로 놓는다')
            robot.movel(here, what='집었던 자리 위')
            put_back(layer)
    if relocate:
        if pick_only or node.get_parameter('cycle').value:
            raise ValueError('relocate 는 pick_only, cycle 과 같이 쓸 수 없다')
        supply._hand_over = move_in_box

    # color:=any : 한 번 찍어서 잡을 수 있는 큐브 중 주변이 가장 트인 것의 색을 주문 색으로 삼는다
    if color == 'any':
        seen = supply.scan('P_SCAN_BOX2_0')
        free = [t for t in (seen or []) if t.graspable]
        if not free:
            log('잡을 수 있는 큐브가 보이지 않음 (전부 막혔거나 카메라 답 없음)')
            return
        gap = lambda t: min((math.hypot(o.x - t.x, o.y - t.y) for o in seen if o is not t), default=1e9)   # noqa: E731
        color = max(free, key=gap).label
        log(f'color:=any → {color} 을(를) 집는다')

    first_layer = node.get_parameter('first_layer').value
    cycle = None
    if node.get_parameter('cycle').value:
        if pick_only:
            raise ValueError('cycle 과 pick_only 는 같이 쓸 수 없다')
        log(f'한 바퀴 시작: {color} {count}개 쌓고 회수, 이동 속도 {robot.vel_move:.0f}%')
        cycle = run_stack_cycle(supply, ReturnTray(robot, pts, log=log), [color] * count,
                                first_layer=first_layer, log=log)
        result = cycle.supplied
    else:
        log(f'공급 시작: {color} {count}개, 이동 속도 {robot.vel_move:.0f}%' + (' (집었다 놓기만)' if pick_only else ''))
        result = supply.supply([color] * count, first_layer=first_layer)
    write_log(color, count, result)
    # 집은 자리 기록은 실제로 탑에 쌓았을 때만 남긴다 (옮겨 놓았거나 dry_run 이면 회수가 쓸 수 없는 값이다)
    if not pick_only and not relocate and not dry_run and result.pick_history:
        os.makedirs('records', exist_ok=True)
        with open(HISTORY_FILE, 'w') as f:
            json.dump(result.pick_history, f)
    if result.ok:
        log(f'공급 끝: {result.placed}개 넘김, 모자란 개수 {result.shortage}, 밀기 {result.pushes}회, 다시 잡기 {result.retries}회, '
            f'{result.duration_s:.1f}초')
    else:
        log(f'공급 중단: {result.status}, 넘긴 개수 {result.placed}, 다시 잡기 {result.retries}회')
    if cycle is not None:
        back = cycle.returned
        if back is None:
            log(f'회수하지 않음: {cycle.note}')
        elif back.ok:
            log(f'회수 끝: {back.returned} 순서로 {back.duration_s:.1f}초, 다시 잡기 {back.retries}회')
        else:
            log(f'회수 중단: {back.status}, 되돌린 것 {back.returned}')


# records/날짜.csv 에 결과 한 줄을 남긴다 (stack_test 와 같은 열).
def write_log(color, count, result):
    os.makedirs('records', exist_ok=True)
    path = os.path.join('records', datetime.now().strftime('%Y-%m-%d') + '.csv')
    new = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(['time', 'mode', 'state', 'target', 'success', 'retry', 'duration_s', 'note'])
        writer.writerow([datetime.now().isoformat(timespec='seconds'), 2, 'M2_PICK', f'{color}x{count}',
                         int(result.ok and result.shortage == 0), result.retries, f'{result.duration_s:.1f}',
                         f'{result.status} placed{result.placed} short{result.shortage} blocked{result.blocked}'])


def main():
    rclpy.init()
    node = SupplyTest()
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


if __name__ == '__main__':
    main()
