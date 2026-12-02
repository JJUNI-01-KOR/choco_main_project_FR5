"""벨트 끝 집기 + 탑 쌓기 단독 시험 (카메라 보정 없이, 티칭값만으로).

사용법
  # 로봇 없이 흐름만 확인
  ros2 run fr5_task stack_test --ros-args -p dry_run:=true -p fake_conveyor:=true

  # 실물: conveyor_node를 먼저 켜고, 큐브는 사람이 벨트 시작에 올린다
  ros2 run fr5_conveyor conveyor_node
  ros2 run fr5_task stack_test --ros-args -p layers:=1

매 큐브마다 Enter를 누르면 벨트가 돌고, 끝단에서 멈춘 큐브를 집어 탑에 쌓는다.
벨트 가동부터 도착까지 걸린 시간으로 벨트 속도도 같이 계산해 보여준다.
결과는 records/날짜.csv 에 한 줄씩 남긴다 (Git 제외 폴더).
남길 시험 결과는 docs/tests/data/T-NN_*.csv 로 복사해서 커밋한다.
"""
import csv
import os
import threading
import time
from datetime import datetime

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Bool, String

from .conv_arrange import ConvArrange
from .points import Points
from .robot_io import DEFAULT_IP, EStop, RobotError, RobotIO


class StackTest(Node):
    def __init__(self):
        super().__init__('stack_test')
        self.declare_parameter('layers', 1)
        self.declare_parameter('color', '')     # 주문 색. 주면 그 색만 쌓고 나머지는 상자 2 로
        self.declare_parameter('use_camera', False)   # true 면 벨트 끝에서 D435 로 위치 보정
        self.declare_parameter('dry_run', False)
        self.declare_parameter('fake_conveyor', False)
        self.declare_parameter('ip', DEFAULT_IP)
        self.declare_parameter('points_file', '')
        self.declare_parameter('home_first', True)

        self.arrived = threading.Event()
        self.estop = threading.Event()
        self.t_start = 0.0      # 벨트 가동(S) 시각
        self.t_arrive = 0.0     # 끝단 도착 시각
        self.robot = None

        self.cmd_pub = self.create_publisher(String, '/conveyor/cmd', 10)
        self.create_subscription(Bool, '/conveyor/sensor', self.on_sensor, 10)
        self.create_subscription(Bool, '/emergency_stop', self.on_estop, 10)

    def on_sensor(self, msg):
        if msg.data and not self.arrived.is_set():
            self.t_arrive = time.monotonic()
            self.arrived.set()

    def on_estop(self, msg):
        if msg.data:
            self.estop.set()
            self.arrived.set()          # 기다리는 중이면 깨운다
            if self.robot is not None:
                self.robot.stop()

    def conveyor(self, cmd):
        self.cmd_pub.publish(String(data=cmd))

    def wait_arrived(self, timeout):
        got = self.arrived.wait(timeout)
        return got and not self.estop.is_set()


def make_corrector(node, pts, log):
    """use_camera:=true 면 벨트 끝 보정 함수를 만든다. 아니면 None (티칭값만 사용).

    돌려주는 함수의 .stack_fix 는 탑 정렬 보정(correct_stack, 12/01)이다. STACK_FIX 가 false 면 None.

    단독 시험용으로 여기서 D435 를 직접 연다. 전체 시스템에서는 vision_node 가 맡는다.
    """
    if not node.get_parameter('use_camera').value:
        return None
    import numpy as np
    import pyrealsense2 as rs
    from fr5_vision.color_detector import HSV_SETS
    from fr5_vision.conv_end_locator import correct, cube_color, find_cube

    # 색 + depth(탑 정렬 보정용, 12/01). 주문 흐름(order_vision)과 같은 도우미·같은 설정 순서로 연다
    # USB 3.0 에 꽂아 30 fps 로 연다 (12/01). 30 fps 로 프레임이 안 오면(USB 2.0) 15 fps 로 내려간다
    from fr5_vision.d435 import D435
    cam = D435(profiles=[(848, 480, 30), (848, 480, 15)], log=log)
    pipe, align, K = cam.pipe, cam.align, cam.K
    depth_scale = cam.scale * 1000.0        # 값 → mm
    profile = pipe.get_active_profile()
    # 색 범위(HSV_SETS['conv'])는 고정 노출·화이트밸런스로 잰 값이라 카메라도 같은 값으로 고정한다 (11/24)
    sensor = profile.get_device().first_color_sensor()
    sensor.set_option(rs.option.enable_auto_exposure, 0)
    sensor.set_option(rs.option.enable_auto_white_balance, 0)
    sensor.set_option(rs.option.exposure, float(pts.get('CONV_CAM_EXPOSURE', 65.0)))
    sensor.set_option(rs.option.white_balance, float(pts.get('CONV_CAM_WB', 5500.0)))
    target = pts['CONV_END_TARGET_PX']
    mm_per_px = float(pts['CONV_END_MM_PER_PX'])
    sign_x = float(pts.get('CONV_END_SIGN_X', 1))
    sign_y = float(pts.get('CONV_END_SIGN_Y', -1))
    limit = float(pts.get('CONV_END_MAX_FIX_MM', 15.0))
    log('D435 벨트 끝 보정 사용')

    def correct_pick():
        time.sleep(0.3)                     # 로봇이 멈춘 뒤 흔들림이 가라앉을 시간
        for _ in range(15):                 # 버퍼에 남은 옛 프레임 버리기
            pipe.wait_for_frames()
        img = np.asanyarray(pipe.wait_for_frames().get_color_frame().get_data())
        found = find_cube(img, near=target)
        correct_pick.last_color = cube_color(img, found, HSV_SETS['conv']) if found is not None else None
        log(f'벨트 끝 색: {correct_pick.last_color}')
        fix = correct(img, target, mm_per_px, sign_x=sign_x, sign_y=sign_y)
        if fix is None:
            return None
        dx, dy, drz = fix
        if abs(dx) > limit or abs(dy) > limit:
            log(f'보정값이 너무 큼 ({dx:.1f}, {dy:.1f}) mm → 무시하고 티칭값 사용')
            return None
        if not pts.get('CONV_END_USE_YAW', False):
            drz = 0.0
        return dx, dy, drz

    correct_pick.last_color = None

    def correct_stack(layer):
        from fr5_vision.stack_height import stack_top
        from .stack_fix import stack_fix
        try:
            time.sleep(0.3)
            for _ in range(10):
                pipe.wait_for_frames()
            frames, img = [], None
            for _ in range(7):
                fr = align.process(pipe.wait_for_frames())
                img = np.asanyarray(fr.get_color_frame().get_data())
                d = np.asanyarray(fr.get_depth_frame().get_data()).astype(np.float32) * depth_scale
                frames.append(np.where(d > 0, d, np.nan))
            roi = tuple(pts.get('STACK_DEPTH_ROI', [150, 120, 848, 480]))
            top = stack_top(np.nanmedian(np.stack(frames), axis=0), K, bgr=img, roi=roi)
        except Exception as e:      # 큐브를 쥔 채 죽지 않게: 못 찍으면 티칭값으로 놓는다
            log(f'{layer}층 보정 찍기 실패: {e}')
            return None
        if top is not None:
            log(f'{layer}층 아래 윗면 ({top["by"]}): 중심 ({top["center_mm"][0]:.1f}, {top["center_mm"][1]:.1f}) mm, '
                f'회전 {top["yaw"]:.1f}°, 높이 {top["height"]:.0f} mm')
        return stack_fix(top, layer, pts, log=log)

    correct_pick.stack_fix = correct_stack if pts.get('STACK_FIX', True) else None
    return correct_pick


def run(node):
    log = node.get_logger().info
    layers = node.get_parameter('layers').value
    dry_run = node.get_parameter('dry_run').value
    fake = node.get_parameter('fake_conveyor').value
    pts = Points(node.get_parameter('points_file').value or None)

    robot = RobotIO(pts, ip=node.get_parameter('ip').value, dry_run=dry_run, log=log)
    node.robot = robot
    robot.connect()

    corrector = make_corrector(node, pts, log)
    want = (node.get_parameter('color').value or '').strip().lower()
    if want and corrector is None:
        raise RuntimeError('color 를 주려면 use_camera:=true 가 필요하다 (색은 카메라로 본다)')
    arrange = ConvArrange(robot, pts, wait_arrived=node.wait_arrived,
                          stop_conveyor=lambda: node.conveyor('X'),
                          correct_pick=corrector,
                          correct_stack=getattr(corrector, 'stack_fix', None),
                          read_color=(lambda: corrector.last_color) if corrector is not None else None,
                          log=log)

    if node.get_parameter('home_first').value:
        robot.move_point('P_HOME')

    stacked = 0
    tries = 0
    max_tries = layers + int(pts.get('CONV_MAX_OTHER', 6))    # 다른 색을 이만큼까지 걸러낸다
    if want:
        input(f'\n주문: {want} {layers}개. 벨트에 큐브를 7 cm 이상 띄워 올리고 Enter (그만하려면 Ctrl+C) ')
    while stacked < layers and tries < max_tries:
        tries += 1
        layer = stacked + 1
        if not want:
            input(f'\n[{layer}/{layers}층] 큐브를 벨트 시작 위치에 올리고 Enter (그만하려면 Ctrl+C) ')
        node.arrived.clear()
        node.t_start = time.monotonic()
        node.conveyor('S')
        if fake:
            threading.Timer(1.0, lambda: node.on_sensor(Bool(data=True))).start()

        result = arrange.pick_and_stack(layer, end_at_box=False, want=want or None)
        write_log(layer, result)

        if result.status == 'OTHER':
            log(f'주문 색이 아님 ({result.color or "판정 못 함"}) → 상자 2 에 넣음. 다음 큐브를 부른다')
        elif result.ok:
            stacked += 1
            log(f'{layer}층 완료: {result.color or "색 안 봄"}, {result.duration_s:.1f}초, 재시도 {result.retries}회, '
                f'벨트 도착까지 {node.t_arrive - node.t_start:.2f}초')
        else:
            log(f'{layer}층 실패: {result.status} (재시도 {result.retries}회)')
            break
    if want:
        log(f'주문 {want} {layers}개 중 {stacked}개 쌓음 (큐브 {tries}개 처리)')

    # 어디서 끝났든 판 2 위로는 관절 이동으로 간다 (벨트 끝에서 직선으로 가면 관절 한계에 걸린다)
    robot.move_point('P_STACK2_VIA' if pts.get('P_STACK2_VIA') is not None else 'P_STACK2_PICKUP')
    log('시험 끝. 탑은 그대로 둠 (회수는 권오민 파트)')


def write_log(layer, result):
    os.makedirs('records', exist_ok=True)
    path = os.path.join('records', datetime.now().strftime('%Y-%m-%d') + '.csv')
    new = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(['time', 'mode', 'state', 'target', 'success', 'retry', 'duration_s', 'note'])
        writer.writerow([datetime.now().isoformat(timespec='seconds'), 2, 'M2_STACK', f'layer{layer}',
                         int(result.ok), result.retries, f'{result.duration_s:.1f}', result.status])


def main():
    rclpy.init()
    node = StackTest()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    done = threading.Event()

    # 로봇 동작(블로킹)은 별도 스레드, ROS 콜백은 메인 스레드에서 돌린다 (설계서 4.3)
    def work():
        try:
            time.sleep(0.5)     # 퍼블리셔 연결 대기
            run(node)
        except EStop:
            node.get_logger().error('비상 정지로 중단')
        except RobotError as e:
            node.get_logger().error(f'로봇 오류: {e}')
        except Exception as e:
            node.get_logger().error(f'오류: {e}')
        finally:
            done.set()

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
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
