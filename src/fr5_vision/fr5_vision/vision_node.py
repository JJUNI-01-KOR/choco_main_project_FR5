"""vision_node: D435 영상 처리. /detect_cubes 서비스 (설계서 4.1, 8.1).

영역(area)마다 맡은 사람이 검출 함수를 붙인다.
  BOX2, STACK2 : 색 큐브 검출 (권오민, 11/25). color_detector + box_scan
  BOX1, PLATE1 : 글자 검출 (김예은) - 아직 없음
  CONV_END     : 벨트 끝 보정 (김찬중, conv_end_locator.py) - 아직 없음

카메라는 이 노드가 혼자 연다 (D435 는 한 프로세스만 열 수 있다). 좌표는 카메라 기준 mm 로 돌려주고,
로봇 좌표로 바꾸는 일은 찍는 순간의 자세를 아는 task 쪽이 한다 (설계서 4.2).

  ros2 run fr5_vision vision_node
  ros2 service call /detect_cubes fr5_interfaces/srv/DetectCubes "{area: 2, target: ''}"
"""
import numpy as np
import rclpy
from rclpy.node import Node

from fr5_interfaces.msg import Cube
from fr5_interfaces.srv import DetectCubes

from .box_scan import grip_flags, merge_frames
from .color_detector import HSV_BOX, detect_colors

W, H, FPS = 848, 480, 30


class VisionNode(Node):
    def __init__(self):
        super().__init__('vision_node')
        # 색 범위(HSV_BOX)는 이 노출·화이트밸런스로 잰 값이다. 하나를 바꾸면 같이 다시 맞춘다 (11/24)
        self.declare_parameter('exposure', 65.0)
        self.declare_parameter('white_balance', 5500.0)
        self.declare_parameter('frames', 7)             # 한 번 부를 때 찍는 장수 (중앙값으로 합친다)
        self.declare_parameter('camera', True)          # false 면 카메라를 열지 않는다 (서비스는 실패로 답한다)
        self.pipe = None
        if self.get_parameter('camera').value:
            self.open_camera()
        # 영역 번호 → 검출 함수(target) -> Cube 목록
        self.handlers = {
            DetectCubes.Request.BOX2: self.detect_colors,
            DetectCubes.Request.STACK2: self.detect_colors,
        }
        self.create_service(DetectCubes, '/detect_cubes', self.on_detect)
        self.get_logger().info('vision_node 시작 (색 큐브: BOX2, STACK2)')

    # D435 를 연다. 컬러와 깊이를 같은 크기로 받고 깊이를 컬러에 맞춘다.
    def open_camera(self):
        import pyrealsense2 as rs
        pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
        cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
        profile = pipe.start(cfg)
        dev = profile.get_device()
        color = dev.first_color_sensor()
        color.set_option(rs.option.enable_auto_exposure, 0)
        color.set_option(rs.option.enable_auto_white_balance, 0)
        color.set_option(rs.option.exposure, float(self.get_parameter('exposure').value))
        color.set_option(rs.option.white_balance, float(self.get_parameter('white_balance').value))
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
        self.depth_mm = dev.first_depth_sensor().get_depth_scale() * 1000.0
        self.align = rs.align(rs.stream.color)
        for _ in range(30):                 # 노출이 자리 잡을 때까지 버린다
            pipe.wait_for_frames()
        self.pipe = pipe

    # 컬러에 맞춘 (bgr, depth[mm]) 한 쌍을 읽는다.
    def grab(self):
        frames = self.align.process(self.pipe.wait_for_frames())
        bgr = np.asanyarray(frames.get_color_frame().get_data()).copy()
        depth = np.asanyarray(frames.get_depth_frame().get_data()).astype(np.float32) * self.depth_mm
        return bgr, depth

    # 색 큐브 검출 (BOX2, STACK2). 여러 장을 찍어 큐브별 중앙값으로 합치고 잡기 판정을 붙인다.
    def detect_colors(self, target):
        for _ in range(10):                 # 버퍼에 남은 옛 프레임(로봇이 움직이던 때)을 버린다
            self.pipe.wait_for_frames()
        frames, depth = [], None
        for _ in range(int(self.get_parameter('frames').value)):
            bgr, depth = self.grab()
            frames.append(detect_colors(bgr, HSV_BOX, depth=depth, K=self.K))
        cubes = grip_flags(merge_frames(frames), depth, self.K)
        # 잡기 판정은 다른 색 큐브까지 보고 한 뒤에 target 색만 남긴다
        return [c for c in cubes if not target or c.label == target]

    def on_detect(self, request, response):
        handler = self.handlers.get(request.area)
        if handler is None:
            response.success = False
            response.message = f'area {request.area}: 아직 구현되지 않음'
            return response
        if self.pipe is None:
            response.success = False
            response.message = '카메라가 열려 있지 않음'
            return response
        try:
            cubes = handler(request.target)
        except Exception as e:              # 카메라 오류로 노드가 죽지 않게 한다
            response.success = False
            response.message = f'검출 실패: {e}'
            return response
        for c in cubes:
            response.cubes.append(Cube(label=c.label, x=float(c.x), y=float(c.y), z=float(c.z),
                                       yaw=float(c.yaw), confidence=float(c.confidence),
                                       grip_ok_0=bool(c.grip_ok_0), grip_ok_90=bool(c.grip_ok_90),
                                       blocked=[bool(b) for b in c.blocked]))
        response.success = True
        response.message = f'{len(cubes)}개'
        return response


def main():
    rclpy.init()
    node = VisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.pipe is not None:
            node.pipe.stop()
        node.destroy_node()
        rclpy.try_shutdown()
