"""vision_node 뼈대. /detect_cubes 서비스 자리만 잡아 둔다.

색 검출(권오민), 글자 검출(김예은), 벨트 끝 보정(김찬중, conv_end_locator.py)이 여기에 붙는다.
"""
import rclpy
from rclpy.node import Node

from fr5_interfaces.srv import DetectCubes


class VisionNode(Node):
    def __init__(self):
        super().__init__('vision_node')
        self.create_service(DetectCubes, '/detect_cubes', self.on_detect)
        self.get_logger().info('vision_node 시작 (검출 미구현)')

    def on_detect(self, request, response):
        response.success = False
        response.message = f'area {request.area}: 아직 구현되지 않음'
        return response


def main():
    rclpy.init()
    node = VisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
