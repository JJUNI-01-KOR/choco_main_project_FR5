"""conveyor_node: 아두이노(USB 시리얼) ↔ ROS 토픽 중계 (설계서 4.2, 8.5).

구독  /conveyor/cmd     std_msgs/String  "S" 가동, "X" 정지
      /emergency_stop   std_msgs/Bool    true 면 즉시 정지
발행  /conveyor/sensor  std_msgs/Bool    true = 끝단 도착 (벨트는 아두이노가 이미 멈춤)

실행  ros2 run fr5_conveyor conveyor_node --ros-args -p port:=/dev/ttyACM0
시험  ros2 topic pub --once /conveyor/cmd std_msgs/String "{data: S}"
      ros2 topic echo /conveyor/sensor
"""
import time

import rclpy
import serial
from rclpy.node import Node
from std_msgs.msg import Bool, String

from .conveyor_link import ConveyorLink


class ConveyorNode(Node):
    def __init__(self):
        super().__init__('conveyor_node')
        self.declare_parameter('port', '/dev/ttyACM0')
        self.declare_parameter('baud', 115200)
        port = self.get_parameter('port').value
        baud = self.get_parameter('baud').value

        self.sensor_pub = self.create_publisher(Bool, '/conveyor/sensor', 10)

        self.serial = serial.Serial(port, baud, timeout=0.2)
        time.sleep(2.0)     # 포트를 열면 아두이노가 리셋된다. 부팅을 기다린다
        self.link = ConveyorLink(
            self.serial,
            on_arrived=lambda: self.sensor_pub.publish(Bool(data=True)),
            on_warning=lambda text: self.get_logger().warn(text),
            log=lambda text: self.get_logger().info(text),
        )

        self.create_subscription(String, '/conveyor/cmd', self.on_cmd, 10)
        self.create_subscription(Bool, '/emergency_stop', self.on_estop, 10)
        self.get_logger().info(f'conveyor_node 시작: {port} @ {baud}')

    def on_cmd(self, msg):
        cmd = msg.data.strip().upper()
        if cmd not in ('S', 'X'):
            self.get_logger().warn(f'모르는 명령 무시: {msg.data!r}')
            return
        if cmd == 'S':
            self.sensor_pub.publish(Bool(data=False))   # 새로 출발: 도착 상태 해제
        self.link.send(cmd)

    def on_estop(self, msg):
        if msg.data:
            self.get_logger().warn('비상 정지 → 벨트 정지')
            self.link.send('X')

    def destroy_node(self):
        try:
            self.link.send('X')
            self.link.close()
            self.serial.close()
        except Exception:
            pass
        super().destroy_node()


def main():
    rclpy.init()
    node = ConveyorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
