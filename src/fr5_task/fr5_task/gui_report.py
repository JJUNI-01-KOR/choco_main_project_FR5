# GUI 3D 화면에 큐브를 띄우기 위한 알림 (권오민, 12/01).
#
# 스캔 결과를 /task/scan 으로 내보낸다. GUI(fr5_gui.gui_node)가 받아 상자 안에 큐브를 그린다.
# 형식은 fr5_gui.cube_tracker.parse_scan 과 같다:
#   {"area": "box2", "cubes": [{"label": "yellow", "x": -203.0, "y": -536.0, "z": 10.7, "yaw": 0.0}]}
#   좌표는 로봇 base 기준 mm (큐브 중심), yaw 는 큐브가 z 축으로 돈 각도 [deg].
#   글자 큐브는 큐브의 +Y 쪽이 글자 위다 (fr5_gui.robot_view.glyph_image). 글자 위쪽이 base 에서 향하는 각도가 u 면 yaw = u - 90.
#
# 카메라와 로봇은 한 프로세스만 쓸 수 있어서, 스캔을 한 그 프로세스(task_manager, supply_test) 안에서 내보낸다.
# 그 프로세스의 노드를 넘겨받지 않아도 되게 여기서 퍼블리셔만 가진 작은 노드를 따로 만든다.
# rclpy 가 켜져 있지 않으면(pytest, 보정 스크립트) 아무 일도 하지 않는다.
import json

_node = None
_scan_pub = None


# 퍼블리셔를 만든다. 반환: 내보낼 수 있는지.
# 스캔보다 먼저(Supply 를 만들 때) 불러 둔다. 만들자마자 보내면 GUI 와 연결되기 전이라 첫 알림이 버려진다.
def start():
    global _node, _scan_pub
    if _node is not None:
        return True
    try:
        import rclpy
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String
        if not rclpy.ok():
            return False
        node = rclpy.create_node('gui_report')
        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        _scan_pub = node.create_publisher(String, '/task/scan', reliable)
        _node = node
        return True
    except Exception:       # rclpy 없음, 초기화 전 등. 화면 표시용이라 작업을 멈추지 않는다
        return False


# area 구역('box1', 'box2')의 스캔 결과를 내보낸다. 반환: 내보냈는지.
# cubes: label, x, y, yaw 를 가진 것들 (supply.Target). z: 큐브 중심 높이 [mm, base 기준].
# yaw: 큐브에서 각도 [deg] 를 꺼내는 함수. 안 주면 큐브의 yaw 값 (없으면 0).
def scan(area, cubes, z=0.0, yaw=None):
    if not start():
        return False
    from std_msgs.msg import String
    items = [{'label': str(c.label), 'x': float(c.x), 'y': float(c.y), 'z': float(z),
              'yaw': float(yaw(c) if yaw else getattr(c, 'yaw', 0.0))} for c in cubes]
    try:
        _scan_pub.publish(String(data=json.dumps({'area': area, 'cubes': items})))
    except Exception:
        return False
    return True
