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


# area 구역('box1', 'box2', 'conv')의 스캔 결과를 내보낸다. 반환: 내보냈는지.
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


# 벨트 끝 보정 함수(order_vision.belt_fixer 가 만든 것)를 감싸, 찍을 때마다 본 큐브를 GUI 에 알리게 한다 (12/01).
# 벨트는 상자처럼 여러 개를 찍지 않는다: P_CONV_END_WAIT 에서 끝에 멈춘 큐브 하나의 색과 어긋난 양만 안다.
#   - 색을 봤으면 집는 점(P_CONV_END_PICK) + 보정값 (dx, dy) 자리에 그 색 큐브 하나를 'conv' 구역으로 보낸다.
#     보정값을 못 구했으면(None) 티칭한 집는 점에 띄운다 (로봇도 그 자리로 집으러 간다).
#   - 색을 못 봤으면 구역을 비운다 (앞서 띄운 큐브가 화면에 남지 않게).
# 돌려주는 값과 last_color 는 감싸기 전과 같다. 알림이 실패해도 작업은 그대로 간다.
# belt_fix 가 None 이면 None. send: 보내는 함수 (시험용. 안 주면 scan).
def belt_reporter(belt_fix, points, send=None):
    if belt_fix is None:
        return None
    from types import SimpleNamespace
    from .supply import CUBE_CENTER_Z
    send = send or scan
    start()     # 첫 큐브가 오기 전에 GUI 와 이어 둔다

    def fix_and_report():
        fix = belt_fix()
        fix_and_report.last_color = color = getattr(belt_fix, 'last_color', None)
        try:
            px, py, pz = points.pose('P_CONV_END_PICK')[:3]
            dx, dy, drz = fix if fix is not None else (0.0, 0.0, 0.0)
            cubes = [SimpleNamespace(label=color, x=px + dx, y=py + dy, yaw=drz)] if color else []
            send('conv', cubes, z=pz + CUBE_CENTER_Z)
        except Exception:       # 화면 표시용이라 작업을 멈추지 않는다
            pass
        return fix

    fix_and_report.last_color = getattr(belt_fix, 'last_color', None)
    return fix_and_report
