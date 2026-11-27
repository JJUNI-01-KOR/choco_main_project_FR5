# vision_node 에 카메라 창을 붙인 것 (권오민, 11/27). vision_node.py 는 고치지 않고 그대로 물려받는다.
#
# 서비스(/detect_cubes)와 검출은 vision_node 와 똑같고, 창 하나를 더 띄운다.
#   왼쪽 : 지금 카메라 화면 (약 10 장/초)
#   오른쪽: 마지막으로 검출한 사진. 큐브마다 색 이름을 적고, 잡을 수 있으면 초록, 막혔으면 빨강 테두리
#
# 카메라는 한 프로그램만 열 수 있어서 vision_node 대신 이것을 켠다 (둘을 같이 켜지 않는다).
#   ros2 run fr5_vision vision_view
#   ros2 run fr5_vision vision_view --ros-args -p scale:=0.5      # 창 크기 (기본 0.75)
# 화면이 없는 곳(DISPLAY 없음)에서는 창 없이 vision_node 처럼 돈다.
import os
import time

import numpy as np
import rclpy

from .vision_node import VisionNode

WINDOW = 'FR5 camera  (left: live / right: last detection)'
VIEW_HZ = 10.0
GREEN, RED, WHITE, BLACK = (0, 200, 0), (0, 0, 255), (255, 255, 255), (0, 0, 0)


# 큐브 중심 (카메라 기준 mm) 을 사진 좌표 (u, v) 로 바꾼다.
def to_pixel(cube, K):
    z = max(float(cube.z), 1.0)
    return int(K[0][0] * cube.x / z + K[0][2]), int(K[1][1] * cube.y / z + K[1][2])


# 사진에 검출 결과를 그린다. 잡을 수 있는 큐브는 초록, 두 방향 다 막힌 큐브는 빨강.
def draw_cubes(bgr, cubes, K, note=''):
    import cv2
    vis = bgr.copy()
    for c in cubes:
        u, v = to_pixel(c, K)
        side = int(25.0 * K[0][0] / max(float(c.z), 1.0))           # 큐브 한 변 [px]
        color = GREEN if (c.grip_ok_0 or c.grip_ok_90) else RED
        box = cv2.boxPoints(((u, v), (side, side), float(c.yaw))).astype(int)
        cv2.polylines(vis, [box], True, color, 2)
        cv2.putText(vis, c.label, (u - side // 2, v - side // 2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 3)
        cv2.putText(vis, c.label, (u - side // 2, v - side // 2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLACK, 1)
    if note:
        cv2.putText(vis, note, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 4)
        cv2.putText(vis, note, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, BLACK, 2)
    return vis


class VisionView(VisionNode):
    def __init__(self):
        super().__init__()
        self.declare_parameter('scale', 0.75)       # 창에 보일 크기 비율
        self._shot = None                           # 검출에 쓴 마지막 사진
        self._result = None                         # 검출 결과를 그린 사진 (오른쪽)
        self.window = self.pipe is not None and bool(os.environ.get('DISPLAY'))
        if self.window:
            self.create_timer(1.0 / VIEW_HZ, self.show)
            self.get_logger().info('카메라 창을 띄운다 (왼쪽: 지금 화면, 오른쪽: 마지막 검출)')
        else:
            self.get_logger().info('카메라가 없거나 화면(DISPLAY)이 없어 창은 띄우지 않는다')

    # 검출에 쓰는 사진을 기억해 둔다 (오른쪽에 그릴 바탕).
    def grab(self):
        bgr, depth = super().grab()
        self._shot = bgr
        return bgr, depth

    # 검출은 vision_node 그대로. 결과를 사진에 그려 둔다.
    def detect_colors(self, target):
        cubes = super().detect_colors(target)
        if self.window and self._shot is not None:
            ok = sum(1 for c in cubes if c.grip_ok_0 or c.grip_ok_90)
            note = time.strftime('%H:%M:%S') + f'  {len(cubes)} cubes, {ok} graspable' + (f'  ({target})' if target else '')
            self._result = draw_cubes(self._shot, cubes, self.K, note)
        return cubes

    # 창을 한 번 새로 그린다 (타이머가 부른다). 창 때문에 노드가 죽지 않게 오류는 로그만 남기고 창을 끈다.
    def show(self):
        import cv2
        try:
            frame = self.pipe.wait_for_frames().get_color_frame()
            live = np.asanyarray(frame.get_data())
            right = self._result if self._result is not None else np.zeros_like(live)
            canvas = np.hstack([live, right])
            scale = float(self.get_parameter('scale').value)
            if scale != 1.0:
                canvas = cv2.resize(canvas, None, fx=scale, fy=scale)
            cv2.imshow(WINDOW, canvas)
            cv2.waitKey(1)
        except Exception as e:
            self.get_logger().warn(f'카메라 창을 그리지 못해 창을 끈다: {e}')
            self.window = False
            for timer in list(self.timers):
                timer.cancel()


def main():
    rclpy.init()
    node = VisionView()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.pipe is not None:
            node.pipe.stop()
        try:
            import cv2
            cv2.destroyAllWindows()
        except Exception:
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
