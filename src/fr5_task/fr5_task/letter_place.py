"""김예은 파트: 쥐고 있는 글자 큐브를 한 좌표에 글자가 정면으로 서게 내려놓기.

letter_pick 이 큐브를 쥔 채 접근 높이에서 끝나면, 그 자리에서
  똑바로 올라감 → 관절 이동으로 (x, y) 위까지 가며 손목을 place_rz 로 돌림 → 천천히 내려감
  → 천천히 열기 → 똑바로 올라감
놓을 때 손목 각도 place_rz 는 집을 때 정해진다 (letter_pose.plan_grasp 의 plan.place_rz):
  글자 위쪽이 놓은 뒤 LETTER_UP_DEG 방향이 되도록, 집은 손목 각도와 짝이 되는 값이다.
이 파일은 ROS 를 모른다. 목적지의 높이 z 는 "큐브를 쥔 채 바닥에 닿을 때까지 내린 뒤 1~2 mm 올린" 값이다
(P_SLOT1_1 처럼 큐브를 물려 티칭한 점의 z).
"""
from .letter_pose import angle_diff, upright_after_place
from .robot_io import offset_pose

TRAVEL_Z_DEFAULT = 250.0       # 큐브를 쥐고 옆으로 옮길 때 TCP 높이 [mm]. 상자 벽·판·큐브보다 충분히 높게


class LetterPlace:
    def __init__(self, robot, points, log=print):
        self.robot = robot
        self.pts = points
        self.log = log
        ref = points.pose('P_SLOT1_1')
        self.orient = (ref[3], ref[4])          # 손끝이 아래를 보는 자세 (rx, ry)

    def _pose(self, x, y, z, rz):
        return [x, y, z, self.orient[0], self.orient[1], rz]

    def expected_up_deg(self, up_base_deg, grasp_rz, place_rz):
        """집을 때 글자 위쪽이 up_base_deg 였다면 놓은 뒤 글자 위쪽 base 각도 (시험·표시용)."""
        return upright_after_place(up_base_deg, grasp_rz, place_rz)

    def place(self, x, y, z, place_rz, here=None, back_to=None):
        """(x, y, z) 에 place_rz 손목으로 내려놓는다. here: 지금 TCP 자세 (없으면 로봇에서 읽음).

        back_to: 다 놓은 뒤 돌아갈 관절 점 이름 (예: 'P_SCAN_BOX1_0'). 없으면 위에서 끝낸다.
        """
        here = list(here) if here is not None else self.robot.tcp_pose()
        travel_z = float(self.pts.get('PLACE_TRAVEL_Z', TRAVEL_Z_DEFAULT))
        self.log(f'놓기: ({x:.1f}, {y:.1f}, z {z:.1f}), 손목 {place_rz:.1f}°, 이동 높이 z {travel_z:.0f}')
        # 1) 쥔 자리에서 똑바로 올라가 손목 방향 그대로 이동 높이로
        up = self._pose(here[0], here[1], travel_z, here[5])
        self.robot.movel(up, vel=self.pts.get('VEL_LIFT', self.robot.vel_pick), what='놓기: 쥔 채 올라감')
        # 2) 목적지 위로 옆 이동하면서 손목을 놓는 각도로 돌림
        over = self._pose(x, y, travel_z, place_rz)
        #    직선 이동은 J6 가 한계를 넘는 경우가 있어(err 185, 11/26 실물) 관절 이동으로 간다
        self.robot.movej_to_pose(over, self.pts.joints('P_SCAN_PLATE1'),
                                 vel=self.pts.get('VEL_CARRY'), what='놓기: 목적지 위로')
        # 3) 천천히 내려가 놓는 높이로
        down = self._pose(x, y, z, place_rz)
        self.robot.movel(down, vel=self.pts.get('VEL_PLACE_DOWN', self.robot.vel_pick), what='놓기: 내려감')
        # 4) 천천히 열고 똑바로 올라감
        self.robot.gripper(self.pts.get('PLATE_OPEN_PCT', self.pts['GRIP_OPEN_PCT']),
                           speed=self.pts.get('PLACE_OPEN_SPEED_PCT', 10), what='gripper open')
        self.robot.movel(offset_pose(down, dz=travel_z - z), vel=self.pts.get('VEL_PLACE_UP', self.robot.vel_pick),
                         what='놓기: 올라감')
        if back_to:
            self.robot.move_point(back_to, vel=self.pts.get('VEL_RETURN'))
        return down
