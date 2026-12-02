"""김예은 파트: 상자 1 에서 글자 큐브 하나 집기 (설계서 1장).

흐름 (큐브 하나)
  P_SCAN_BOX1_0 에서 촬영 → 로봇 좌표로 변환 → 필요한 글자 중 집을 큐브 고르기 (letter_select)
  → 열린 축에 따라 집는 계획 (letter_pose.plan_grasp)
     · 위·아래 면이 열림: 바로 집는다 (rz 하나)
     · 좌·우 면만 열림 : 그 방향으로 집어 P_REORIENT 에 같은 rz 로 내려놓고, 위·아래 면으로 다시 집는다
                          (P_REORIENT 는 판 1 위의 빈 자리여도 된다. 다시 집기에 실패하면 중단)
  → 접근점(Z_TRAY_PICK + APPROACH_OFFSET)으로 내려가 집기 → 올라와 파지 확인 (실패하면 다시 스캔, 최대 MAX_GRIP_RETRY)
집은 큐브를 쥔 채 접근 높이에서 끝난다. 놓기는 다음 단계(letter_arrange)가 한다.
pick_and_put_back 은 집어서 올렸다가 제자리에 내려놓는 시험용이다.

이 파일은 ROS 를 모른다 (supply.py, conv_arrange.py 와 같은 모양). 비전은 함수로 받는다.
  detect() -> [Seen] 또는 None : 지금 카메라에 보이는 글자 큐브 (fr5_vision/letter_scan.py, 카메라 기준 mm)
카메라 → 로봇 변환은 points.yaml 의 BOX1_CAM_A, BOX1_CAM_T (tools/calib/set_box1_cam.py). 없으면 움직이지 않는다.
"""
import time
from collections import Counter
from dataclasses import dataclass

from . import cam_map, gui_report
from .letter_layout import plate_to_base
from .letter_place import TRAVEL_Z_DEFAULT, LetterPlace
from .letter_pose import angle_diff, check_fingers_across_row, plan_options, spot_variants
from .letter_select import BLOCKED, Candidate, choose, open_faces
from .return_tray import speed
from .robot_io import offset_pose
from .supply import CUBE_CENTER_Z, inside_box

OK = 'OK'
NO_VISION = 'NO_VISION'        # 카메라에서 답이 없음
NOT_FOUND = 'NOT_FOUND'        # 필요한 글자가 상자에서 안 보임
NEED_PUSH = 'NEED_PUSH'        # 필요한 글자는 있지만 전부 막혀 있어 밀어야 함
GRIP_FAILED = 'GRIP_FAILED'    # 다시 스캔해 가며 재시도했지만 못 잡음

SCAN_POINTS = ['P_SCAN_BOX1_0']
SETTLE_S = 0.5                 # 로봇이 멈춘 뒤 찍기 전 기다리는 시간
# 상자에서 손목을 이보다 많이 돌리면 접근점까지 관절 이동 (직선 이동은 J6 가 넘을 수 있음).
# 상자 1 스캔 자세의 J6 가 -87° 라 한쪽 여유가 약 80° 다 (12/1, 150 에서 낮춤). 스캔 자세를 다시 티칭하면 다시 본다
JOINT_TURN_DEG = 60.0


class CalibrationMissing(RuntimeError):
    """상자 1 카메라 → 로봇 변환(BOX1_CAM_A/T)이 아직 없다."""


@dataclass
class PickResult:
    status: str
    label: str = ''
    kind: str = ''             # DIRECT 또는 REGRASP
    x: float = 0.0             # 집은 자리 (base mm)
    y: float = 0.0
    final_rz: float = 0.0      # 마지막으로 집은 손목 각도 (글자 위·아래 면을 잡음)
    place_rz: float = 0.0      # 이 큐브를 판 1 에 놓을 때 손목 각도 (PLACE_RZ_DEG, 손목 한계 대체일 때만 +180°)
    regrasped: bool = False
    retries: int = 0
    duration_s: float = 0.0

    @property
    def ok(self):
        return self.status == OK


class LetterPick:
    def __init__(self, robot, points, detect, log=print, on_target=None):
        self.on_target = on_target     # (Candidate, GraspPlan) 집을 큐브를 고르면 부른다 (화면에 표시하는 용도)
        self.robot = robot
        self.pts = points
        self.detect = detect
        self.log = log
        # 줄과 직각으로 닫히는 놓는 자세가 아니면 집는 계획의 전제가 깨진다 → 시작할 때 막는다
        check_fingers_across_row(float(points['PLACE_RZ_DEG']), float(points['LETTER_UP_DEG']),
                                 float(points['GRIP_AXIS_DEG']), float(points['P_BOX2_DROP']['p'][5]),
                                 float(points['GRIP_TURN_SIGN']), strict=True)
        ref = points.pose('P_SLOT1_1')
        self.orient = (ref[3], ref[4])          # 손끝이 아래를 보는 자세 (rx, ry)
        self.carry_pose = None                  # 집은 뒤 로봇이 서 있는 접근 자세
        self.scan_rz = None                     # 마지막으로 찍은 스캔 자세의 TCP rz (손목이 덜 돌게 집는 방향을 고른다)
        self.last_cands = None                  # 마지막 스캔의 Candidate 목록 (로봇 좌표)
        # 상자 1 테두리 밖의 검출을 뺄지. dry_run 은 로봇 위치가 가짜(0, 0)라 좌표가 뜻이 없어서 끈다
        self.box_filter = not robot.dry_run
        gui_report.start()      # GUI 에 스캔 결과를 알릴 준비 (권오민 12/01). rclpy 가 꺼져 있으면 아무 일도 하지 않는다

    # ---------------------------------------------------------------- 스캔
    def _calibration(self):
        A, T = self.pts.get('BOX1_CAM_A'), self.pts.get('BOX1_CAM_T')
        if A is None or T is None:
            raise CalibrationMissing('BOX1_CAM_A/T 가 비어 있다. tools/calib/set_box1_cam.py 로 먼저 잰다')
        return A, T

    def scan(self, point='P_SCAN_BOX1_0'):
        """한 스캔 자세에서 찍어 Candidate(로봇 좌표) 목록을 만든다. 카메라에서 답이 없으면 None."""
        A, T = self._calibration()
        self.robot.move_point(point, vel=speed(self.robot, self.pts, 'VEL_RETURN'))
        time.sleep(0 if self.robot.dry_run else SETTLE_S)
        tcp = self.robot.tcp_pose()
        self.scan_rz = tcp[5]
        seen = self.detect()
        if seen is None:
            return None
        # 상자 밖의 것은 버린다 (11/30 실물: 상자 옆 ArUco 마커를 E 로 보고 집으려 함)
        corners = self.pts.get('BOX1_CORNER_CUBES') if self.box_filter else None
        out, outside = [], 0
        for s in seen:
            x, y = cam_map.to_base((s.x, s.y), tcp[:2], A, T)
            if not inside_box(x, y, corners):
                outside += 1
                continue
            up_base = cam_map.angle_to_base(s.up, A)
            yaw_base = cam_map.angle_to_base(s.yaw, A)     # 큐브 0° 축 base 각도 (밀기 정책이 씀)
            ud, lr = open_faces(s.up, s.yaw, s.ok0, s.ok90)
            out.append(Candidate(s.label, x, y, ud, lr, ref={'up_base': up_base, 'yaw_base': yaw_base, 'seen': s}))
        if outside:
            self.log(f'[상자 1] 상자 밖의 검출 {outside}개는 무시함')
        # GUI 3D 화면에 글자 큐브를 띄운다 (권오민 12/01). GUI 는 큐브의 +Y 쪽을 글자 위로 그리므로 글자 위쪽 방향에서 90° 를 뺀다
        if not self.robot.dry_run:
            gui_report.scan('box1', out, z=float(self.pts['Z_TRAY_PICK']) + CUBE_CENTER_Z,
                            yaw=lambda c: c.ref['up_base'] - 90.0)
        return out

    def find(self, needed):
        """필요한 글자를 찾는다. 스캔 자세는 SCAN_POINTS (11/30 부터 하나).

        반환: (Candidate 목록 또는 None, 집을 큐브 또는 None)
        """
        cands = self.scan(SCAN_POINTS[0])
        if cands is None:
            return None, None
        dedup = float(self.pts.get('DEDUP_DIST', 15.0))
        for point in SCAN_POINTS[1:]:
            if choose(cands, needed) is not None:
                break
            more = self.scan(point)
            if more:
                cands += [m for m in more if all(m.label != c.label or (m.x - c.x) ** 2 + (m.y - c.y) ** 2
                                                  > dedup ** 2 for c in cands)]
        return cands, choose(cands, needed)

    # ---------------------------------------------------------------- 집기
    def _pose(self, x, y, z, rz):
        return [x, y, z, self.orient[0], self.orient[1], rz]

    def _grasp(self, x, y, z, rz, what, open_key='PICK_OPEN_PCT'):
        """(x, y) 위 접근점 → z 로 내려가 집기 → 접근점까지 들어 올려 파지 확인. 못 잡으면 손을 벌린다."""
        pick = self._pose(x, y, z, rz)
        above = offset_pose(pick, dz=float(self.pts.get('APPROACH_OFFSET', 80.0)))
        # 내려가기 전에 넉넉히 벌린다 (모드 2 와 같이 쓰는 GRIP_OPEN_PCT 는 그대로 둠)
        self.robot.gripper(self.pts.get(open_key, self.pts['GRIP_OPEN_PCT']), what='gripper open')
        in_box = open_key == 'PICK_OPEN_PCT'
        if in_box and self.scan_rz is not None and angle_diff(rz, self.scan_rz) > JOINT_TURN_DEG:
            self.robot.movej_to_pose(above, self.pts.joints('P_SCAN_BOX1_0'), vel=self.pts.get('VEL_APPROACH'),
                                     what=f'{what} 위')
        else:
            self.robot.movel(above, vel=self.pts.get('VEL_APPROACH'), what=f'{what} 위')
        self.robot.movel(pick, vel=self.pts.get('VEL_PICK_DOWN', self.robot.vel_pick), what=f'{what} 집기')
        self.robot.close_grip()
        self.robot.movel(above, vel=self.pts.get('VEL_LIFT', self.robot.vel_pick), what=f'{what} 들기')
        if self.robot.grip_ok():
            self.carry_pose = above
            return True
        self.robot.open()
        return False

    def _reorient(self, plan, pick):
        """좌·우 면으로 집은 큐브를 P_REORIENT 에 내려놓고 위·아래 면으로 다시 집는다. 반환: 잡았는지."""
        spot = self.pts.get('P_REORIENT')
        if spot is None:
            raise RuntimeError('P_REORIENT 가 비어 있다 (재잡기용 빈 자리를 티칭해야 한다)')
        sx, sy, sz = self.pts.pose('P_REORIENT')[:3]
        if not self._grasp(pick.x, pick.y, float(self.pts['Z_TRAY_PICK']), plan.first_rz, '좌·우 면으로'):
            return False
        # 상자 → 재잡기 자리(판 위)는 멀어서 직선 이동이 관절 한계에 걸린다 → 판에 놓을 때와 같은 이동을 쓴다.
        # 옮기며 손목을 plan.spot_rz 로 돌려 내려놓으면 큐브가 반듯해진다 → 다시 잡는 각도는 plan.last_rz
        self.log(f'재잡기: P_REORIENT 에 잠깐 내려놓음 ({sx:.1f}, {sy:.1f}, z {sz:.1f})')
        LetterPlace(self.robot, self.pts, log=self.log).place(sx, sy, sz, plan.spot_rz, here=self.carry_pose)
        # 손목은 큐브에서 먼 높이에서 돌린다
        travel_z = float(self.pts.get('PLACE_TRAVEL_Z', TRAVEL_Z_DEFAULT))
        self.robot.movej_to_pose(self._pose(sx, sy, travel_z, plan.last_rz), self.pts.joints('P_SCAN_PLATE1'),
                                 vel=self.pts.get('VEL_CARRY'), what='재잡기: 손목 돌리기')
        if not self._grasp(sx, sy, sz, plan.last_rz, '위·아래 면으로 다시', open_key='PLATE_OPEN_PCT'):
            # 큐브가 그 자리에 남아 있어 다시 스캔해 계속하면 다음 큐브를 그 위에 내려놓게 된다
            raise RuntimeError('P_REORIENT 에서 다시 집지 못함 → 중단. 그 자리의 큐브를 치운 뒤 다시 실행한다')
        return True

    def _reachable(self, plan, target):
        """이 계획의 손목 각도로 상자의 큐브와 재잡기 자리에 모두 갈 수 있는지 (J6 한계)."""
        box = self.pts.joints('P_SCAN_BOX1_0')
        first = plan.first_rz if plan.regrasp else plan.final_rz
        checks = [(self._pose(target.x, target.y, float(self.pts['Z_TRAY_PICK']), first), box)]
        if plan.regrasp and self.pts.get('P_REORIENT') is not None:
            sx, sy, sz = self.pts.pose('P_REORIENT')[:3]
            travel_z = float(self.pts.get('PLACE_TRAVEL_Z', TRAVEL_Z_DEFAULT))
            plate = self.pts.joints('P_SCAN_PLATE1')
            checks += [(self._pose(sx, sy, z, rz), plate)
                       for z in (travel_z, sz) for rz in (plan.spot_rz, plan.last_rz)]
        return all(self.robot.reachable(pose, ref) for pose, ref in checks)

    def _turn(self, pose_a, ref_a, pose_b, ref_b):
        """a → b 로 관절 이동할 때 큐브가 실제로 도는 각 [deg].

        J1·J6 이 도는 만큼이라 J6 한계 때문에 반대로 도는 경우가 그대로 나온다 (180° 를 넘을 수 있다).
        dry_run 은 IK 가 없어 두 손목 각의 차이로 본다.
        """
        a, b = self.robot.ik(pose_a, ref_a), self.robot.ik(pose_b, ref_b)
        if a is None or b is None:
            return angle_diff(pose_a[5], pose_b[5])
        return abs((b[0] - a[0]) - (b[5] - a[5]))

    def _regrasp_cost(self, plan, target):
        """(두 운반 구간 중 큰 회전, 합). 글자 자리는 글자 줄 가운데로 본다 (자리마다 몇 도 차이)."""
        box, plate = self.pts.joints('P_SCAN_BOX1_0'), self.pts.joints('P_SCAN_PLATE1')
        high = float(self.pts.get('PLACE_TRAVEL_Z', TRAVEL_Z_DEFAULT))
        sx, sy = self.pts.pose('P_REORIENT')[:2]
        rx, ry = plate_to_base(self.pts, *self.pts['LETTER_ROW_PLATE_XY'])
        to_spot = self._turn(self._pose(target.x, target.y, high, plan.first_rz), box,
                             self._pose(sx, sy, high, plan.spot_rz), plate)
        to_slot = self._turn(self._pose(sx, sy, high, plan.last_rz), plate,
                             self._pose(rx, ry, high, plan.place_rz), plate)
        return round(max(to_spot, to_slot)), round(to_spot + to_slot)

    def _choose_plan(self, target):
        """손목이 갈 수 있는 계획 하나. 큐브를 건드리기 전에 정한다.

        놓는 rz 가 PLACE_RZ_DEG 인 계획에서 먼저 찾고, 없을 때만 180° 바꾼 대체를 본다 (plan_options).
        재잡기는 그 안에서 큐브를 든 채 한 번에 도는 각이 가장 작은 것을 고른다.
        """
        info = target.ref
        options = plan_options(info['up_base'], target.open_up_down, target.open_left_right,
                               float(self.pts['PLACE_RZ_DEG']), float(self.pts['LETTER_UP_DEG']),
                               ref_rz_deg=self.scan_rz)
        spot = self.pts.get('P_REORIENT') is not None
        for place_rz in dict.fromkeys(p.place_rz for p in options):
            group = [p for p in options if p.place_rz == place_rz]
            if group[0].regrasp:
                group = [v for p in group for v in spot_variants(p)]
            usable = [p for p in group if self._reachable(p, target)]
            if not usable:
                continue
            if place_rz != options[0].place_rz:
                self.log(f'{target.label}: 손목 한계 때문에 반대 방향으로 집는다')
            if usable[0].regrasp and spot:          # 재잡기 자리가 없으면 _reorient 가 알려 준다
                return min(usable, key=lambda p: self._regrasp_cost(p, target))
            return usable[0]
        raise RuntimeError(f'{target.label}: 손목 한계 때문에 집을 수 있는 방향이 없음 → 중단. 큐브를 조금 돌려 놓고 다시 실행한다')

    def pick(self, needed):
        """필요한 글자(Counter 또는 {글자: 개수}) 중 하나를 집는다. 큐브를 쥔 채 접근 높이에서 끝난다."""
        t0 = time.monotonic()
        needed = Counter(needed)
        max_retry = int(self.pts.get('MAX_GRIP_RETRY', 2))
        retries = 0
        for attempt in range(max_retry + 1):
            cands, target = self.find(needed)
            self.last_cands = cands             # NEED_PUSH 때 밀기 정책이 이 장면을 쓴다 (push_policy.PickWithPush)
            if cands is None:
                return PickResult(NO_VISION, retries=retries)
            if target is None:
                present = [c for c in cands if needed.get(c.label, 0) > 0]
                status = NEED_PUSH if present and all(c.kind == BLOCKED for c in present) else NOT_FOUND
                self.log(f'집을 큐브 없음: {status} ({len(present)}개 중 집을 수 있는 것 0)')
                return PickResult(status, retries=retries)
            info = target.ref
            plan = self._choose_plan(target)
            self.log(f'{target.label} 집기 ({target.kind}): ({target.x:.1f}, {target.y:.1f}), 글자 위쪽 base '
                     f'{info["up_base"]:.0f}°, 손목 {plan.last_rz:.1f}° (스캔 때 {self.scan_rz:.1f}°)'
                     + (f' (먼저 {plan.first_rz:.1f}°, 재잡기 자리 {plan.spot_rz:.1f}°)' if plan.regrasp else '')
                     + f', 판에 놓을 때 rz {plan.place_rz:.1f}°')
            if self.on_target is not None:
                self.on_target(target, plan)
            if plan.regrasp:
                ok = self._reorient(plan, target)
            else:
                ok = self._grasp(target.x, target.y, float(self.pts['Z_TRAY_PICK']), plan.final_rz, target.label)
            if ok:
                return PickResult(OK, target.label, target.kind, target.x, target.y, plan.last_rz,
                                  plan.place_rz, plan.regrasp, retries, time.monotonic() - t0)
            retries += 1
            self.log(f'파지 실패 ({attempt + 1}/{max_retry + 1}) → 다시 스캔')
        return PickResult(GRIP_FAILED, retries=retries, duration_s=time.monotonic() - t0)

    def pick_and_put_back(self, needed, hold_s=1.5):
        """집어서 올려 잠깐 든 뒤 같은 자리에 내려놓는다 (로봇 첫 시험용). 판에는 놓지 않는다."""
        res = self.pick(needed)
        if not res.ok:
            return res
        if not self.robot.dry_run:
            time.sleep(hold_s)
        down = self._pose(res.x, res.y, float(self.pts['Z_TRAY_PICK']), res.final_rz)
        if res.regrasped:           # 재잡기였다면 큐브는 P_REORIENT 에 있다
            sx, sy, sz = self.pts.pose('P_REORIENT')[:3]
            down = self._pose(sx, sy, sz, res.final_rz)
        above = offset_pose(down, dz=float(self.pts.get('APPROACH_OFFSET', 80.0)))
        self.robot.movel(down, vel=self.robot.vel_pick, what='제자리에 내려놓기')
        self.robot.open(speed=self.pts.get('PLACE_OPEN_SPEED_PCT', 10))
        self.robot.movel(above, vel=self.pts.get('VEL_PLACE_UP', self.robot.vel_pick), what='위로')
        return res
