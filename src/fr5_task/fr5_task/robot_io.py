"""FR5 이동·그리퍼 공통 함수 (팀 공용).

- 로봇을 움직이는 코드는 전부 이 파일의 RobotIO를 거친다.
- dry_run=True 면 로봇에 연결하지 않고 호출 내용만 로그로 남긴다.
  로봇 없이 상태 머신을 끝까지 돌려볼 때 쓴다.
- SDK: fairino-python-sdk v2.2.7 (로봇 소프트웨어 V3.9.7), 컨트롤러 IP 192.168.57.2

그리퍼 값은 % 단위다. 우리 PGEA-100-40은 0% = 닫힘, 100% = 열림(44 mm).
"""
import time
import xmlrpc.client

DEFAULT_IP = '192.168.57.2'
GRIPPER_INDEX = 1


class RobotError(RuntimeError):
    """SDK가 0이 아닌 값을 돌려줬을 때."""


class EStop(RuntimeError):
    """비상 정지가 걸려 동작을 중단했을 때."""


class RobotIO:
    def __init__(self, points, ip=DEFAULT_IP, dry_run=False, log=print):
        self.pts = points
        self.ip = ip
        self.dry_run = dry_run
        self.log = log
        self.tool = int(points.get('tool', 1))
        self.vel_move = float(points.get('vel_move', 30))
        self.vel_pick = float(points.get('vel_pick', 10))
        self.robot = None
        self._stop_rpc = None      # 비상 정지 전용 연결 (connect 에서 만든다)
        self._estop = False
        # dry_run 용 가짜 상태
        self._sim_pose = [0.0] * 6
        self._sim_grip = 100.0
        self.sim_grip_results = []   # 테스트용: grip_ok()가 차례로 돌려줄 값 (비면 항상 True)

    # ------------------------------------------------------------------ 연결
    def connect(self, activate_gripper=False):
        """activate_gripper=True 면 그리퍼를 리셋·활성화한다 (그리퍼가 한 번 움직인다)."""
        if self.dry_run:
            self.log('[dry_run] 로봇 연결 생략')
            return
        from fairino import Robot   # 로봇 PC에만 설치돼 있어서 여기서 import
        self.robot = Robot.RPC(self.ip)
        # 비상 정지는 연결을 따로 쓴다. 이동 명령이 끝나기를 기다리는 중에 같은 연결로 StopMotion 을 보내면
        # CannotSendRequest 로 노드가 죽는다 (12/01 실물)
        self._stop_rpc = xmlrpc.client.ServerProxy(f'http://{self.ip}:20003/RPC2')
        time.sleep(0.5)             # 상태 패킷 수신 대기
        self._check(self.robot.ResetAllError(), 'ResetAllError')
        self._check(self.robot.RobotEnable(1), 'RobotEnable')
        self._check(self.robot.Mode(0), 'Mode(자동)')
        # 로봇을 껐다 켜면 그리퍼 활성화가 풀려 위치값이 갱신되지 않는다 (11/24 실물 확인)
        state = self.robot.GetRobotRealTimeState()
        inactive = isinstance(state, tuple) and state[0] == 0 and state[1].gripper_active == 0
        if inactive:
            self.log('그리퍼가 비활성 상태 → 리셋·활성화 (그리퍼가 한 번 움직인다)')
        if activate_gripper or inactive:
            self.robot.ActGripper(GRIPPER_INDEX, 0)
            time.sleep(1)
            self._check(self.robot.ActGripper(GRIPPER_INDEX, 1), 'ActGripper')
            time.sleep(2)
        self.log(f'로봇 연결됨 ({self.ip}), 공구 {self.tool}번')

    def close(self):
        if self.robot is not None:
            self.robot.CloseRPC()
            self.robot = None
            self._stop_rpc = None

    # ------------------------------------------------------------- 비상 정지
    def stop(self):
        """비상 정지 콜백에서 부른다. 이후 모든 동작은 EStop 예외를 낸다."""
        self._estop = True
        if self._stop_rpc is not None:
            try:
                self._stop_rpc.StopMotion()
            except Exception as e:      # 정지 콜백이 죽으면 안 된다
                self.log(f'!! StopMotion 을 보내지 못함: {e}')
                return
        self.log('정지: StopMotion')

    def clear_stop(self):
        self._estop = False

    def _guard(self):
        if self._estop:
            raise EStop('비상 정지 상태')

    # ------------------------------------------------------------------ 이동
    def movej(self, joints, vel=None, what='MoveJ'):
        """관절값 [j1..j6] 으로 이동 (블로킹)."""
        self._guard()
        vel = self.vel_move if vel is None else vel
        if self.dry_run:
            self.log(f'[dry_run] {what}: J{_fmt(joints)} vel {vel}')
            return
        self._check(self.robot.MoveJ(list(joints), tool=self.tool, user=0, vel=vel), what)
        self._guard()

    def movej_to_pose(self, pose, ref_joints, vel=None, what='MoveJ(pose)'):
        """직교좌표 pose 의 관절값을 역기구학으로 구해 관절 이동한다.

        직선 이동(MoveL)이 관절 한계에 걸리는(err 185) 큰 이동에 쓴다. 손끝 경로는 직선이 아니다.
        ref_joints: 비슷한 팔 모양의 티칭 관절값. 구한 해의 j3 방향이나 j5 가 크게 다르면 움직이지 않는다.
        """
        self._guard()
        vel = self.vel_move if vel is None else vel
        if self.dry_run:
            self._sim_pose = list(pose)
            self.log(f'[dry_run] {what}: IK-MoveJ P{_fmt(pose)} vel {vel}')
            return
        joints, why = self._solve_ik(pose, ref_joints)
        if joints is None:
            raise RobotError(f'{what}: {why}')
        self.movej(joints, vel, what=what)

    def _solve_ik(self, pose, ref_joints):
        """(관절값, '') 또는 (None, 이유). 로봇을 움직이지 않는다."""
        ret = self.robot.GetInverseKinRef(0, list(pose), list(ref_joints))
        if not isinstance(ret, tuple) or ret[0] != 0 or ret[1] is None:
            return None, f'역기구학 해가 없음: {ret}'
        joints = list(ret[1])
        if joints[2] * ref_joints[2] < 0 or abs(joints[4] - ref_joints[4]) > 45:
            return None, f'역기구학 해의 팔 모양이 기준과 다름 J{_fmt(joints)} → 움직이지 않음'
        return joints, ''

    def reachable(self, pose, ref_joints):
        """movej_to_pose 로 갈 수 있는 자세인가 (손목 J6 한계 확인용). dry_run 은 확인할 수 없어 True."""
        if self.dry_run:
            return True
        return self._solve_ik(pose, ref_joints)[0] is not None

    def ik(self, pose, ref_joints):
        """pose 의 관절값 [j1..j6]. 해가 없거나 dry_run 이면 None. 로봇을 움직이지 않는다."""
        if self.dry_run:
            return None
        return self._solve_ik(pose, ref_joints)[0]

    def movel(self, pose, vel=None, user=0, what='MoveL'):
        """직교좌표 [x, y, z, rx, ry, rz] 로 직선 이동 (블로킹)."""
        self._guard()
        vel = self.vel_move if vel is None else vel
        if self.dry_run:
            self._sim_pose = list(pose)
            self.log(f'[dry_run] {what}: P{_fmt(pose)} vel {vel}')
            return
        self._check(self.robot.MoveL(list(pose), tool=self.tool, user=user, vel=vel), what)
        self._guard()

    def move_point(self, name, vel=None):
        """points.yaml의 점 이름으로 이동. 관절값이면 MoveJ, 직교좌표면 MoveL."""
        if self.pts.is_joint(name):
            self.movej(self.pts.joints(name), vel, what=name)
        else:
            self.movel(self.pts.pose(name), vel, user=self.pts.user(name), what=name)

    def tcp_pose(self):
        """현재 TCP 자세 [x, y, z, rx, ry, rz]."""
        if self.dry_run:
            return list(self._sim_pose)
        ret = self.robot.GetActualTCPPose()
        if not isinstance(ret, tuple):      # 실패하면 error 하나만 온다
            raise RobotError(f'GetActualTCPPose 실패: err={ret}')
        self._check(ret, 'GetActualTCPPose')
        return list(ret[1])

    # ---------------------------------------------------------------- 그리퍼
    def gripper(self, pct, speed=None, force=None, what='gripper'):
        """그리퍼를 pct % 위치로 (0 = 닫힘, 100 = 열림). 끝날 때까지 기다린다."""
        self._guard()
        speed = self.pts.get('GRIP_SPEED_PCT', 25) if speed is None else speed
        force = self.pts.get('GRIP_FORCE_PCT', 20) if force is None else force
        if self.dry_run:
            self._sim_grip = float(pct)
            self.log(f'[dry_run] {what}: {pct}% (speed {speed}, force {force})')
            return
        # MoveGripper(index, pos, vel, force, maxtime[ms], block(0=블로킹), type(0=평행), 0, 0, 0)
        self._check(self.robot.MoveGripper(GRIPPER_INDEX, int(pct), int(speed), int(force),
                                           10000, 0, 0, 0, 0, 0), what)
        self._wait_gripper()

    def _wait_gripper(self, timeout=6.0, hold=0.5):
        """그리퍼가 멈출 때까지 기다린다.

        MoveGripper는 동작이 끝나기 전에 돌아온다 (11/23 실물 확인). 위치값이 hold 초 동안
        변하지 않고 동작 완료 신호가 켜져 있을 때만 멈춘 것으로 본다. 두 번 연속 같은 값만
        보면 닫히는 도중(예: 88%)에 멈춘 것으로 잘못 볼 수 있다 (11/24 실물 확인).
        """
        time.sleep(0.3)             # 움직이기 시작할 시간
        t0 = time.monotonic()
        last = None
        since = t0                  # 지금 값이 처음 읽힌 시각
        while time.monotonic() - t0 < timeout:
            ret = self.robot.GetRobotRealTimeState()
            if isinstance(ret, tuple) and ret[0] == 0:
                pos = ret[1].gripper_position
                now = time.monotonic()
                if last is None or abs(pos - last) > 0.5:
                    last = pos
                    since = now
                elif ret[1].gripper_motiondone != 0 and now - since >= hold:
                    return
            time.sleep(0.05)
        self.log('그리퍼 동작 완료를 확인하지 못함 (시간 초과)')

    def open(self, speed=None):
        self.gripper(self.pts['GRIP_OPEN_PCT'], speed=speed, what='gripper open')

    def close_grip(self):
        self.gripper(self.pts['GRIP_CLOSE_PCT'], what='gripper close')

    def grip_pos(self):
        """현재 그리퍼 위치 %."""
        if self.dry_run:
            return self._sim_grip
        # GetGripperCurPosition()은 이 SDK(V2.2.7)에서 항상 0을 돌려준다 (11/23 실물 확인).
        # 실시간 상태 패킷의 gripper_position 을 쓴다.
        time.sleep(0.1)     # 상태 패킷이 갱신될 시간
        ret = self.robot.GetRobotRealTimeState()
        if not isinstance(ret, tuple) or ret[0] != 0:
            raise RobotError(f'GetRobotRealTimeState 실패: {ret}')
        return float(ret[1].gripper_position)

    def grip_ok(self):
        """큐브를 잡고 있는지. 위치값이 GRIP_OK_RANGE(55~60%) 안이면 성공.

        GetGripperMotionDone이 파지(2)/낙하(3)를 돌려주면 그 값을 우선한다 (설계서 5.1).
        """
        if self.dry_run:
            ok = self.sim_grip_results.pop(0) if self.sim_grip_results else True
            self._sim_grip = 57.0 if ok else float(self.pts['GRIP_CLOSE_PCT'])
            self.log(f'[dry_run] grip_ok → {ok}')
            return ok
        ret = self.robot.GetGripperMotionDone()
        if isinstance(ret, tuple) and ret[0] == 0:
            status = ret[1][1]
            if status == 2:
                return True
            if status == 3:
                return False
        low, high = self.pts['GRIP_OK_RANGE']
        pos = self.grip_pos()
        self.log(f'그리퍼 위치 {pos:.1f}% (성공 범위 {low}~{high}%)')
        return low <= pos <= high

    # ------------------------------------------------------------------ 내부
    def _check(self, ret, what):
        err = ret[0] if isinstance(ret, tuple) else ret
        if err != 0 and self._estop:      # 정지로 끊긴 이동은 로봇 오류가 아니라 비상 정지다
            raise EStop(f'{what}: 비상 정지로 중단 (err={err})')
        if err != 0:
            code = None
            try:
                code = self.robot.GetRobotErrorCode()
            except Exception:
                pass
            raise RobotError(f'{what} 실패: err={err}, 상세={code}')
        return ret


def offset_pose(pose, dx=0.0, dy=0.0, dz=0.0, drz=0.0):
    """자세를 복사해 x, y, z [mm], rz [deg] 만큼 옮긴 값."""
    p = list(pose)
    p[0] += dx
    p[1] += dy
    p[2] += dz
    p[5] += drz
    p[5] = (p[5] + 180.0) % 360.0 - 180.0   # ±180° 안으로 (12/03: -177.3 - 2.7 = -180.04 가 err 112 로 실패)
    return p


def _fmt(values):
    return '[' + ', '.join(f'{v:.1f}' for v in values) + ']'
