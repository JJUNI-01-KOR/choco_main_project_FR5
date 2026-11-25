# 권오민 파트: 회수 (설계서 2.5). 판 2 의 탑을 위층부터 하나씩 집어 상자 2 에 내려놓는다.
#
# 한 층의 흐름:
#   P_STACK2_PICKUP → 그 층 높이로 내려가 집기 → 다시 올라와 파지 확인
#   → 상자 2 위(놓을 자리 위)로 직선 이동 → 내려가 놓기 → 올라와 P_STACK2_PICKUP 으로 복귀
#
# 지금은 티칭값만 쓴다 (카메라 보정 없음). 탑이 티칭 위치에서 벗어나 있으면 못 잡는다.
# 놓는 자리는 P_BOX2_DROP 을 기준으로 옆으로 벌린다. 공급(supply.py)이 집은 자리를 기록하게 되면
# 그 자리(pick_history)를 drop_poses 로 넘겨받아 되돌려 놓는다.
#
# 이 파일은 ROS 를 모른다 (conv_arrange.py 와 같은 모양). dry_run 인 RobotIO 를 주면 로그만 남긴다.
import time
from dataclasses import dataclass, field

from .robot_io import offset_pose

OK = 'OK'
GRIP_FAILED = 'GRIP_FAILED'     # 재시도까지 했지만 못 잡음
STOPPED = 'STOPPED'             # 층 사이에서 사람이 멈춤

DROP_APPROACH_DZ = 150.0        # 놓을 자리 위 접근 높이 [mm]
# 놓을 자리: P_BOX2_DROP 에서 (dx, dy) [mm]. 같은 점에 놓으면 큐브가 서로 위에 떨어진다.
# P_BOX2_DROP (x -103) 은 상자 2 의 +x 쪽 벽에서 약 4 cm 안쪽이다. +x 로 45 mm 옮긴 자리(x -58)는
# 벽 위였다 (11/25 실물). 그래서 상자 안쪽인 -x 로만 벌린다. 스캔 자세의 TCP 가 x -236 이라 그쪽이 상자 가운데다.
DROP_OFFSETS = [(0.0, 0.0), (-45.0, 0.0), (-90.0, 0.0)]


@dataclass
class Result:
    status: str
    returned: list = field(default_factory=list)    # 되돌려 놓은 층 번호 (위층부터)
    failed_layer: int = 0                           # 못 잡은 층 (없으면 0)
    retries: int = 0                                # 다시 잡은 횟수 합계
    duration_s: float = 0.0

    @property
    def ok(self):
        return self.status == OK


class ReturnTray:
    # confirm(layer) -> bool: 층마다 시작 전에 부른다. False 면 거기서 멈춘다 (단독 시험에서 Enter 대기용).
    def __init__(self, robot, points, confirm=None, log=print):
        self.robot = robot
        self.pts = points
        self.confirm = confirm
        self.log = log

    # layer 층 큐브를 집는 자세 = 쌓을 때 놓은 자세 = P_STACK2 + (layer - 1) x STACK_PITCH.
    def stack_pose(self, layer):
        pitch = float(self.pts.get('STACK_PITCH', 25.0))
        return offset_pose(self.pts.pose('P_STACK2'), dz=(layer - 1) * pitch)

    # n 번째(0 부터)로 되돌리는 큐브를 놓을 자세. 자리 수를 넘으면 처음 자리부터 다시 쓴다.
    def drop_pose(self, n):
        offsets = self.pts.get('RETURN_DROP_OFFSETS', DROP_OFFSETS)
        dx, dy = offsets[n % len(offsets)]
        return offset_pose(self.pts.pose('P_BOX2_DROP'), dx=dx, dy=dy)

    # 탑 전체를 되돌린다. layers: 지금 쌓여 있는 층 수 (1~3). 맨 위층부터 1층까지 차례로.
    def return_stack(self, layers):
        if not 1 <= layers <= 3:
            raise ValueError('layers는 1~3')
        t0 = time.monotonic()
        result = Result(status=OK)

        # 판 2 로 가는 큰 이동은 관절 이동으로 (손목이 크게 돌면 직선 이동이 관절 한계에 걸린다)
        if self.pts.get('P_STACK2_VIA') is not None:
            self.robot.move_point('P_STACK2_VIA')
        self.robot.move_point('P_STACK2_PICKUP')

        for n, layer in enumerate(range(layers, 0, -1)):
            if self.confirm is not None and not self.confirm(layer):
                result.status = STOPPED
                break
            gripped, retries = self._pick_layer(layer)
            result.retries += retries
            if not gripped:
                self.log(f'{layer}층을 못 잡음 → 회수 중단')
                result.status = GRIP_FAILED
                result.failed_layer = layer
                break
            self._drop(n)
            result.returned.append(layer)
            self.log(f'{layer}층 회수 완료')

        result.duration_s = time.monotonic() - t0
        return result

    # layer 층 큐브를 집어 P_STACK2_PICKUP 까지 올린다. 반환: (잡았는지, 다시 잡은 횟수).
    def _pick_layer(self, layer):
        above = self.pts.pose('P_STACK2_PICKUP')
        pick = self.stack_pose(layer)
        max_retry = int(self.pts.get('MAX_GRIP_RETRY', 2))
        for attempt in range(max_retry + 1):
            self.robot.open()
            self.robot.movel(pick, vel=self.robot.vel_pick, what=f'P_STACK2 {layer}층 (집기)')
            self.robot.close_grip()
            self.robot.movel(above, vel=self.robot.vel_pick, what='P_STACK2_PICKUP (들기)')
            if self.robot.grip_ok():
                return True, attempt
            self.log(f'{layer}층 파지 실패 ({attempt + 1}/{max_retry + 1})')
        self.robot.open()
        return False, max_retry

    # 들고 있는 큐브를 n 번째 자리에 놓고 P_STACK2_PICKUP 으로 돌아온다.
    # P_STACK2_PICKUP 과 P_BOX2_DROP 은 손목 방향이 거의 같아서 (rz -177°, -179°) 직선으로 오간다.
    def _drop(self, n):
        drop = self.drop_pose(n)
        above = offset_pose(drop, dz=DROP_APPROACH_DZ)
        self.robot.movel(above, what=f'상자 2 놓을 자리 {n + 1} 위')
        self.robot.movel(drop, vel=self.robot.vel_pick, what=f'상자 2 놓을 자리 {n + 1}')
        self.robot.open(speed=self.pts.get('PLACE_OPEN_SPEED_PCT', 10))
        self.robot.movel(above, vel=self.robot.vel_pick, what=f'상자 2 놓을 자리 {n + 1} 위 (후퇴)')
        self.robot.movel(self.pts.pose('P_STACK2_PICKUP'), what='P_STACK2_PICKUP (복귀)')
