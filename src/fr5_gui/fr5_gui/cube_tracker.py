# 큐브 추적 (권오민). 3D 화면에 그릴 큐브가 지금 어디 있는지를 스캔 결과와 그리퍼 값만으로 따라간다.
# 화면 부품, ROS 와 무관한 계산만 있다 (시험: test_cube_tracker.py).
#
# 규칙
#   - 스캔 결과가 오면 그 구역(box1, box2 ...)의 큐브를 통째로 바꾼다.
#   - 잡힘 판정이 True 면 손끝에서 가장 가까운 큐브(NEAR_MM 이내)를 손에 붙인다. 가까운 큐브가 없으면
#     모르는 큐브를 하나 만들어 붙인다 (스캔하지 않는 벨트에서 집을 때).
#   - 쥔 큐브는 손끝을 따라 움직이고, 그리퍼가 열리면 그때의 자리에 놓인다.
#   - 놓을 자리는 여기서 정하지 않는다. 로봇이 연 자리가 곧 놓인 자리다.
# 잡힘 판정은 로봇(robot_io.grip_ok)이 /task/grip 으로 알려 주는 값을 쓴다. 그 토픽이 한 번도 오지 않으면
# 그리퍼 위치값이 성공 범위(GRIP_OK_RANGE) 안에서 멈췄는지로 대신 판정한다.
# % 로 판정할 때는 세 가지가 다 맞아야 잡은 것으로 본다 (12/02. 밀기 때 회색 큐브가 생겨 공중에 뜨던 문제):
#   - 값이 범위 안에서 SETTLE_S 초 넘게 머문다. 밀려고 0 % 로 닫거나 다시 벌릴 때는 범위를 지나가기만 한다
#   - 손이 그 자리에서 내려왔다 (DIP_RISE_MM 이상). 집기는 늘 위에서 내려가서 한다. 높은 데서 닫고 벌리는 것은 집기가 아니다
#   - 부르는 쪽이 막지 않았다 (update 의 can_grab. GUI 는 밀기 상태일 때 막는다)
import json
import math
import time
from dataclasses import dataclass

import numpy as np

COLOR_NAMES = ('red', 'orange', 'yellow', 'green', 'blue', 'purple')
NEAR_MM = 40.0          # 잡을 때 손끝에서 이 거리 안의 큐브만 잡은 것으로 본다
RELEASE_OVER = 3.0      # 성공 범위 위쪽 끝보다 이만큼 [%] 더 열리면 놓은 것으로 본다
SETTLE_S = 0.4          # % 로 판정할 때: 성공 범위 안의 값이 이 시간 [초] 넘게 이어지고
SETTLE_STEP = 1.0       # 그동안 직전 값과 이만큼 [%] 이내로 같아야 멈춘 것으로 본다
#                         (12/02 전에는 두 번 연속이면 됐다. 그리퍼 값은 관절 값보다 드물게 바뀌어, 지나가는 중에도 같은 값이 두 번 왔다)
# 잡힘·놓음을 알았을 때 손은 이미 올라가고 있다 (12/01 실물: 그리퍼 값이 늦게 와서 큐브가 손끝 아래 한 칸에 매달려 보였다).
# 그래서 지금 자세가 아니라, 지금 자리에서 곧게 오르내린 동안(옆으로 SAME_SPOT_MM 이내, 최근 LOOKBACK_S 초)
# 손끝이 가장 낮았던 자세를 집은(놓은) 자세로 본다. 로봇은 집거나 놓은 뒤 곧게 위로 올라간다.
LOOKBACK_S = 8.0
SAME_SPOT_MM = 10.0
DIP_RISE_MM = 30.0      # 이만큼 올라갔다가 다시 내려오면 따로 내려간 것으로 본다 (접근 높이는 80 mm 이상)
HELD_UP_MM = 11.3       # 집었을 때 큐브 중심이 손끝보다 이만큼 위에 있다 (손끝이 바닥 위 1.2 mm, 큐브 반 12.5 mm)


# (x, y, z) 에 놓이고 z 축으로 yaw [deg] 돌아간 자세 (4x4, base 좌표 mm).
def pose(x, y, z, yaw_deg):
    T = np.eye(4)
    a = math.radians(yaw_deg)
    T[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    T[:3, 3] = (x, y, z)
    return T


# /task/scan 의 JSON 글을 (구역 이름, 큐브 목록) 으로 바꾼다. 형식이 틀리면 ValueError.
#   {"area": "box1", "cubes": [{"label": "Y", "x": 261, "y": -484, "z": 8, "yaw": 170}]}
# 좌표는 로봇 base 기준 mm, yaw 는 큐브가 z 축으로 돈 각도 [deg]. z, yaw 는 없으면 0.
# 글자 큐브는 큐브의 +Y 쪽이 글자 위다 (robot_view.glyph_image): 글자 위쪽이 base 에서 향하는 각도 - 90 을 보낸다.
def parse_scan(text):
    try:
        data = json.loads(text)
        area = data['area']
        items = [{'label': str(c['label']), 'x': float(c['x']), 'y': float(c['y']),
                  'z': float(c.get('z', 0.0)), 'yaw': float(c.get('yaw', 0.0))} for c in data['cubes']]
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f'스캔 결과 형식이 틀리다: {e}') from e
    if not isinstance(area, str):
        raise ValueError('스캔 결과 형식이 틀리다: area 가 글자가 아니다')
    return area, items


# 화면에 그릴 큐브 하나.
#   kind : 'letter'(글자), 'color'(색), 'unknown'(스캔 없이 집힌 것)
#   T    : 자세 (4x4, base 좌표 mm)
#   area : 지금 들어 있는 구역 이름. 판 위에 있거나 손에 쥐어져 있으면 None
@dataclass(eq=False)
class Cube:
    id: int
    label: str
    kind: str
    T: np.ndarray
    area: str = None


class CubeTracker:
    # ok_range: 잡힘 성공 범위 [%] (points.yaml 의 GRIP_OK_RANGE).
    # areas: 구역 이름 → (x0, x1, y0, y1). 놓인 큐브가 어느 상자 안인지 가릴 때 쓴다.
    def __init__(self, ok_range=(55.0, 60.0), areas=None):
        self.low, self.high = float(ok_range[0]), float(ok_range[1])
        self.areas = dict(areas or {})
        self.cubes = []
        self.held = None
        self.version = 0            # 큐브가 생기거나 없어지거나 움직일 때마다 는다 (다시 그릴지 가리는 데 쓴다)
        self._rel = None            # 쥔 큐브의 손끝 기준 자세
        self._tcp = None
        self._trail = []            # 최근 손끝 자세 [(시각, 4x4)]. LOOKBACK_S 보다 오래된 것은 버린다
        self._next_id = 1
        self._use_pct = True        # /task/grip 을 받기 전까지는 % 로 잡힘을 판정한다
        self._armed = True          # 그리퍼가 한 번 열린 뒤에만 % 판정으로 잡는다
        self._last_pct = None
        self._steady_since = None   # 값이 성공 범위 안에서 멈춰 있기 시작한 시각 (아니면 None)

    # area 구역의 큐브를 스캔 결과 items(parse_scan 의 목록)로 통째로 바꾼다. 쥐고 있는 큐브는 그대로 둔다.
    def set_scan(self, area, items):
        self.cubes = [c for c in self.cubes if c.area != area]
        for it in items:
            kind = 'color' if it['label'].lower() in COLOR_NAMES else 'letter'
            self.cubes.append(Cube(self._next_id, it['label'], kind,
                                   pose(it['x'], it['y'], it['z'], it['yaw']), area))
            self._next_id += 1
        self.version += 1

    # 새 손끝 자세 tcp (4x4) 와 그리퍼 위치 pct [%] 가 올 때마다 부른다. pct 는 모르면 None.
    # now: 이 값을 받은 시각 [초] (시험용. 안 주면 지금).
    # can_grab: False 면 % 로 잡힘을 판정하지 않는다 (밀기처럼 손가락을 닫고 움직이는 동안).
    def update(self, tcp, pct, now=None, can_grab=True):
        now = time.monotonic() if now is None else now
        self._tcp = np.array(tcp, dtype=float)
        self._trail.append((now, self._tcp))
        while self._trail[0][0] < now - LOOKBACK_S:
            self._trail.pop(0)
        if self.held is not None:
            moved = self._tcp @ self._rel
            if not np.allclose(moved, self.held.T):
                self.held.T = moved
                self.version += 1
        if pct is None:
            return
        if pct > self.high + RELEASE_OVER:
            self._armed = True
            if self.held is not None:
                self._release()
        in_range = self.low <= pct <= self.high
        still = self._last_pct is not None and abs(pct - self._last_pct) < SETTLE_STEP
        if not (in_range and can_grab):
            self._steady_since = None
        elif self._steady_since is None or not still:
            self._steady_since = now            # 범위에 막 들어왔거나 아직 움직이는 중: 여기서부터 다시 잰다
        if (self._use_pct and self._armed and self.held is None and self._steady_since is not None
                and now - self._steady_since >= SETTLE_S and self._came_down()):
            self._attach()
        self._last_pct = pct

    # 로봇의 잡힘 판정(/task/grip)이 올 때 부른다. 잡았으면 손에 붙인 큐브를, 아니면 None 을 돌려준다.
    def grip_result(self, ok):
        self._use_pct = False
        if not ok or self.held is not None or self._tcp is None:
            return None
        return self._attach()

    # 상자 밖(판 위, 손 안)의 큐브를 모두 지운다. 새 주문을 시작할 때 부른다.
    def clear_outside(self):
        self.cubes = [c for c in self.cubes if c.area is not None]
        self.held = self._rel = None
        self.version += 1

    # 지금 자리에서 이번에 내려갔던 동안 손끝이 가장 낮았던 자세. 집거나 놓은 자세로 쓴다.
    # 최근 자세를 거꾸로 따라가다가 옆으로 SAME_SPOT_MM 넘게 벗어난 데서 멈춘다.
    # 같은 자리에 두 번 내려간 경우(재잡기: 내려놓고 → 올라가 손목을 돌려 → 다시 내려가 집기)에는 이번 것만 본다:
    # 가장 낮았던 데서 DIP_RISE_MM 넘게 올라갔다가 그 전에 다시 낮아지면 앞서 내려갔던 것이므로 거기서 멈춘다.
    # (12/01 실물: 앞서 내려놓던 자세를 집은 자세로 골라, 재잡기한 글자 R 만 화면에서 85° 돌아가 보였다.)
    def _lowest(self):
        best = self._tcp
        low = peak = best[2, 3]
        for _, T in reversed(self._trail):
            if np.linalg.norm(T[:2, 3] - self._tcp[:2, 3]) > SAME_SPOT_MM:
                break
            z = T[2, 3]
            if peak > low + DIP_RISE_MM and z < peak - DIP_RISE_MM:
                break
            if z < low:
                best, low, peak = T, z, z
            else:
                peak = max(peak, z)
        return best

    # 손이 지금 자리에서 내려온 적이 있는지 (최근 LOOKBACK_S 초, 옆으로 SAME_SPOT_MM 이내에서 DIP_RISE_MM 이상).
    # 집을 때는 접근 높이(80 mm 위)에서 곧게 내려간다. 스캔 자세에서 닫거나, 밀고 올라온 자리에서 벌리는 것은 여기서 걸러진다.
    # 값을 늦게 알아 손이 이미 올라가고 있어도 된다: 가장 낮았던 데보다 앞서 높이 있었으면 내려온 것이다.
    def _came_down(self):
        low = self._tcp[2, 3]
        for _, T in reversed(self._trail):
            if np.linalg.norm(T[:2, 3] - self._tcp[:2, 3]) > SAME_SPOT_MM:
                break
            z = T[2, 3]
            if z >= low + DIP_RISE_MM:
                return True
            low = min(low, z)
        return False

    # 집은 자세에서 가장 가까운 큐브를 손에 붙인다. 가까운 큐브가 없으면 모르는 큐브를 만들어 붙인다.
    # 큐브는 집은 자세의 손끝을 기준으로 붙는다 (그 뒤 손이 올라갔어도 손가락 사이에 그려진다).
    # 가까운 정도는 손끝보다 HELD_UP_MM 위(쥔 큐브 중심이 있을 자리)에서 잰다. 탑에서 맨 위 큐브를 고르기 위해서다.
    def _attach(self):
        grasp = self._lowest()
        here = self._tcp[:3, 3]
        centre = grasp[:3, 3] + np.array([0.0, 0.0, HELD_UP_MM])
        near = [c for c in self.cubes if np.linalg.norm(c.T[:3, 3] - centre) <= NEAR_MM]
        if near:
            cube = min(near, key=lambda c: np.linalg.norm(c.T[:3, 3] - centre))
            cube.T = self._tcp @ np.linalg.inv(grasp) @ cube.T      # 집은 자세 기준 그대로 지금 손끝으로 옮긴다
        else:
            yaw = math.degrees(math.atan2(self._tcp[1, 0], self._tcp[0, 0]))
            cube = Cube(self._next_id, '', 'unknown', pose(*here, yaw))
            self._next_id += 1
            self.cubes.append(cube)
        cube.area = None
        self.held = cube
        self._rel = np.linalg.inv(self._tcp) @ cube.T
        self._armed = False
        self.version += 1
        return cube

    # 쥔 큐브를 놓는다. 놓인 자리는 손끝이 가장 낮았던 자세의 자리다 (연 것을 늦게 알아도 큐브가 떠 있지 않게).
    # 상자 안이면 그 구역의 큐브가 된다.
    def _release(self):
        self.held.T = self._lowest() @ self._rel
        x, y = self.held.T[:2, 3]
        self.held.area = next((name for name, (x0, x1, y0, y1) in self.areas.items()
                               if x0 <= x <= x1 and y0 <= y <= y1), None)
        self.held = self._rel = None
        self.version += 1
