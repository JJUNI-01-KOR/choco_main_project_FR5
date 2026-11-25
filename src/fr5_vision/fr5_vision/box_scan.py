# 상자 스캔 결과 정리 (권오민). ROS 와 카메라를 모르는 순수 함수다.
#
# color_detector 가 한 장에서 찾은 큐브들을
#   1) 여러 장의 중앙값으로 합쳐 흔들림을 줄이고 (merge_frames)
#   2) 큐브마다 그리퍼가 들어갈 틈이 있는지 판정한다 (grip_flags)
# 결과는 Cube.msg 와 같은 항목을 가진 CubeInfo 다. vision_node 가 그대로 메시지에 옮긴다.
#
# 잡기 판정은 임시다. 김예은 파트의 잡기 판정기(grasp_checker)가 나오면 그쪽으로 바꾼다.
#   - 이웃 큐브: 손가락이 들어갈 자리(큐브 옆 GAP_MIN 18 mm)에 다른 큐브가 겹치면 막힘
#   - 벽·그 밖의 물체: 깊이 영상에서 손가락 자리가 바닥보다 높으면 막힘 (depth 를 줬을 때만)
# 좌표는 모두 카메라 기준 mm 다 (x 오른쪽, y 아래). yaw 는 그림 기준 회전각 [deg].
from dataclasses import dataclass, field

import numpy as np

CUBE_MM = 25.0
GAP_MIN = 18.0          # 손가락이 들어가는 데 필요한 틈 (설계서 5.3)
FINGER_WIDTH = 20.0     # 손가락 폭
SAME_CUBE_MM = 10.0     # 프레임 사이에서 이 거리 안이면 같은 큐브
# 깊이로 손가락 자리를 볼 때: 큐브 중심에서 이만큼 떨어진 점들을 본다 [mm].
# 손가락 바깥 끝은 중심에서 약 30 mm 다 (벌림 절반 15.4 + 손가락 두께 15).
PROBE_ALONG = (16.0, 19.0, 23.0, 27.0, 30.0)
PROBE_ACROSS = (-8.0, 0.0, 8.0)
SIDE_MARGIN = 2.5       # 자기 옆면으로 보는 범위의 여유 [mm]. 깊이 영상은 큐브 테두리에서 몇 픽셀 번진다
PROBE_HIGH_MM = 15.0    # 바닥보다 이만큼 높으면 무언가 있는 것으로 본다. 빈 바닥도 -4~-8 로 읽힌다 (카메라 기울기 2.5°, 11/25 사진)


# 큐브 하나 (Cube.msg 와 같은 항목). blocked 는 손가락 자리 0°+, 0°-, 90°+, 90°- 가 막혔는지.
@dataclass
class CubeInfo:
    label: str
    x: float
    y: float
    z: float
    yaw: float
    confidence: float = 1.0
    blocked: list = field(default_factory=lambda: [False] * 4)

    @property
    def grip_ok_0(self):
        return not (self.blocked[0] or self.blocked[1])

    @property
    def grip_ok_90(self):
        return not (self.blocked[2] or self.blocked[3])


# 각도들의 중앙값. 정육면체는 90° 마다 같으므로 -45° 와 45° 근처가 섞여도 한쪽으로 모아서 구한다.
def median_yaw(yaws):
    yaws = np.asarray(yaws, float)
    ref = yaws[0]
    folded = ref + (yaws - ref + 45.0) % 90.0 - 45.0
    return float((np.median(folded) + 45.0) % 90.0 - 45.0)


# 여러 장의 검출 결과(프레임마다 Detection 목록)를 큐브별 중앙값으로 합친다.
# 같은 색이고 SAME_CUBE_MM 안이면 같은 큐브다. 절반 넘는 프레임에서 보인 큐브만 남긴다.
# confidence 는 그 큐브가 보인 프레임의 비율이다.
def merge_frames(frames, same_mm=SAME_CUBE_MM):
    groups = []      # [label, [Detection, ...]]
    for found in frames:
        for det in found:
            if det.x is None:
                continue
            best, best_d = None, same_mm
            for group in groups:
                if group[0] != det.label:
                    continue
                gx = np.median([d.x for d in group[1]])
                gy = np.median([d.y for d in group[1]])
                dist = float(np.hypot(det.x - gx, det.y - gy))
                if dist < best_d:
                    best, best_d = group, dist
            if best is None:
                groups.append([det.label, [det]])
            else:
                best[1].append(det)
    cubes = []
    for label, dets in groups:
        if len(dets) * 2 <= len(frames):
            continue
        cubes.append(CubeInfo(label,
                              float(np.median([d.x for d in dets])),
                              float(np.median([d.y for d in dets])),
                              float(np.median([d.z for d in dets])),
                              median_yaw([d.yaw for d in dets]),
                              confidence=min(1.0, len(dets) / len(frames))))
    return cubes


# 중심 (cx, cy), 방향 angle [deg], 크기 (길이 along, 폭 across) 인 사각형의 네 꼭짓점.
def _rect(cx, cy, angle, along, across):
    a = np.radians(angle)
    ax = np.array([np.cos(a), np.sin(a)])
    ay = np.array([-np.sin(a), np.cos(a)])
    c = np.array([cx, cy])
    return np.array([c + sx * ax * along / 2 + sy * ay * across / 2
                     for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))])


# 볼록 사각형 둘이 겹치는지 (분리축 판정).
def _overlap(p, q):
    for poly in (p, q):
        for i in range(4):
            edge = poly[(i + 1) % 4] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            a, b = p @ axis, q @ axis
            if a.max() <= b.min() or b.max() <= a.min():
                return False
    return True


# 큐브의 손가락 자리 네 곳 (0°+, 0°-, 90°+, 90°-) 의 (중심 방향 각도, 사각형 꼭짓점).
def finger_zones(cube, gap=GAP_MIN, width=FINGER_WIDTH):
    zones = []
    for base in (0.0, 90.0):
        for sign in (1.0, -1.0):
            angle = cube.yaw + base
            a = np.radians(angle)
            dist = sign * (CUBE_MM / 2 + gap / 2)
            zones.append((angle, _rect(cube.x + dist * np.cos(a), cube.y + dist * np.sin(a), angle, gap, width)))
    return zones


# 큐브마다 blocked 를 채운다. depth 는 컬러에 맞춘 깊이 영상 [mm], K 는 카메라 행렬 (둘 다 없어도 된다).
def grip_flags(cubes, depth=None, K=None, gap=GAP_MIN, width=FINGER_WIDTH):
    squares = [_rect(c.x, c.y, c.yaw, CUBE_MM, CUBE_MM) for c in cubes]
    for i, cube in enumerate(cubes):
        cube.blocked = [False] * 4
        for k, (angle, zone) in enumerate(finger_zones(cube, gap, width)):
            if any(_overlap(zone, sq) for j, sq in enumerate(squares) if j != i):
                cube.blocked[k] = True
            elif depth is not None and K is not None:
                sign = 1.0 if k % 2 == 0 else -1.0
                cube.blocked[k] = _something_high(cube, angle, sign, depth, K)
    return cubes


# 손가락 자리의 깊이를 본다. 바닥(큐브 윗면 + 25 mm)보다 PROBE_HIGH_MM 넘게 높은 점이 있으면 True.
# 점의 위치는 큐브 윗면 높이에서 잰다 (검출한 큐브 좌표가 윗면 기준이라 이웃 큐브·벽 윗면과 같은 기준이 된다).
# 화면 가운데에서 먼 큐브는 가운데 쪽 옆면이 같이 찍힌다. 그 자리는 장애물이 아니므로 건너뛴다.
# 깊이를 못 읽은 점(0)도 건너뛴다.
def _something_high(cube, angle, sign, depth, K):
    a = np.radians(angle)
    ax = np.array([np.cos(a), np.sin(a)])
    ay = np.array([-np.sin(a), np.cos(a)])
    floor_z = cube.z + CUBE_MM
    center = np.array([cube.x, cube.y])
    # 큐브 밑면이 윗면 높이 기준으로 보이는 자리: 가운데 쪽으로 25/floor_z 만큼 당겨진다
    base_center = center * (cube.z / floor_z)
    c, s = np.cos(np.radians(cube.yaw)), np.sin(np.radians(cube.yaw))
    half = CUBE_MM / 2 + SIDE_MARGIN
    h, w = depth.shape[:2]
    for along in PROBE_ALONG:
        for across in PROBE_ACROSS:
            p = center + sign * along * ax + across * ay
            d = p - base_center
            if abs(c * d[0] + s * d[1]) <= half and abs(-s * d[0] + c * d[1]) <= half:
                continue            # 자기 옆면
            u = int(round(p[0] * K[0, 0] / cube.z + K[0, 2]))
            v = int(round(p[1] * K[1, 1] / cube.z + K[1, 2]))
            if not (0 <= u < w and 0 <= v < h):
                continue
            z = float(depth[v, u])
            if z > 0 and z < floor_z - PROBE_HIGH_MM:
                return True
    return False
