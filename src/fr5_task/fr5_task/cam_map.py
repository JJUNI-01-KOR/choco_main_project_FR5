# 카메라 좌표 → 로봇 좌표 변환 (권오민). 수직으로 내려다보는 스캔 자세에서만 쓴다.
#
# 카메라가 바닥을 똑바로 내려다보면, 카메라 기준 (x, y) [mm] 와 로봇 base 기준 (X, Y) 사이는
#   [X, Y] = 촬영 순간의 TCP [X, Y] + A · [x, y] + T
# 로 쓸 수 있다. A (2×2) 는 카메라가 손목에 붙은 방향, T 는 카메라가 TCP 에서 떨어진 거리다.
# 큐브를 로봇이 아는 자리 세 곳 이상에 놓고 찍어서 A 와 T 를 구한다 (tools/calib/set_box2_cam.py).
#
# 핸드-아이(T_CAM2TOOL, 설계서 8.2)의 평면 판이다. 손목 방향(rz)이 측정 때와 같은 자세에서만 맞는다.
# 스캔 자세 P_SCAN_BOX2_0/_1/_2 는 방향이 같다 (11/25 확인). 핸드-아이가 끝나면 그쪽으로 바꾼다.
import math

import numpy as np


# samples: [(cam_x, cam_y, base_x - tcp_x, base_y - tcp_y), ...] 세 개 이상.
# 반환: (A 2×2 리스트, T [tx, ty], 남은 오차의 최댓값 mm)
def fit(samples):
    s = np.asarray(samples, float)
    if len(s) < 3:
        raise ValueError('측정 점이 3개 이상 있어야 한다')
    M = np.column_stack([s[:, 0], s[:, 1], np.ones(len(s))])
    sol_x, *_ = np.linalg.lstsq(M, s[:, 2], rcond=None)
    sol_y, *_ = np.linalg.lstsq(M, s[:, 3], rcond=None)
    A = [[float(sol_x[0]), float(sol_x[1])], [float(sol_y[0]), float(sol_y[1])]]
    T = [float(sol_x[2]), float(sol_y[2])]
    err = max(math.hypot(M[i] @ sol_x - s[i, 2], M[i] @ sol_y - s[i, 3]) for i in range(len(s)))
    return A, T, float(err)


# 카메라 기준 (x, y) 를 base 기준 (X, Y) 로. tcp_xy 는 찍는 순간의 TCP 위치.
def to_base(cam_xy, tcp_xy, A, T):
    x, y = cam_xy
    return (tcp_xy[0] + A[0][0] * x + A[0][1] * y + T[0],
            tcp_xy[1] + A[1][0] * x + A[1][1] * y + T[1])


# 그림에서 본 방향 [deg] 을 base 기준 방향 [deg] 으로 (A 로 방향 벡터를 옮겨서 구한다).
def angle_to_base(yaw_img, A):
    a = math.radians(yaw_img)
    dx = A[0][0] * math.cos(a) + A[0][1] * math.sin(a)
    dy = A[1][0] * math.cos(a) + A[1][1] * math.sin(a)
    return math.degrees(math.atan2(dy, dx))


# 각도를 -45~45 로 접는다 (정육면체는 90° 돌려도 같다).
def fold(angle):
    return (angle + 45.0) % 90.0 - 45.0


# 큐브를 잡으려면 손목을 기준 자세에서 몇 도 돌려야 하는지 [deg, -45~45].
#   yaw_img : 큐브의 그림 기준 회전각
#   ref_yaw : 그리퍼가 기준 자세로 물었다 놓은 큐브가 그림에서 보인 회전각 (측정 도구가 잰 값)
# 그리퍼가 닫는 방향은 큐브의 "0° 축" 이다. 90° 축으로 잡으려면 여기에 90 을 더한다.
def grip_turn(yaw_img, ref_yaw, A):
    return fold(angle_to_base(yaw_img, A) - angle_to_base(ref_yaw, A))
