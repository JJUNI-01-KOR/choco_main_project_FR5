"""글자 큐브를 집어서 글자 위쪽이 정해진 쪽을 보게 놓는 손목 각도 계산 (김예은).

ROS 도 로봇도 모르는 순수 계산이다. 각도는 전부 base 에서 위에서 내려다본 반시계 방향이
양수이고 base +x 가 0° 다 (사진 각도만 예외: 화면 좌표, x 오른쪽 0°, 아래쪽 +90°).

흐름
  1. 스캔 자세에서 큐브 하나의 글자 위쪽 사진 각도 θ_img 를 구한다 (fr5_vision/letter_orient.py).
  2. image_up_to_base 로 base 각도 θ_up 으로 바꾼다.
     카메라 x 축이 base 에서 가리키는 각도 = 스캔 때 TCP rz + LETTER_CAM_YAW (공구에 붙은 카메라의
     고정 오프셋. 한 번 재서 points.yaml 에 적는다).
  3. 판 1 에 놓을 때 그리퍼 각도는 고정이다 (PLACE_RZ, 손가락이 줄과 직각).
     글자 위쪽이 놓은 뒤 FACE(base 각도)를 보려면 집을 때 rz 를
         rz_grasp = PLACE_RZ + θ_up - FACE
     로 잡으면 된다. 큐브를 쥔 채로는 돌리지 않는다.
  4. PLACE_RZ - FACE 가 90° 의 배수여야 한다 (그래야 집는 각도가 큐브 모서리와 나란하다).
     아니면 손가락이 큐브 모서리를 비스듬히 문다. check_place_config 로 확인한다.
"""


def wrap180(deg):
    """(-180, 180] 로."""
    d = (deg + 180.0) % 360.0 - 180.0
    return 180.0 if d == -180.0 else d


def angle_diff(a, b):
    """두 각도의 차이 (0~180)."""
    return abs(wrap180(a - b))


def image_up_to_base(theta_img_deg, cam_x_base_deg):
    """사진 각도(x 오른쪽 0°, 아래쪽 +) → base 각도.

    위에서 내려다본 사진은 거울상이 아니라서 사진의 시계 방향이 base 의 시계 방향이다.
    """
    return wrap180(cam_x_base_deg - theta_img_deg)


def calibrate_cam_yaw(theta_img_deg, up_base_deg, scan_rz_deg=0.0):
    """글자 위쪽을 base 각도 up_base_deg 로 놓은 큐브를 찍었을 때 LETTER_CAM_YAW 를 구한다.

    scan_rz_deg: 그 사진을 찍은 자세의 TCP rz. (카메라 x 축 각도 = scan_rz + LETTER_CAM_YAW)
    """
    cam_x = up_base_deg + theta_img_deg
    return wrap180(cam_x - scan_rz_deg)


def grasp_rz(up_base_deg, place_rz_deg, face_deg):
    """집을 때 TCP rz [deg]. 놓을 때 rz = place_rz 면 글자 위쪽이 face_deg 를 본다."""
    return wrap180(place_rz_deg + up_base_deg - face_deg)


def upright_after_place(up_base_deg, grasp_rz_deg, place_rz_deg):
    """grasp_rz 로 집어 place_rz 로 놓았을 때 글자 위쪽 base 각도 (시험·검증용)."""
    return wrap180(up_base_deg + (place_rz_deg - grasp_rz_deg))


def check_place_config(place_rz_deg, face_deg, tol_deg=2.0, strict=False):
    """PLACE_RZ - FACE 가 90° 의 배수인지. 아니면 False (strict=True 면 예외)."""
    off = (place_rz_deg - face_deg) % 90.0
    off = min(off, 90.0 - off)
    ok = off <= tol_deg
    if not ok and strict:
        raise ValueError(f'PLACE_RZ({place_rz_deg}) - LETTER_UP_DEG({face_deg}) 가 90° 의 배수에서 '
                         f'{off:.1f}° 어긋남 → 집는 손가락이 큐브 모서리와 비스듬해진다')
    return ok


def nearest_equivalent(rz_deg, ref):
    """같은 방향을 가리키는 rz + 360n 중 ref 에 가장 가까운 값 (손목이 덜 돌게)."""
    return rz_deg + 360.0 * round((ref - rz_deg) / 360.0)
