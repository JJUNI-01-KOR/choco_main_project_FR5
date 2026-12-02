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
  5. 상자에서는 밀기로 틈이 열린 축으로만 집을 수 있다. 3 의 rz 는 손가락이 글자의 위·아래 면을
     잡는 방향이다 (놓을 때 손가락이 줄과 직각이라 옆 큐브와 안 부딪힌다). 좌·우 면 쪽만 열렸으면
     그 방향으로 집어서 빈 자리(P_REORIENT)에 손목을 돌려 반듯하게 내려놓고, 위·아래 면으로 다시 잡는다.
     돌릴 각은 상자 → 자리, 자리 → 글자 자리 두 구간에 나눈다 (spot_variants 중에서 letter_pick 이 고른다).
"""
from dataclasses import dataclass, replace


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


@dataclass
class GraspPlan:
    final_rz: float             # 판 1 에 놓기 전에 마지막으로 집는 rz (손가락이 글자 위·아래 면을 잡음)
    first_rz: float = None      # 중간 재잡기가 필요할 때 처음 집는 rz (좌·우 면). 없으면 None
    place_rz: float = None      # 이 계획으로 집었을 때 판 1 에 놓는 rz (대체 계획이면 PLACE_RZ_DEG + 180°)
    spot_rz: float = None       # 재잡기 자리에 내려놓는 rz (spot_variants 가 채운다)

    @property
    def regrasp(self):
        return self.first_rz is not None

    @property
    def last_rz(self):
        """판으로 옮기기 직전에 쥔 rz. 재잡기면 큐브가 자리에서 (spot_rz - first_rz) 만큼 돈 것을 따라간다."""
        return wrap180(self.final_rz + self.spot_rz - self.first_rz) if self.regrasp else self.final_rz


def spot_variants(plan):
    """재잡기 자리에 큐브가 반듯하게 놓이는 네 가지 계획 (글자 방향은 90° 단위로 다르다).

    놓는 rz 가 place_rz + 90°k 면 큐브 모서리가 놓는 자세의 축과 나란해진다. 어느 것이든 다시 잡는
    last_rz 가 따라 돌기 때문에 판에서는 글자가 정면으로 선다.
    """
    return [replace(plan, spot_rz=wrap180(plan.place_rz + 90.0 * k)) for k in range(4)]


def plan_options(up_base_deg, open_up_down, open_left_right, place_rz_deg, face_deg, ref_rz_deg=None):
    """열린 축에 따라 가능한 집기 계획을 좋은 순서로. 둘 다 막혔으면 [] (더 밀어야 한다).

    open_up_down   : 글자 위쪽·아래쪽 면 사이로 손가락이 들어갈 수 있다
    open_left_right: 글자 왼쪽·오른쪽 면 사이로 들어갈 수 있다
    ref_rz_deg     : 지금 TCP rz (스캔 자세). 좌·우 면을 잡는 두 방향 중 손목이 덜 도는 쪽을 먼저 둔다

    놓는 rz 는 place_rz_deg 를 그대로 쓰는 계획이 앞이다. rz 를 180° 바꿔 놓으면 J6 가 한계 가까이(159.7°)라
    판으로 가며 반대로 크게 돈다 (11/26 실물). 반대쪽에서 집고 놓는 rz 도 180° 바꾸는 계획은 손목 한계로
    갈 수 없을 때만 쓰는 대체다 (뒤에 둔다). 그리퍼는 대칭이라 둘 다 같은 면 쌍을 잡는다.
    """
    if not open_up_down and not open_left_right:
        return []
    raw = grasp_rz(up_base_deg, place_rz_deg, face_deg)
    options = []
    for flip in (0.0, 180.0):
        final = wrap180(raw + flip)
        place = wrap180(place_rz_deg + flip)
        if open_up_down:
            options.append(GraspPlan(final_rz=final, place_rz=place))
            continue
        ref = final if ref_rz_deg is None else ref_rz_deg
        # 좌·우 면을 잡는 rz 는 final ± 90°. 둘은 같은 면 쌍을 잡고 손가락만 180° 뒤바뀐다
        for first in sorted((wrap180(final + 90.0), wrap180(final - 90.0)), key=lambda r: angle_diff(r, ref)):
            options.append(GraspPlan(final_rz=final, first_rz=first, place_rz=place))
    return options


def plan_grasp(up_base_deg, open_up_down, open_left_right, place_rz_deg, face_deg, ref_rz_deg=None):
    """가장 좋은 집기 계획 하나 (plan_options 의 첫째). 둘 다 막혔으면 None."""
    options = plan_options(up_base_deg, open_up_down, open_left_right, place_rz_deg, face_deg, ref_rz_deg)
    return options[0] if options else None


def closing_axis_deg(rz_deg, place_rz_deg, face_deg):
    """이 rz 에서 손가락이 닫히는 축의 base 각도 (0~180). 놓는 자세에서는 글자 위쪽 방향과 나란하다."""
    return (rz_deg + (face_deg - place_rz_deg)) % 180.0


def finger_axis_deg(rz_deg, grip_axis_deg, ref_rz_deg, turn_sign=1.0):
    """이 rz 에서 손가락이 닫히는 축의 base 각도 (0~180).

    기준 자세(rz = ref_rz_deg)에서 손가락이 grip_axis_deg 방향으로 벌어진다는 실측값
    (points.yaml GRIP_AXIS_DEG, GRIP_TURN_SIGN, 기준 = P_BOX2_DROP 의 rz)을 쓴다.
    """
    return (grip_axis_deg + turn_sign * (rz_deg - ref_rz_deg)) % 180.0


def check_fingers_across_row(place_rz_deg, face_deg, grip_axis_deg, ref_rz_deg, turn_sign=1.0,
                             tol_deg=5.0, strict=False):
    """놓는 자세에서 손가락이 글자 위·아래 방향(= 줄과 직각)으로 닫히는지.

    줄과 나란히 닫히면 손가락이 옆 큐브 사이로 들어가 부딪힌다. 이 검사가 plan_grasp 의 전제다
    (rz 가 글자 위·아래 면을 잡는 방향이라는 가정).
    """
    axis = finger_axis_deg(place_rz_deg, grip_axis_deg, ref_rz_deg, turn_sign)
    diff = abs(axis - face_deg % 180.0)
    diff = min(diff, 180.0 - diff)
    ok = diff <= tol_deg
    if not ok and strict:
        raise ValueError(f'놓는 자세(rz {place_rz_deg:.1f}°)에서 손가락이 {axis:.1f}° 축으로 닫힘 → 글자 위쪽 '
                         f'{face_deg:.1f}° 와 {diff:.1f}° 어긋남. 줄과 나란히 닫혀 옆 큐브와 부딪힌다. '
                         f'rz 를 {suggest_place_rz(face_deg, grip_axis_deg, ref_rz_deg, turn_sign)} 근처로 티칭')
    return ok


def suggest_place_rz(face_deg, grip_axis_deg, ref_rz_deg, turn_sign=1.0):
    """손가락이 글자 위·아래 방향으로 닫히는 rz 두 개 (180° 차이, 같은 축)."""
    base = ref_rz_deg + turn_sign * (face_deg - grip_axis_deg)
    return tuple(round(r, 2) for r in (wrap180(base), wrap180(base + 180.0)))
