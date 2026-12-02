"""주문 흐름용 카메라 (김찬중). D435 한 대를 한 번만 열어 세 파트가 돌려 쓴다.

D435 는 한 프로세스만 열 수 있다. task_manager 가 도는 동안 vision_node, stack_test(use_camera),
16_pick_run.py 는 같이 켤 수 없다.

  letters()  : 상자 1 글자 스캔 (김예은, tools/yolo/16_pick_run.py 의 detect 와 같다). 자동 노출
  box2()     : 상자 2 색 큐브 (권오민, vision_node.detect_colors 와 같다). 고정 노출
  markers()  : 지금 보이는 ArUco(DICT_4X4_50) 번호. 자동 노출 (marker_gate)
  belt_fix() : 벨트 끝 위치 보정 + 색 (김찬중, stack_test.make_corrector 와 같다). 고정 노출
  stack_height() : 판 2 탑 높이 [mm] (김찬중, 11/30). depth 만 쓴다

색 범위(HSV)는 고정 노출·화이트밸런스(65 / 5500)로 잰 값이고, 글자 모델은 자동 노출 사진으로 학습했다.
그래서 쓰는 쪽에 맞춰 노출 방식을 바꾸고, 바꾼 뒤에는 자리 잡을 때까지 프레임을 버린다.
"""
import os
import time

SIZE = (848, 480)                               # 벨트 끝 기준 픽셀·상자 2 변환이 이 크기로 잰 값이다
PROFILES = [(848, 480, 30), (848, 480, 15)]      # USB 3.0 에 꽂아 30 fps (12/01). 안 열리면 15 fps
SETTLE_FRAMES = 30                              # 노출 방식을 바꾼 뒤 버리는 장수
FRAMES = 7                                      # 한 번 판정에 쓰는 장수


class Vision:
    def __init__(self, points, log=print, letter_model='', orient_model='', conf=0.4):
        import numpy as np
        from fr5_vision.d435 import D435
        self.np = np
        self.pts = points
        self.log = log
        self.conf = conf
        self.yolo = self.net = None
        if letter_model:                        # 모델을 먼저 읽는다 (경로가 틀리면 카메라를 열기 전에 멈춘다)
            for path in (letter_model, orient_model):
                if not os.path.isfile(os.path.expanduser(path)):
                    raise FileNotFoundError(f'글자 모델 파일이 없다: {path}')
            from ultralytics import YOLO
            from fr5_vision.letter_orient import load_model
            from fr5_vision.smooth import DepthMedian, FaceTracker
            self.yolo = YOLO(os.path.expanduser(letter_model))
            self.net = load_model(os.path.expanduser(orient_model))
            self.med, self.tracker = DepthMedian(5), FaceTracker()
        self.cam = D435(profiles=PROFILES, log=log)
        if tuple(self.cam.size) != SIZE:
            self.cam.stop()
            raise RuntimeError(f'카메라 크기가 {self.cam.size} 다. {SIZE} 이어야 한다')
        self.sensor = self.cam.pipe.get_active_profile().get_device().first_color_sensor()
        self.K = np.array(self.cam.K)
        self._fixed = None                      # 지금 노출 방식 (True 고정, False 자동)

    def stop(self):
        self.cam.stop()

    # 노출 방식을 바꾼다. 이미 그 방식이면 아무것도 하지 않는다.
    def _exposure(self, fixed):
        if self._fixed == fixed:
            return
        import pyrealsense2 as rs
        self.sensor.set_option(rs.option.enable_auto_exposure, 0 if fixed else 1)
        self.sensor.set_option(rs.option.enable_auto_white_balance, 0 if fixed else 1)
        if fixed:
            self.sensor.set_option(rs.option.exposure, float(self.pts.get('CONV_CAM_EXPOSURE', 65.0)))
            self.sensor.set_option(rs.option.white_balance, float(self.pts.get('CONV_CAM_WB', 5500.0)))
        for _ in range(SETTLE_FRAMES):
            self.cam.grab()
        self._fixed = fixed
        self.log('카메라 노출: ' + ('고정 (색 큐브용)' if fixed else '자동 (글자용)'))

    # 로봇이 멈춘 뒤 흔들림이 가라앉기를 기다리고 버퍼에 남은 옛 프레임을 버린다.
    def _flush(self, n=10):
        time.sleep(0.3)
        for _ in range(n):
            self.cam.grab()

    # ---------------------------------------------------------------- 상자 1 글자
    def letters(self):
        from fr5_vision.letter_scan import scan_letters
        self._exposure(fixed=not bool(self.pts.get('LETTER_AUTO_EXPOSURE', True)))
        self._flush()
        bgr = depth = None
        for _ in range(FRAMES):
            bgr, d = self.cam.grab()
            depth = self.med.push(d)
        try:
            return scan_letters(bgr, depth, self.cam.K, self.yolo, self.net, self.tracker, conf=self.conf)
        except ValueError as e:                 # 바닥을 맞출 depth 가 부족함 등
            self.log(f'글자 판정 실패: {e}')
            return None

    # ---------------------------------------------------------------- 상자 2 색 큐브
    def box2(self):
        from fr5_vision.box_scan import grip_flags, merge_frames
        from fr5_vision.color_detector import HSV_BOX, detect_colors
        self._exposure(fixed=True)
        self._flush()
        frames, depth = [], None
        try:
            for _ in range(FRAMES):
                bgr, d = self.cam.grab()
                depth = d * 1000.0              # D435 도우미는 m, 색 검출은 mm
                frames.append(detect_colors(bgr, HSV_BOX, depth=depth, K=self.K))
            return grip_flags(merge_frames(frames), depth, self.K)
        except Exception as e:                  # 카메라 오류로 주문 전체가 죽지 않게 한다
            self.log(f'상자 2 판정 실패: {e}')
            return None

    # ---------------------------------------------------------------- ArUco 마커
    def markers(self):
        """여러 장 중 절반 넘게 보인 마커 번호 집합. 카메라 오류면 None."""
        import cv2
        try:
            self._exposure(fixed=False)
            self._flush()
            detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
            counts = {}
            for _ in range(FRAMES):
                ids = detector.detectMarkers(self.cam.grab()[0])[1]
                for i in set() if ids is None else {int(v) for v in ids.ravel()}:
                    counts[i] = counts.get(i, 0) + 1
            return {i for i, n in counts.items() if n * 2 > FRAMES}
        except Exception as e:                  # 카메라 오류로 주문 전체가 죽지 않게 한다
            self.log(f'마커 판정 실패: {e}')
            return None

    # ---------------------------------------------------------------- 판 2 탑 높이
    def stack_height(self):
        """지금 자리에서 판 2 를 내려다보고 탑 높이 [mm] 를 잰다. 못 찾으면 None."""
        from fr5_vision.stack_height import stack_height
        np = self.np
        try:
            self._flush()
            frames = []
            for _ in range(FRAMES):
                depth = self.cam.grab()[1]
                frames.append(np.where(depth > 0, depth * 1000.0, np.nan))      # m → mm, 0 = 값 없음
            depth = np.nanmedian(np.stack(frames), axis=0)
            roi = self.pts.get('STACK_DEPTH_ROI', [150, 120, 848, 480])       # 위쪽은 판 밖(바닥)이 보인다
            res = stack_height(depth, roi=tuple(roi))
        except Exception as e:      # 카메라 오류로 주문 전체가 죽지 않게 한다 (못 재면 고정 간격으로 쌓는다)
            self.log(f'탑 높이 재기 실패: {e}')
            return None
        if res is None:
            self.log('판 2 에서 탑이 안 보임')
            return None
        self.log(f'탑: 꼭대기 {res["top"]:.0f} mm, 판 {res["plate"]:.0f} mm → 높이 {res["height"]:.0f} mm')
        return res['height']

    def stack_fixer(self):
        """ConvArrange 의 correct_stack 으로 넣을 함수를 만든다 (12/01).

        큐브를 쥔 채 P_STACK2_PICKUP 에서 아래 큐브 윗면을 찍어 (dx, dy, drz) 를 돌려준다. 못 보면 None.
        회전은 색(채도)으로 윗면 테두리를 잡으므로 색 큐브용 고정 노출로 찍는다.
        """
        from fr5_vision.stack_height import stack_top
        from .stack_fix import stack_fix
        np, pts, log = self.np, self.pts, self.log
        roi = tuple(pts.get('STACK_DEPTH_ROI', [150, 120, 848, 480]))

        def correct_stack(layer):
            try:
                self._exposure(fixed=True)
                time.sleep(float(pts.get('STACK_FIX_SETTLE_S', 0.0)))   # 로봇이 완전히 멈춘 뒤 찍는다 (12/02)
                self._flush()
                frames, bgr = [], None
                for _ in range(FRAMES):
                    bgr, depth = self.cam.grab()
                    frames.append(np.where(depth > 0, depth * 1000.0, np.nan))   # m → mm, 0 = 값 없음
                top = stack_top(np.nanmedian(np.stack(frames), axis=0), self.K, bgr=bgr, roi=roi)
            except Exception as e:      # 카메라 오류로 주문 전체가 죽지 않게 한다 (못 보면 티칭값으로 놓는다)
                log(f'{layer}층 보정 찍기 실패: {e}')
                return None
            if top is not None:
                log(f'{layer}층 아래 윗면 ({top["by"]}): 중심 ({top["center_mm"][0]:.1f}, {top["center_mm"][1]:.1f}) mm, '
                    f'회전 {top["yaw"]:.1f}°, 높이 {top["height"]:.0f} mm')
            return stack_fix(top, layer, pts, log=log)

        return correct_stack

    # ---------------------------------------------------------------- 벨트 끝
    def belt_fixer(self):
        """ConvArrange 의 correct_pick 으로 넣을 함수를 만든다. 부르고 나면 .last_color 에 색 이름이 있다."""
        from fr5_vision.color_detector import HSV_SETS
        from fr5_vision.conv_end_locator import correct, cube_color, find_cube
        pts, log = self.pts, self.log
        target = pts['CONV_END_TARGET_PX']
        mm_per_px = float(pts['CONV_END_MM_PER_PX'])
        sign_x = float(pts.get('CONV_END_SIGN_X', 1))
        sign_y = float(pts.get('CONV_END_SIGN_Y', -1))
        limit = float(pts.get('CONV_END_MAX_FIX_MM', 15.0))

        def belt_fix():
            self._exposure(fixed=True)
            self._flush(15)
            img = self.cam.grab()[0]
            found = find_cube(img, near=target)
            belt_fix.last_color = cube_color(img, found, HSV_SETS['conv']) if found is not None else None
            log(f'벨트 끝 색: {belt_fix.last_color}')
            fix = correct(img, target, mm_per_px, sign_x=sign_x, sign_y=sign_y)
            if fix is None:
                return None
            dx, dy, drz = fix
            if abs(dx) > limit or abs(dy) > limit:
                log(f'보정값이 너무 큼 ({dx:.1f}, {dy:.1f}) mm → 무시하고 티칭값 사용')
                return None
            if not pts.get('CONV_END_USE_YAW', False):
                drz = 0.0
            return dx, dy, drz

        belt_fix.last_color = None
        return belt_fix


# ---------------------------------------------------------------------------- dry_run 용 가짜
class FakeVision:
    """카메라 없이 흐름만 볼 때 쓴다. 상자 2 에 주문 색이 box 개 있고, 벨트에는 belt 순서로 큐브가 온다."""

    def __init__(self, color, box=1, belt=()):
        self.color, self.box, self.belt = color, box, list(belt)

    def stop(self):
        pass

    def box2(self):
        from types import SimpleNamespace
        cube = lambda label, x, y: SimpleNamespace(label=label, x=x, y=y, z=390.0, yaw=10.0,     # noqa: E731
                                                   grip_ok_0=True, grip_ok_90=True)
        cubes = [cube(self.color, -40.0 + 80.0 * i, 0.0) for i in range(self.box)]
        self.box = max(0, self.box - 1)         # 부를 때마다 하나씩 집혀 나간 것으로 본다
        return cubes + [cube('red' if self.color != 'red' else 'blue', 0.0, -60.0)]

    def markers(self):
        return {1, 2}

    def stack_height(self):
        self.layers = getattr(self, 'layers', 0) + 1     # 부를 때마다 한 층 더 쌓인 것으로 친다
        return 25.0 * self.layers + 1.0

    def stack_fixer(self):
        def correct_stack(layer):
            return 0.0, 0.0, 0.0
        return correct_stack

    def belt_fixer(self):
        def belt_fix():
            belt_fix.last_color = self.belt.pop(0) if self.belt else None
            return 0.0, 0.0, 0.0
        belt_fix.last_color = None
        return belt_fix


class FakePicker:
    """카메라·모델 없이 글자 흐름만 볼 때 쓴다. 필요한 글자를 하나씩 집은 것으로 친다."""

    def __init__(self, robot, points):
        self.robot, self.pts = robot, points
        self.carry_pose = None
        self.picked = []

    def pick(self, needed):
        from .letter_pick import OK, PickResult
        label = sorted(k for k, v in needed.items() if v > 0)[0]
        self.robot.move_point('P_SCAN_BOX1_0')
        self.carry_pose = self.pts.pose('P_SLOT1_1')
        x = 100.0 + 30.0 * len(self.picked)            # 상자 1 에서 집은 자리 (회수 때 자리가 모자라면 쓴다)
        self.picked.append(label)
        return PickResult(OK, label, x=x, y=-550.0, final_rz=float(self.pts['PLACE_RZ_DEG']),
                          place_rz=float(self.pts['PLACE_RZ_DEG']))
