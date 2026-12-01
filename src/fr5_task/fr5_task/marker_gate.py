"""작업에 맞는 ArUco 마커를 확인하고 상자 스캔 자세로 간다 (김예은, 11/30).

  P_MARKER_ALL 로 이동 → 필요한 마커가 보이는지 확인 → 보이면 P_SCAN_BOX*_0 으로 이동
    상자 1 (글자 나열) : points.yaml MARKER_BOX1
    상자 2 (색 탑 쌓기): points.yaml MARKER_BOX2

마커는 "그 상자로 가도 된다" 는 신호로만 쓴다. 가는 위치는 티칭한 스캔 자세 그대로다.
마커가 안 보이거나 카메라에서 답이 없으면 상자로 가지 않는다.
이 파일은 ROS·카메라를 모른다. 마커 인식은 함수(detect)로 받는다.
  detect() -> 지금 보이는 마커 번호 집합, 카메라에서 답이 없으면 None
"""
import time

from .return_tray import speed

NO_MARKER = 'NO_MARKER'
VIEW_POINT = 'P_MARKER_ALL'
SETTLE_S = 0.5


class MarkerGate:
    def __init__(self, robot, points, detect, log=print):
        self.robot = robot
        self.pts = points
        self.detect = detect
        self.log = log

    def go(self, box):
        """상자 box(1, 2)의 마커가 보이면 그 스캔 자세로 가고 True. 아니면 마커 보기 자세에 서고 False."""
        marker = int(self.pts[f'MARKER_BOX{box}'])
        self.robot.move_point(VIEW_POINT)
        time.sleep(0 if self.robot.dry_run else SETTLE_S)
        seen = self.detect()
        if seen is None or marker not in seen:
            what = '카메라에서 답이 없음' if seen is None else f'보이는 마커 {sorted(seen)}'
            self.log(f'[마커] 상자 {box} 의 마커 {marker} 를 못 찾음 ({what}) → 상자로 가지 않음')
            return False
        self.log(f'[마커] 마커 {marker} 확인 → 상자 {box} 스캔 자세로')
        self.robot.move_point(f'P_SCAN_BOX{box}_0', vel=speed(self.robot, self.pts, 'VEL_RETURN'))
        return True
