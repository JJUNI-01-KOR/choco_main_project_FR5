# choco 상세 폴더 구조 설계 (참고용)

> 실제 구현 때 참고하는 상세 설계다. 지금 리포에는 패키지 폴더(`.gitkeep`)만 있고,
> 아래 파일은 각 기능을 구현하는 시점에 필요한 만큼 만든다. 근거: `docs/design/fr5_pick_place_design_v2.pdf` 6·7·9절.

## src/

```
src/
├── fr5_interfaces/              # ament_cmake. 모든 패키지가 의존 (11/19 결정)
│   ├── msg/  CubeDetection.msg · TaskCommand.msg · TaskStatus.msg
│   └── srv/  DetectCubes.srv
│
├── fr5_bringup/                 # ament_python
│   ├── launch/  choco.launch.py          # task_manager + vision + conveyor + gui 한 번에
│   │            vision_only.launch.py    # 카메라·검출만 (로봇 없이 테스트)
│   └── config/  camera.yaml              # D435 해상도, 노출·화이트밸런스 고정값
│
├── fr5_task/                    # ament_python. ★ 로봇을 움직이는 유일한 노드
│   ├── fr5_task/
│   │   ├── task_manager.py      # 공용   상태 머신(별도 스레드), FR5 SDK 연결(1번만), 좌표 변환,
│   │   │                        #        로봇 에러·안전정지 주기 감시 → /emergency_stop 발행
│   │   ├── robot_io.py          # 공용   MoveJ/MoveL/StopMotion/그리퍼/파지 확인, mm ↔ % 변환
│   │   ├── supply.py            # 권오민 COUNT_CHECK · SCAN · PICK · PLACE_CONV → P_CONV_END_WAIT
│   │   ├── return_tray.py       # 권오민 RETURN (모드 1·2 공용, 놓기 전 빈자리 depth 확인)
│   │   ├── conv_arrange.py      # 김찬중 벨트 끝 대기 · 끝단 집기 · ARRANGE · VERIFY → P_SCAN_TRAY_0
│   │   ├── letter_arrange.py    # 김예은 모드 1 입력 매핑 · 집어 놓기 · 자리 좌표 검증 · 수정
│   │   ├── push_policy.py       # 김예은 밀기 (모드 1·2 공용). RulePusher(규칙 ②) / RLPusher(정책)
│   │   │                        #        같은 인터페이스, 시작점 depth 확인 · 출력 clip 포함
│   │   └── records.py           # 공용   작업별 성공 여부·재시도·소요 시간 기록
│   ├── config/
│   │   ├── points.yaml          # 티칭 포인트, HSV, 속도, 그리퍼 값 (설계서 4.3·4.4·5.3·5.4·7.4)
│   │   └── calibration.yaml     # T_CAM2TOOL, TARGET_PX (D435 장착 후 실측, 그전엔 null)
│   ├── package.xml · setup.py · setup.cfg · resource/fr5_task
│
├── fr5_vision/                  # ament_python
│   ├── fr5_vision/
│   │   ├── vision_node.py       # 공용   pyrealsense2 직접 읽기, /detect_cubes 서버, 디버그 압축 영상 발행
│   │   ├── color_detector.py    # 권오민 HSV + minAreaRect
│   │   ├── letter_detector.py   # 김예은 YOLO-OBB + 밑줄 방향 판정
│   │   ├── conv_end_locator.py  # 김찬중 벨트 끝에 멈춘 큐브 위치 → P_CONV_END_PICK 보정량(mm)
│   │   └── grasp_checker.py     # 김예은 손가락 영역 판정 (GAP_MIN 18mm, 10mm 솟음 5%, depth 0 따로 셈)
│   └── package.xml · setup.py · setup.cfg · resource/fr5_vision
│
├── fr5_conveyor/                # ament_python
│   ├── fr5_conveyor/conveyor_node.py     # pyserial ↔ /conveyor/cmd, /conveyor/sensor (S/X/A/R)
│   └── firmware/conveyor/conveyor.ino    # 끝단 센서 감지 시 스스로 정지 후 'A' 송신
│
└── fr5_gui/                     # ament_python
    └── fr5_gui/gui_node.py      # PyQt5: 모드·색·개수·글자 입력(같은 글자 금지, 최대 약 10자리),
                                 #        상태·경고 표시, 비상 정지
```

v1 대비 삭제: `belt_tracker.py`(oCam 추적), `/belt_cube` 토픽, `BeltCube.msg`, `track_arrange.py` → `conv_arrange.py`로 이름 변경. oCam은 맡은 일이 없으며(발표용 녹화 후보) 코드를 만들지 않는다.

## 인터페이스 초안 [제안] — 11/21 동결 대상

```
# srv/DetectCubes.srv
string mode            # "color" | "letter"
string target          # 색 이름 또는 글자 클래스. 빈 문자열 = 전부
---
bool success
string message
fr5_interfaces/CubeDetection[] cubes
```

```
# msg/CubeDetection.msg
string label                       # "blue" / "giyeok" / "A"
float32 confidence
geometry_msgs/Point position_cam   # 카메라 기준 [m]
float32 grasp_yaw_deg              # 잡을 손목 각도 0~90
float32 letter_yaw_deg             # 글자 방향 0~360, 색 모드는 -1
bool open_0                        # 0° 축 양쪽 틈 >= GAP_MIN(18mm)
bool open_90                       # 90° 축 양쪽 틈 >= GAP_MIN(18mm)
```

`graspable`은 `open_0 or open_90`으로 계산하고 따로 두지 않는다. 밀기 정책의 관측(이웃 최대 8개, 가까운 순 정렬)도 이 목록으로 만든다.

## config/points.yaml 그리퍼 부분 (설계서 7.4)

```yaml
gripper:                    # DH PGEA-100-40-O
  MM_PER_PCT: 0.44          # 0% = 0 mm (닫힘), 100% = 44 mm (열림)
  GRIP_OPEN_PCT: 70         # 30.8 mm
  GRIP_OK_RANGE: [56, 60]   # 25 mm 큐브 실측 57%
  TCP: [0, 0, 160, 0, 0, 0] # mm, deg
  FINGER_LENGTH: 33.0
  FINGER_TIP_THICK: 3.0
  FINGER_FULL_THICK: 15.0   # 끝에서 15 mm 지점부터
  FINGER_WIDTH: 20.0        # 가정, 실측 필요
  Z_TIP_ABOVE_FLOOR: 12.0
  GAP_MIN: 18.0             # 잡기 판정 최소 틈
```

## tools/

```
tools/
├── yolo/
│   ├── capture.py               # D435 고정 노출로 사진 수집 (스페이스=저장)
│   ├── data.yaml.example        # 절대 경로가 들어가므로 .example로 커밋, 각자 복사
│   ├── train.sh                 # yolo obb train ... fliplr=0 flipud=0 degrees=180
│   └── infer_test.py            # 실시간 추론 + 글자 방향 + 카메라 3D 좌표 확인
└── calib/                       # 권오민
    ├── make_markers.py          # DICT_4X4_50 마커·ChArUco 보드(5×7) 인쇄용 이미지 생성
    ├── charuco_handeye.py       # 자세 여러 개 수집 → T_CAM2TOOL → calibration.yaml
    └── measure_target_px.py     # 재촬영 높이에서 TCP 바로 아래 픽셀(TARGET_PX) 측정
```

## docs/

```
docs/
├── design/          fr5_pick_place_design_v1.pdf (이력), fr5_pick_place_design_v2.pdf (현재)
├── tests/           T-NN_<이름>.md, data/T-NN_*.csv
├── troubleshooting/ TASK · ROBOT · GRIPPER · VISION · CONVEYOR · GUI · RL · CALIB · INFRA (.md)
└── FOLDER_STRUCTURE.md
```

## 패키지 만드는 명령 (각 기능 브랜치에서)

```bash
cd ~/choco_ws/src
rm -f fr5_task/.gitkeep && rmdir fr5_task              # 빈 폴더를 지우고 ros2 pkg create로 다시 만든다
ros2 pkg create fr5_task --build-type ament_python \
  --dependencies rclpy fr5_interfaces --node-name task_manager
ros2 pkg create fr5_interfaces --build-type ament_cmake \
  --dependencies geometry_msgs                           # msg/srv는 ament_cmake + rosidl
```

## 저장소 밖에 두는 것

| 대상 | 위치 | 이유 |
|---|---|---|
| YOLO용 Python 3.10 가상환경 | `~/yolo_env` | 워크스페이스 안에 두면 colcon이 뒤진다 |
| YOLO 데이터셋 | `~/cube_dataset` | 용량 큼 |
| Isaac Lab 밀기 학습 프로젝트 + `pgea_description` | 별도 저장소, 데스크탑(RTX 5080)에서 학습 | Python 3.11 환경 분리 (설계서 3.5) |
| Fairino Python SDK | 각 PC에 설치 (`GetGripperCurPosition` 지원 버전 이상) | 설치 방법은 팀 확정 후 README에 추가 |
