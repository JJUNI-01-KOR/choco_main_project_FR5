# choco

비전 인식과 강화학습 기반 주문형 큐브 정렬·적재 로봇 시스템 (3차 메인프로젝트, 팀 CHOCO)

![PURPLE 3 주문 시연 (12/2, 빨리 감기)](docs/images/demo_purple3.gif)

주문 한 건은 **색 이름 + 숫자(1~3)** 다. 예: `RED 3`

1. **글자 나열**: 상자 1 에서 글자 큐브를 찾아 판 1 에 단어 순서로 놓는다. 숫자 큐브는 글자 줄 위 가운데. 막힌 큐브는 강화학습 정책으로 밀어서 틈을 만든다.
2. **색 큐브 쌓기**: 상자 2 에서 그 색 큐브를 집어 판 2 에 숫자만큼 쌓는다. 2층부터는 아래 큐브를 찍어 어긋난 만큼 옮겨 놓는다.
3. **벨트 보충**: 상자 2 에 모자라면 컨베이어로 받는다. 벨트 끝에서 색을 확인해 주문 색만 쌓고, 다른 색은 상자 2 에 내려놓는다.
4. **회수**: 탑과 글자를 상자의 빈 곳에 되돌리고 홈으로 간다. 어느 단계에서 실패해도 놓은 큐브를 회수한 뒤 홈으로 간다.

장비: Fairino FR5 (SW V3.9.7, IP 192.168.57.2) · Intel RealSense D435(손목) · DH PGEA-100-40-O 그리퍼 · 컨베이어 30×6 cm(아두이노, 끝단 센서) · ROS2 Humble / Ubuntu 22.04

![작업대 배치](docs/images/workcell.jpg)

왼쪽부터 컨베이어, 로봇, 상자 1(글자)·상자 2(색). 앞쪽 나무판이 판 1(글자 나열)과 판 2(탑).

설계 원본: [`docs/design/fr5_pick_place_design_v2.pdf`](docs/design/fr5_pick_place_design_v2.pdf)

## 리포지토리 구조

이 저장소 루트가 곧 ROS2 워크스페이스(`choco_ws`)다.

```
choco_ws/
├── src/
│   ├── fr5_interfaces/   # 커스텀 msg/srv (TaskCommand, TaskStatus, DetectCubes 등)
│   ├── fr5_bringup/      # 통합 launch (choco.launch.py), 컨베이어 시험 launch
│   ├── fr5_task/         # task_manager: 주문 상태 머신 + FR5 SDK (로봇을 움직이는 유일한 노드)
│   ├── fr5_vision/       # 색·글자 검출, 벨트 끝 보정, 잡기 판정
│   ├── fr5_conveyor/     # conveyor_node(pyserial) + 아두이노 펌웨어
│   └── fr5_gui/          # gui_node: 주문 입력, 3D 로봇·큐브 화면, 진행 상태, 비상 정지
├── tools/                # ROS2 밖에서 돌리는 도구 (yolo/ 학습·추론, calib/ 카메라 보정, vision/ 촬영)
├── models/               # 가중치 자리 (파일은 GitHub Release 로 공유)
├── docs/                 # 설계서, 상세 구조, 시험 기록
├── COMMIT_RULES.md       # 브랜치·커밋·PR 규칙
└── CONVENTIONS.md        # 네이밍·구조·파일 관리 규칙
```

패키지 내부 파일과 인터페이스는 [`docs/FOLDER_STRUCTURE.md`](docs/FOLDER_STRUCTURE.md) 참고.

Isaac Lab 밀기 학습 프로젝트는 별도 저장소에서 관리한다. 이 저장소에는 내보낸 정책 파일만 `models/` 로 들어온다.

## 처음 받기

```bash
sudo apt install -y git-lfs && git lfs install    # PC 마다 1회
git clone https://github.com/JJUNI-01-KOR/choco_main_project_FR5.git ~/choco_ws
cd ~/choco_ws
./scripts/setup-git-hooks.sh                      # 클론마다 1회
```

### 준비물 (PC 마다 1회)

| 준비물 | 위치 · 설치 |
|---|---|
| Fairino Python SDK | `~/fairino_course` (launch 가 PYTHONPATH 에 넣는다) |
| FR5 모델 (3D 화면용) | `~/fairino_course/ros2_ws` 의 `fairino_description` 을 빌드해 둔다 |
| 가상환경 (torch, ultralytics) | `~/venvs/choco_yolo`. 워크스페이스 밖에 둔다 |
| 모델 3개 | Release 에서 받아 `~/choco_ws/models/` 에: `letter_obb.pt`, `orient.pt`, `push_policy.pt` |
| 3D 화면 라이브러리 | `pip install --no-deps "pyqtgraph==0.13.3"` 와 `pip install PyOpenGL`. 버전을 꼭 지정한다 (안 하면 numpy 가 바뀌어 OpenCV 가 깨진다) |
| 아두이노 포트 권한 | `sudo usermod -aG dialout $USER` 후 다시 로그인 |

## 빌드·실행

```bash
source /opt/ros/humble/setup.bash
cd ~/choco_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch fr5_bringup choco.launch.py
```

launch 하나가 컨베이어 노드, task_manager(가상환경 파이썬), GUI 를 함께 켠다. GUI 에서 색과 층 수를 고르고 시작을 누르면 주문이 시작된다.

![GUI 화면](docs/images/gui.jpg)

| 인자 | 기본값 | 뜻 |
|---|---|---|
| `vel_move` | `0.0` | 이동 속도 상한 [%]. `0.0` 이면 `points.yaml` 의 구간별 속도표를 그대로 쓴다. **소수로 준다** (`15.0`. `15` 는 오류) |
| `gui` | `true` | GUI 를 같이 켤지 |
| `port` | `/dev/ttyACM0` | 아두이노 시리얼 포트 |
| `models` | `~/choco_ws/models` | 모델 폴더 |
| `venv_python` | `~/venvs/choco_yolo/bin/python` | torch 가 든 가상환경 파이썬 |

```bash
# 처음 돌릴 때는 느리게
ros2 launch fr5_bringup choco.launch.py vel_move:=15.0

# GUI 를 따로 켤 때
ros2 launch fr5_bringup choco.launch.py gui:=false
ros2 run fr5_gui gui_node
```

### GUI 없이 주문 보내기

`gui:=false` 로 켠 뒤 다른 터미널에서 `/task/command` 를 한 번 보낸다. `mode: 3` 은 통합 주문(글자 나열 + 같은 색 쌓기)이다.

```bash
cd ~/choco_ws && source install/setup.bash

# RED 3: 글자 RED3, 빨강 3층
ros2 topic pub --once /task/command fr5_interfaces/msg/TaskCommand "{mode: 3, letters: 'RED3', stack_colors: ['red', 'red', 'red']}"

# YELLOW 2: 글자 YELLOW2, 노랑 2층
ros2 topic pub --once /task/command fr5_interfaces/msg/TaskCommand "{mode: 3, letters: 'YELLOW2', stack_colors: ['yellow', 'yellow']}"

# 진행 상태 보기
ros2 topic echo /task/status

# 비상 정지 / 해제
ros2 topic pub --once /emergency_stop std_msgs/msg/Bool "{data: true}"
ros2 topic pub --once /emergency_stop std_msgs/msg/Bool "{data: false}"
```

- `letters` 는 색 이름 대문자 + 숫자, `stack_colors` 는 색 이름 소문자를 층 수만큼 적는다. 색: red, orange, yellow, green, blue, purple

- 로봇 없이 GUI 만 볼 때: `ros2 run fr5_gui fake_task` 와 `ros2 run fr5_gui gui_node`. `fake_task` 와 `task_manager` 는 같이 켜지 않는다 (둘 다 `/task/status` 를 내보낸다).
- 코드나 `points.yaml` 을 고친 뒤에는 다시 빌드한다. `ros2 run` · `ros2 launch` 는 설치본을 읽는다.
- 카메라는 한 프로그램만 열 수 있다. 전체 실행 중에는 촬영·보정 도구를 켜지 않는다.

### 비상 정지

GUI 의 비상 정지 버튼은 어떤 상태에서도 눌린다. 처음 돌리는 동작은 펜던트의 비상 정지 버튼을 손 닿는 곳에 두고 한다.

## 노드와 토픽

![시스템 구성](docs/images/architecture.png)

| 토픽 | 방향 | 내용 |
|---|---|---|
| `/task/command` | GUI → task_manager | 주문 (글자열, 탑 색 목록) |
| `/emergency_stop` | GUI → task_manager, conveyor_node | 비상 정지 |
| `/task/cleanup` · `/task/home` · `/task/gripper_open` | GUI → task_manager | 정리하기(회수), 홈으로, 그리퍼 열기 버튼 |
| `/task/status` | task_manager → GUI | 상태, 진행 개수, 경고 |
| `/joint_states` | task_manager → GUI | 관절 각도 + 그리퍼 값 (3D 화면용) |
| `/task/scan` | task_manager → GUI | 스캔한 큐브 위치 (3D 화면용) |
| `/task/grip` | task_manager → GUI | 잡힘 판정 |
| `/conveyor/cmd` | task_manager → conveyor_node | 벨트 가동 `S` · 정지 `X` |
| `/conveyor/sensor` | conveyor_node → task_manager | 끝단 도착 (아두이노가 센서로 직접 멈춘 뒤 알림) |

로봇, 그리퍼, 카메라는 task_manager 만 쓴다. 컨베이어는 conveyor_node 가 아두이노와 시리얼로 잇는다.

## 시험

```bash
cd ~/choco_ws
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest src/fr5_task/test src/fr5_vision/test -q
python3 -m pytest src/fr5_gui/test -q
```

## 카메라 보정

스캔 자세나 집는 자세를 바꾸면 다시 잰다. 도구는 `tools/calib/` 에 있고 카메라를 직접 열므로 다른 노드를 끄고 돌린다.

| 도구 | 재는 값 |
|---|---|
| `set_box2_cam.py` | 상자 2 카메라 → 로봇 변환 (`BOX2_CAM_A/T`) |
| `measure_box2_corners.py` | 상자 2 모서리 (`BOX2_CORNER_CUBES`) |
| `set_conv_end_target.py` | 벨트 끝 기준 픽셀·mm 환산값·방향 부호 (`CONV_END_TARGET_PX`, `CONV_END_MM_PER_PX`) |
| `measure_stack_ref.py` | 탑 정렬 보정 기준 (`STACK_REF_CAM_MM`) |

## 실물 결과

- 12/1: GUI 에서 `RED 3` 을 주문해 사람 손 없이 끝까지 돌았다. 1052초 (이동 속도 상한 15%).
- 12/2: `PURPLE 3` 주문을 시연했다. 글자 6개와 숫자 3 을 판 1 에 놓고, 보라 3층을 쌓은 뒤 회수했다 (영상 약 21분).
- 12/3: 3층을 놓을 때 생긴 문제 2건을 고쳤다. 2층 탑 위에 벨트 큐브를 3층으로 놓는 시험에서 확인했다.
  - 정렬 보정으로 손목 각도가 -180° 를 넘으면 이동이 실패했다 (err 112). 각도를 ±180° 안으로 되돌린다.
  - 2층 높이가 2 mm 높게 재진 날은 3층 큐브가 떠서 떨어졌다. 놓는 높이를 잰 높이 - 4 mm 로 내렸다 (`STACK_DEPTH_DZ`).

| RED 3 (12/1) | PURPLE 3 글자 (12/2) | PURPLE 3 탑 (12/2) |
|---|---|---|
| ![RED 3 결과](docs/images/result_red3.jpg) | ![PURPLE 3 글자](docs/images/result_purple3_letters.jpg) | ![PURPLE 3 탑](docs/images/result_purple3_tower.jpg) |

## 팀원 역할

| 이름 | 파트 | 주 파일 |
|---|---|---|
| 김예은 | 파트 1 글자 나열: 글자·방향 검출(YOLOv8-OBB), 강화학습 밀기 정책, 재잡기 | `letter_arrange.py`, `letter_pick.py`, `push_policy.py` |
| 권오민 | 파트 2 색 큐브 공급·회수: 색 검출(HSV), 카메라 보정, 빈 자리 찾기, GUI | `supply.py`, `return_tray.py`, `cam_map.py`, `gui_node.py`, `tools/calib/` |
| 김찬중 | 파트 3 벨트 보충·쌓기: 벨트 끝 위치 보정·색 판정, 탑 정렬 보정, 주문 상태 머신, 통합 launch, 컨베이어 | `conv_arrange.py`, `stack_fix.py`, `task_manager.py`, `choco.launch.py`, `conveyor_node.py` |

브랜치·커밋·PR 규칙은 [`COMMIT_RULES.md`](COMMIT_RULES.md), 네이밍·파일 관리 규칙은 [`CONVENTIONS.md`](CONVENTIONS.md) 참고.
