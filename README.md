# choco

Fairino FR5 큐브 픽앤플레이스 (3차 메인프로젝트)

- **모드 1 글자 나열**: 입력한 글자 큐브를 입력 순서대로 나열·검증한다. 붙어 있어 못 잡는 큐브는 밀어서 틈을 만든다 (규칙 밀기 → Isaac Sim 강화학습 정책).
- **모드 2 색상·수량 공급**: 지정 색 큐브를 지정 개수만큼 상자에서 집어 벨트에 올린다. 벨트 끝 센서에서 멈춘 큐브를 집어 나열하고, 끝나면 상자로 회수한다. 막힌 큐브는 모드 1과 같은 밀기를 쓴다.

장비: Fairino FR5 (SW V3.9.7) · Intel RealSense D435(손목) · DH PGEA-100-40-O 그리퍼 · 컨베이어 30×6cm(아두이노, 끝단 센서) · ROS2 Humble / Ubuntu 22.04

설계 원본: [`docs/design/fr5_pick_place_design_v2.pdf`](docs/design/fr5_pick_place_design_v2.pdf) (v1은 이력용으로 같은 폴더에 보관)

## 리포지토리 구조

이 저장소 루트가 곧 ROS2 워크스페이스(`choco_ws`)다. 루트에서 `colcon build` 하면 `build/ install/ log/`가 생기며 Git에서 제외된다.

```
choco_ws/                          # git repo 루트 = ROS2 워크스페이스
├── src/
│   ├── fr5_interfaces/            # 커스텀 msg/srv (DetectCubes.srv 등, 11/19 결정)
│   ├── fr5_bringup/               # 통합 launch · 카메라 설정
│   ├── fr5_task/                  # task_manager: 상태 머신 + FR5 SDK (로봇을 움직이는 유일한 노드)
│   ├── fr5_vision/                # vision_node: D435 색/글자 검출, 벨트 끝 보정, 잡기 판정
│   ├── fr5_conveyor/              # conveyor_node(pyserial) + 아두이노 펌웨어(firmware/conveyor/)
│   └── fr5_gui/                   # gui_node: PyQt5 입력·알림·비상 정지
├── tools/                         # ROS2 밖에서 돌리는 개발 도구
│   ├── yolo/                      # 사진 수집 · 학습 · 추론 테스트
│   └── calib/                     # ChArUco 핸드-아이, TARGET_PX 측정, ArUco 마커 생성
├── models/                        # 가중치 자리 (README만 커밋, 파일은 Release로 공유)
├── docs/                          # 설계서 · 상세 구조 · 시험 기록 · 트러블슈팅
├── scripts/
│   └── setup-git-hooks.sh         # .githooks/ 활성화
├── .githooks/                     # commit-msg · pre-commit
├── .github/                       # PR 템플릿
├── COMMIT_RULES.md                # 브랜치 · 커밋 · PR 규칙
├── CONVENTIONS.md                 # 네이밍 · 구조 · 파일 관리 · 마커 ID 규칙
├── .gitignore · .gitattributes · .editorconfig
```

패키지 내부 파일 설계와 인터페이스 초안은 [`docs/FOLDER_STRUCTURE.md`](docs/FOLDER_STRUCTURE.md) 참고. 실제 파일은 구현하는 시점에 필요한 것만 만든다.

Isaac Lab 밀기 학습 프로젝트(`pgea_description` 포함)는 **별도 저장소**에서 관리하고, 데스크탑(RTX 5080)에서 학습한다. 이 저장소에는 내보낸 정책 파일만 `models/`로 들어온다.

## 처음 받기 (클론)

```bash
sudo apt install -y git-lfs && git lfs install     # PC마다 1회
git clone https://github.com/<org>/<repo>.git ~/choco_ws
cd ~/choco_ws
./scripts/setup-git-hooks.sh                       # 클론마다 1회
git checkout develop
```

## 빌드·실행

```bash
source /opt/ros/humble/setup.bash
cd ~/choco_ws
colcon build --symlink-install
source install/setup.bash
# ros2 launch fr5_bringup choco.launch.py          # 패키지 생성 후
```

> YOLO를 쓰는 `fr5_vision`은 `~/yolo_env`(Python 3.10, `--system-site-packages`)를 활성화한 상태에서 빌드·실행한다. 가상환경은 워크스페이스 **밖**에 둔다 (colcon이 가상환경 안까지 뒤지지 않게).
>
> 아두이노는 PC에 USB로 연결한다. 시리얼 포트 권한이 없으면 `sudo usermod -aG dialout $USER` 후 다시 로그인.

## 팀원 역할

| 이름 | 파트 | 주 파일 |
|---|---|---|
| 김예은 | 모드 1 글자 나열, 밀기(모드 1·2 공용), 잡기 판정기 | `letter_arrange.py`, `push_policy.py`, `letter_detector.py`, `grasp_checker.py` |
| 김찬중 | 모드 2 벨트 끝 집기, 나열, 검증 | `conv_arrange.py`, `conv_end_locator.py` |
| 권오민 | 모드 2 공급, 회수(모드 1·2 공용), 핸드-아이 | `supply.py`, `return_tray.py`, `color_detector.py`, `tools/calib/` |
| 공용 | 상태 머신, 로봇 I/O, GUI | `task_manager.py`, `robot_io.py`, `gui_node.py` |
| 미정 | 컨베이어 | `conveyor_node.py`, `conveyor.ino` |

브랜치·커밋·PR 규칙은 [`COMMIT_RULES.md`](COMMIT_RULES.md), 네이밍·파일 관리 규칙은 [`CONVENTIONS.md`](CONVENTIONS.md) 참고.
