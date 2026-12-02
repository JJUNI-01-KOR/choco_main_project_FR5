# Naming & Code Conventions

> choco 팀의 네이밍·구조 규칙. Git 규칙은 [`COMMIT_RULES.md`](./COMMIT_RULES.md). 변경은 그 문서 6절 절차를 따른다.
> 근거 설계서: `docs/design/fr5_pick_place_design_v2.pdf`

| 표기 | 의미 |
|---|---|
| `[확정]` | 리포에 반영됐거나 팀이 결정한 규칙 |
| `[제안]` | 초안. 해당 부분 구현 전에 합의해 `[확정]`으로 올린다 |

## 1. 공통 표기 [확정]

| 대상 | 표기 | 예시 |
|---|---|---|
| 패키지·노드·토픽·파라미터·파일 | `snake_case` | `fr5_vision`, `letter_arrange.py` |
| 상태 이름 | `UPPER_SNAKE_CASE` | `COUNT_CHECK`, `PLACE_CONV` |
| 티칭 포인트·설정 상수 | `UPPER_SNAKE_CASE` | `P_CONV_END_WAIT`, `GRIP_OPEN_PCT` |
| Python 클래스·Qt 위젯 | `PascalCase` | `TaskManager`, `MainWindow` |
| 브랜치 | 소문자 + 하이픈 | `feature/letter-detector` |

**한글 금지**: 패키지·노드·토픽·파라미터·파일명·폴더명·브랜치명·YOLO 클래스 이름. 한글은 주석·문서·커밋 subject에만 쓴다. (한글 자음 클래스는 `giyeok`, `nieun` …)

**단위**: 설정값 이름이나 주석에 단위를 적는다. 길이는 mm, 각도는 deg, 그리퍼는 % (0% = 닫힘 0mm, 100% = 열림 44mm. 공식 예제와 방향이 반대이므로 mm ↔ % 변환은 `robot_io.py`에서만 한다).

## 2. 리포 구조 [확정]

리포 루트 = ROS2 워크스페이스. 최상위 폴더는 아래 다섯 개로 고정한다.

| 경로 | 내용 |
|---|---|
| `src/` | ROS2 패키지 (`fr5_` 접두, 11/19 `fr5_interfaces` 결정에 맞춤) |
| `tools/` | ROS2 밖에서 쓰는 개발 도구 (수집·학습·캘리브레이션) |
| `models/` | 가중치 자리 (README만 커밋) |
| `docs/` | 설계서·상세 구조·시험·트러블슈팅 |
| `scripts/` | 저장소 설정 스크립트 |

**최상위 신설 금지.** 새 산출물은 위 중 맞는 곳 하위에 둔다. 빌드 산출물(`build/ install/ log/`)은 예외(Git 제외).

## 3. 파일 관리 [확정]

### 3.1 커밋 대상과 제외 대상

| 구분 | 대상 | 이유 |
|---|---|---|
| 커밋 | launch, `config/*.yaml`(티칭 포인트·HSV·그리퍼 값·캘리브레이션 결과) | 실행 재현의 근거 |
| 커밋 | 아두이노 `.ino`, msg/srv | 하드웨어·인터페이스의 유일한 기록 |
| 커밋 | 시험 결과 CSV (`docs/tests/data/T-NN_*.csv`) | 수치의 출처 |
| 제외 | `build/ install/ log/ __pycache__/` | 빌드로 다시 생김 |
| 제외 | `*.pt *.pth *.onnx *.engine`, `runs/`, `datasets/` | 용량 큼, Release로 공유 |
| 제외 | `*.bag *.db3 *.mcap`, `records/`, `*_depth.npy` | 녹화·수집 원본, 용량 큼 |
| 제외 | `.vscode/ .idea/`, `.env`, `*.local.yaml` | 개인 환경·비밀 |

`.gitignore`와 이 표는 항상 같이 고친다.

### 3.2 경로·장비 설정

- **절대 경로 하드코딩 금지.** 모델 경로, 기록 저장 경로, 시리얼 포트(`/dev/ttyACM0`), 로봇 IP는 launch 파라미터나 yaml로 받는다.
- 내 PC에서만 다른 값은 `*.local.yaml`로 덮어쓴다 (Git 제외).
- 티칭 포인트·설정값은 **YAML 하나**(`fr5_task/config/points.yaml`)에 모은다. 아직 재지 않은 값(D435 장착 위치, `T_CAM2TOOL`, `TARGET_PX`, 손가락 폭)은 `null`로 두고 주석에 "미측정"이라고 쓴다. 추정값을 실측값처럼 넣지 않는다.

## 4. 노드·코드 구조 [확정 — 설계서 v2 6.1, 6.3]

- **로봇을 움직이는 노드는 `task_manager` 하나뿐이다.** 세 사람 파트는 그 노드 안에서 파일로만 나눈다.
- 파트 파일은 로봇 SDK를 직접 부르지 않고 **`robot_io.py` 함수만** 쓴다.
- **상태 머신은 별도 스레드에서 돈다.** MoveL·MoveGripper는 블로킹이라 ROS 콜백 안에서 부르면 그동안 `/emergency_stop`이 처리되지 않는다. 콜백 안에서 `/detect_cubes`를 동기 호출하면 데드락이 난다.
- 실행기는 `MultiThreadedExecutor`, 비상 정지 구독은 **전용 콜백 그룹**에 둔다.
- 파트 함수는 "끝나는 자세"를 지킨다: 권오민 공급 → `P_CONV_END_WAIT`, 김찬중 나열 → `P_SCAN_TRAY_0`.
- 좌표 변환(카메라 → 로봇)은 `task_manager`가 한다. `vision_node`는 카메라 기준 좌표만 돌려준다.
- 촬영은 모션 완료를 확인하고, 버퍼의 프레임 몇 장을 버린 뒤 찍는다.
- 밀기(`push_policy.py`)와 회수(`return_tray.py`)는 모드 1·2 공용이다. 고칠 때 두 모드를 모두 돌려본다.

## 5. 토픽·서비스 이름 [확정 — 설계서 v2 6.2]

| 이름 | 종류 | 방향 | 비고 |
|---|---|---|---|
| `/task/command` | 토픽 | gui → task_manager | 모드, 색, 개수, 글자 |
| `/task/status` | 토픽 | task_manager → gui | 상태, 진행 개수, 경고 |
| `/emergency_stop` | 토픽 | gui, task_manager → task_manager, conveyor | **QoS reliable**. task_manager는 로봇 하드웨어 비상 정지를 감지하면 발행 |
| `/detect_cubes` | 서비스 | task_manager → vision | `fr5_interfaces/srv/DetectCubes` |
| `/conveyor/cmd` | 토픽 | task_manager → conveyor | 가동 / 정지 |
| `/conveyor/sensor` | 토픽 | conveyor → task_manager | 끝단 도착 |
| `/vision/debug/image/compressed` | 토픽 | vision → (rqt) | [제안] 디버깅용 압축 영상 |

v2에서 `/belt_cube`는 삭제했다. 파라미터 키는 단위를 이름에 넣는다: `arrive_timeout_sec`, `slot_pitch_mm`.

### 5.1 아두이노 시리얼 프로토콜 [확정 — 설계서 v2 6.1]

한 글자 명령 + 줄바꿈(`\n`), 115200 baud는 [제안].

| 방향 | 글자 | 의미 |
|---|---|---|
| PC → 아두이노 | `S` | 벨트 가동 |
| PC → 아두이노 | `X` | 벨트 정지 |
| 아두이노 → PC | `A` | 끝단 도착 (아두이노가 **스스로 벨트를 멈춘 뒤** 보냄) |
| 아두이노 → PC | `R` | 준비 완료 |

벨트 정지는 아두이노가 직접 한다. ROS를 거치면 지연이 매번 달라 멈추는 자리가 들쭉날쭉해진다.

## 6. ArUco 마커 [확정 — 설계서 v2 9.2]

딕셔너리는 **`DICT_4X4_50` 하나**. 마커 크기 30~40mm, 큐브·손가락이 덮지 않는 테두리에 붙인다. 구역당 2개를 대각선으로 붙인다.

| 용도 | ID |
|---|---|
| ChArUco 보드 (5×7칸) | 0~16 |
| 작업 신호 (50 mm): 1 = 상자 1 글자, 2 = 상자 2 색 — 보드와 번호가 겹치므로 같이 두지 않는다 (11/30) | 1, 2 |
| 상자 1 (글자 큐브, 모드 1) | 20, 21 |
| 상자 2 (색 큐브, 모드 2) | 22, 23 |
| 내려놓는 판 1 (모드 1 나열) | 30, 31 |
| 내려놓는 판 2 (모드 2 나열) | 32, 33 |
| 컨베이어 (선택) | 40 |

새 마커가 필요하면 이 표에 먼저 ID를 등록하고 쓴다.

## 7. 기록 규칙 [제안]

### 7.1 시험 ID

- `T-` + 두 자리, 재사용 금지. 문서 `docs/tests/T-03_push_policy.md`, 데이터 `docs/tests/data/T-03_result.csv`.
- 설계서 3.6의 30장면 비교 실험(① 좌표 피킹만 ② 규칙 밀기 ③ 섞기 스크립트 ④ 강화학습 밀기), 모드별 연속 성공 시험에 ID를 붙인다.

### 7.2 트러블슈팅

- `docs/troubleshooting/<영역>.md`. 영역: `TASK · ROBOT · GRIPPER · VISION · CONVEYOR · GUI · RL · CALIB · INFRA`.
- 이슈 ID `TS-<영역>-NN` (예: `TS-GRIPPER-01`), 심각도 `BLOCKER / MAJOR / MINOR`, 상태 `OPEN / INVESTIGATING / RESOLVED / WORKAROUND / WONTFIX`.
- 종결할 때 원인 "확인됨/미확인"과 무엇을 관측해 해결로 판단했는지 적는다.

### 7.3 README

- 루트에 하나만. 실행 절차가 바뀌면 같은 PR에서 고친다. 동결 시점마다 갱신한다.
