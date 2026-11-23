# Commit & Branch Rules

> choco 팀이 합의한 Git 작업 규칙이다. 이 문서 자체가 원본이며, 바꾸려면 6절 절차를 따른다.
> 네이밍·구조는 [`CONVENTIONS.md`](./CONVENTIONS.md), 리포 레이아웃은 [`README.md`](./README.md)를 본다.

## 1. 브랜치 전략 [확정]

| 브랜치 | 머지 방향 | 용도 |
|---|---|---|
| `main` | ← `develop` | 동작 확인된 소스만. 동결 시점에 태그 |
| `develop` | ← `feature/*` 등 | 통합 브랜치 |
| `feature/<기능명>` | → `develop` | 기능 개발 (`feature/letter-detector`) |
| `fix/<내용>` | → `develop` | 버그 수정 (`fix/grip-check-threshold`) |
| `docs/<문서명>` | → `develop` | 문서 작업 (`docs/teaching-points`) |
| `chore/<내용>` | → `develop` | 빌드·설정 변경 (`chore/repo-init`) |

**절대 규칙: `main`에 직접 커밋하지 않는다.** 브랜치명은 소문자 + 하이픈, 한글 금지.

### 로봇이 1대인 팀의 추가 규칙

- 로봇 실물 테스트 전에 `develop`을 pull 받아 최신 상태에서 테스트한다.
- 다른 사람 파트 파일을 고쳐야 하면 PR 본문에 적고 담당자에게 알린다.
- `config/points.yaml`(티칭 포인트)은 충돌이 잦다. 티칭값을 바꾸는 커밋은 **그 파일만** 담아 따로 올린다.

## 2. 커밋 메시지 [확정]

```
<type>(<scope>): <subject>
```

- `type`, `scope`는 영문, `subject`는 **한글**·마침표 없음.
- 시험 기록 커밋은 `scope`에 시험 ID(`T-07`).

| type | 설명 | 예시 |
|---|---|---|
| `feat` | 새 기능 | `feat(vision): YOLO-OBB 글자 검출기 추가` |
| `fix` | 버그 수정 | `fix(task): 파지 실패 재시도 횟수 초기화 누락 수정` |
| `docs` | 문서 | `docs: 티칭 포인트 표 갱신` |
| `test` | 시험 기록 | `test(T-03): 밀기 정책 30장면 성공률 기록` |
| `refactor` | 동작 변화 없는 구조 변경 | `refactor(task): 그리퍼 명령을 robot_io로 이동` |
| `chore` | 빌드·설정·의존성 | `chore: 모델 가중치 git 제외 처리` |

### scope 목록

| scope | 대상 |
|---|---|
| `interfaces` | `src/fr5_interfaces` (msg/srv) |
| `bringup` | `src/fr5_bringup` (launch·공용 config) |
| `task` | `src/fr5_task` (상태 머신·robot_io·파트별 동작·points.yaml) |
| `vision` | `src/fr5_vision` (색/글자 검출·벨트 끝 보정·잡기 판정) |
| `conveyor` | `src/fr5_conveyor` 노드 |
| `gui` | `src/fr5_gui` |
| `fw` | `src/fr5_conveyor/firmware` (아두이노) |
| `tools` | `tools/` (YOLO 수집·학습, ChArUco 핸드-아이·마커 생성) |
| `rl` | 밀기 (`push_policy.py` 규칙·정책, 모드 1·2 공용) |
| `docs` | `docs/` |

## 3. PR 및 머지 [확정]

| 구간 | 셀프 머지 | 조건 |
|---|---|---|
| `feature/*` → `develop` | 허용 | PR 필수, 빌드·실행 확인, PR 템플릿 작성 |
| `develop` → `main` | 허용 | PR 필수, 동결 기준 충족, 머지 직후 태그 |

- 하나의 PR = 하나의 기능 또는 하나의 수정.
- 머지 후 깨지면 추가 수정보다 **revert** 우선. `main`은 항상 실행 가능해야 한다.
- 머지 방식은 **Squash and merge**로 통일한다 (develop 이력이 기능 단위로 깔끔하게 남는다).

## 4. 동결과 태그 [제안]

설계서 7절 일정(발표 12/4) 기준 초안.

| 시점 | 동결 대상 | 태그 |
|---|---|---|
| 11/21 | 패키지 이름, 토픽·서비스 이름, `DetectCubes.srv` 필드 | `v0.1` |
| 11/25 | 상태 이름, `points.yaml` 키 이름, 파트별 시작·끝 자세 | `v0.2` |
| 11/29 | 모드 2 전체 흐름, GUI 화면 | `v0.3` |
| 12/3 | 발표 제출본 | `v1.0` |

## 5. 훅 활성화

클론 후 **한 번**:

```bash
./scripts/setup-git-hooks.sh
```

- **`commit-msg`**: 2절 형식이 아니면 커밋 거부.
- **`pre-commit`**: `main` 직접 커밋 거부, 브랜치명 형식 경고, 5MB 초과 파일·가중치(`*.pt` 등)·녹화 원본 커밋 거부.

## 6. 규칙 변경 절차

1. **제안**: 무엇을 왜 지금 바꾸는지 한 줄로.
2. **확인**: 그 이름을 쓰는 코드·launch·yaml·GUI·훅을 모두 찾는다.
3. **반영**: 코드와 이 문서, `docs/FOLDER_STRUCTURE.md`를 같은 PR에서 고친다.
4. **기록**: 커밋 메시지에 영향 범위와 관련 시험 ID를 적는다.
