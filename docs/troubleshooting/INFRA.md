# 트러블슈팅: INFRA (학습 PC·Isaac Sim 실행 환경)

형식: `CONVENTIONS.md` 7.2. 학습 PC: Ubuntu 22.04, RTX 5050 Laptop 8GB, 드라이버 580.178.04, Isaac Lab.

| ID | 제목 | 심각도 | 상태 |
|---|---|---|---|
| TS-INFRA-01 | 절전 복귀 후 GPU 드라이버 오류로 시뮬이 결과 없이 멈춤 | BLOCKER | WORKAROUND |
| TS-INFRA-02 | 출력을 파일로 보내면 결과가 사라짐 | MAJOR | RESOLVED |
| TS-INFRA-03 | 멈춘 줄 알았던 학습이 계속 돌아 학습 2개가 동시 실행 | MAJOR | RESOLVED |
| TS-INFRA-04 | Isaac Sim 학습이 `kill`(SIGTERM)로 안 꺼짐 | MINOR | WORKAROUND |
| TS-INFRA-05 | PC 전원 종료로 학습이 중간에 끊김 | MINOR | RESOLVED |
| TS-INFRA-06 | ROS가 깔린 PC에서 pytest 실행 오류 | MINOR | WORKAROUND |

---

## TS-INFRA-01 절전 복귀 후 GPU 드라이버 오류로 시뮬이 결과 없이 멈춤

- 심각도 BLOCKER / 상태 WORKAROUND / 2026-11-24
- **증상**: 규칙 기준선 측정(`push_demo.py`, 환경 512개)이 19분 넘게 결과 없이 돎. `nvidia-smi`가 응답하지 않음 (`timeout 15 nvidia-smi` → 종료 코드 124)
- **증거**: 커널 로그 (`journalctl -k`)
  ```
  23:03:42 kernel: RIP: 0010:nv_restore_user_channels+0x57/0x200 [nvidia]
  23:03:42 kernel:  nv_set_system_power_state+0x2c2/0x4d0 [nvidia]
  23:03:42 kernel: nvidia-modeset: ERROR: GPU:0: Failed detecting connected display devices
  23:05:55 suspend: nvidia-resume.service
  ```
- **원인 (확인됨)**: PC가 절전(suspend)에 들어갔다 깨어날 때 NVIDIA 드라이버의 전원 복구 단계에서 오류. 이후 GPU를 쓰는 프로세스가 멈춤
- **조치**: 재부팅, 학습 PC 절전 끄기
  ```bash
  sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target
  ```
  (다시 켜려면 `unmask`)
- **검증**: 재부팅 후 `nvidia-smi` 정상, 같은 측정 약 3분에 끝남. 이후 8시간 넘는 학습 중 재발 없음
- **배운 점**: 장시간 학습 전에 절전을 끄고, 결과가 안 나오면 먼저 `nvidia-smi` 응답부터 확인

## TS-INFRA-02 출력을 파일로 보내면 결과가 사라짐

- 심각도 MAJOR / 상태 RESOLVED / 2026-11-25
- **증상**: `python scripts/push_demo.py ... > log 2>&1` 실행이 종료 코드 0으로 끝났는데 로그에 결과 줄이 하나도 없음. 터미널에서 직접 돌리면 결과가 나옴
- **원인 (확인됨)**: 파일로 보낼 때 파이썬 표준 출력은 블록 버퍼링됨. Isaac Sim은 `simulation_app.close()`에서 프로세스를 바로 끝내 버퍼에 남은 출력이 버려짐
- **조치**: `python -u`(버퍼링 끔)로 실행. 새 스크립트는 `print(..., flush=True)`
- **검증**: `python -u`로 같은 명령 → 결과 정상 기록

## TS-INFRA-03 멈춘 줄 알았던 학습이 계속 돌아 학습 2개가 동시 실행

- 심각도 MAJOR / 상태 RESOLVED / 2026-11-25
- **증상**: 학습 A를 멈추고 학습 B를 시작했는데, B의 iteration당 시간이 예상(약 120초)보다 긴 약 170초. 7시간 뒤 확인하니 A가 계속 돌고 있었음
- **증거**:
  ```
  $ pgrep -af "train.py --task"
  11002 python -u scripts/rsl_rl/train.py ... --run_name tray30_c19_cand220
  19123 python -u scripts/rsl_rl/train.py ... --run_name residual_rule
  ```
- **원인 (확인됨)**: `nohup ... &` 뒤 `$!`로 받은 PID(10999)가 학습 프로그램이 아니라 그것을 감싼 셸이었음. 셸만 종료되고 학습(11002)은 계속 돎
- **조치**: 종료할 때 학습 프로그램 PID를 직접 확인해서 종료, 종료 후 확인
  ```bash
  pgrep -af train_cat.py | grep -v pgrep   # 실제 PID 확인
  kill <PID>
  pgrep -af train_cat.py | grep -v pgrep   # 아무것도 안 나오면 종료됨
  ```
- **검증**: 이후 학습 시작·종료마다 `pgrep`과 `nvidia-smi --query-compute-apps=pid,used_memory`로 GPU를 쓰는 프로세스가 하나인지 확인
- **부수 영향**: 잘못 멈췄다고 본 학습 A의 로그가 남아 "아주 느리게 오른다"는 사실을 알게 됨 (TS-RL-01 증거)

## TS-INFRA-04 Isaac Sim 학습이 `kill`(SIGTERM)로 안 꺼짐

- 심각도 MINOR / 상태 WORKAROUND / 2026-11-25
- **증상**: `kill <PID>` 후 30초가 지나도 프로세스가 남음 (상태 `Rl`, GPU 사용률 0%). 4번 모두 같음 (11/26까지)
- **원인 (미확인)**: Isaac Sim 종료 처리 중 멈추는 것으로 보임
- **조치**: 30초 기다린 뒤 남아 있으면 `kill -9 <PID>`. 모델이 저장된 직후(iteration 번호가 9로 끝날 때)에 종료
- **검증**: 강제 종료 후 저장 모델(`model_79.pt`)을 불러와 iteration 79 확인, 이어서 학습(`--resume`) 정상

## TS-INFRA-05 PC 전원 종료로 학습이 중간에 끊김

- 심각도 MINOR / 상태 RESOLVED / 2026-11-26
- **증상**: 학습 로그가 iteration 264(22:47)에서 오류 없이 멈춤. 다시 확인했을 때 학습 프로세스가 없음
- **증거**: `journalctl -b -1` 마지막 기록
  ```
  22:49:26 systemd[1]: Reached target System Shutdown.
  22:49:26 systemd[1]: systemd-poweroff.service: Deactivated successfully.
  ```
  다음 부팅 23:37. 메모리 부족·GPU 오류 기록 없음
- **원인 (확인됨)**: PC 정상 전원 종료 (절전은 TS-INFRA-01 이후 꺼져 있음)
- **조치**: 마지막 저장 모델(`model_259`)부터 `--resume`으로 이어서 학습. 버려진 분량은 iteration 260~264 (약 11분)
- **배운 점**: 10 iteration마다 저장해 두면 중간에 끊겨도 손실이 작음. 오래 걸리는 학습 중에는 PC를 끄지 않도록 팀에 알림

## TS-INFRA-06 ROS가 깔린 PC에서 pytest 실행 오류

- 심각도 MINOR / 상태 WORKAROUND / 2026-11-26
- **증상**: `python3 -m pytest src/fr5_task/test/...` 실행 시 시험을 모으기 전에 오류
  ```
  pluggy._manager.PluginValidationError: Plugin 'launch_testing' for hook 'pytest_pycollect_makemodule'
  ModuleNotFoundError: No module named 'lark'
  ```
- **원인 (확인됨)**: ROS 2 Humble 환경의 pytest 플러그인(`launch_testing`)이 자동으로 불러와지며 설치된 pytest 버전과 맞지 않음
- **조치**: 플러그인 자동 로드를 끄고 실행
  ```bash
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest src/fr5_task/test
  ```
- **검증**: fr5_task 시험 113개 통과 + `test_push_geom.py` (torch 없는 파이썬에서는 건너뜀, torch 있는 환경에서 5개 통과)

