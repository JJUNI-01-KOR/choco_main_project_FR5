## 무엇을 했나
<!-- 한두 줄. 하나의 PR에는 하나의 기능 또는 하나의 수정만 -->

## 어떻게 확인했나
<!-- 리뷰 승인 대신 실행 확인이 머지 조건 (COMMIT_RULES.md 3절) -->
- [ ] `colcon build --symlink-install` 성공
- [ ] 실행 명령:
- [ ] 결과 (로그·사진·영상 경로):

## 영향 범위
- [ ] 토픽·서비스·msg 필드 변경 있음 → `docs/FOLDER_STRUCTURE.md` 인터페이스 표도 같이 고침
- [ ] `config/points.yaml` 티칭 포인트·설정값 변경 있음
- [ ] 다른 사람 파트 파일(`supply.py` / `conv_arrange.py` / `letter_arrange.py` 등) 수정 있음 → 담당자에게 알림
- [ ] 모드 1·2 공용 파일(`push_policy.py` / `return_tray.py` / `grasp_checker.py` / `robot_io.py`) 수정 있음 → 두 모드 모두 확인
- [ ] 실행 절차가 바뀜 → README 같이 고침

## 관련 시험·이슈
<!-- 예: T-03, TS-VISION-02 -->
