# models/

학습한 가중치를 두는 곳이다. **이 README만 커밋하고 가중치 파일은 커밋하지 않는다** (`.gitignore`, `pre-commit` 훅이 막는다).

| 파일 | 만드는 곳 | 쓰는 곳 | 담당 |
|---|---|---|---|
| `letter_obb.pt` | `tools/yolo/` 학습 결과 `runs/obb/<name>/weights/best.pt` | `fr5_vision` 글자 검출 | 김예은 |
| `push_policy.pt` (또는 `.onnx`) | 별도 저장소(Isaac Lab 학습 프로젝트)에서 내보내기 | `fr5_task/push_policy.py` | 김예은 |

## 공유 방법

1. 가중치가 바뀌면 GitHub **Releases**에 올린다. 태그는 `models-YYYYMMDD` (예: `models-20261125`).
2. Release 설명에 학습 데이터 장 수, 학습 명령, 평가 결과(mAP50, 시험 ID)를 적는다.
3. 각자 PC에서 내려받아 이 폴더에 같은 파일 이름으로 둔다.

```bash
# gh CLI 사용 시
gh release download models-20261125 -D models/
```

경로는 코드에 하드코딩하지 않고 `config/*.yaml` 또는 launch 파라미터로 받는다 (CONVENTIONS.md 3.2).
