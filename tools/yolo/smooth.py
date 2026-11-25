"""깜빡임 줄이기 도구는 fr5_vision/smooth.py 로 옮겼다 (비전 노드도 쓰려고). 기존 import 를 그대로 쓰게 다시 내보낸다."""
import orient_common  # noqa: F401  (src/fr5_vision 을 import 경로에 올린다)
from fr5_vision.smooth import DepthMedian, FaceTracker, dedup  # noqa: F401
