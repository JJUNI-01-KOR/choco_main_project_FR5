"""로봇이 움직이는 동안에도 멈추지 않는 카메라 창.

cv2 창은 그 프로세스가 waitKey 를 계속 불러야 다시 그려진다. 로봇 이동은 블로킹이라
창을 별도 프로세스에 두고, 카메라는 이 프로세스의 스레드가 계속 읽어 보내 준다.
왼쪽 = 실시간 영상, 오른쪽 = 마지막 스캔 판정 결과.
"""
import multiprocessing as mp
import queue
import threading
import time

import cv2
import numpy as np

TITLE = 'pick run: live | last scan (green=direct orange=regrasp red=blocked yellow=PICK)'


def compose(live, result):
    """실시간 영상과 마지막 스캔 결과를 나란히. 결과가 없으면 검은 칸."""
    right = result if result is not None else np.zeros_like(live)
    return np.hstack([live, right])


def _viewer(frames, results):
    live, result = None, None
    while True:
        try:
            while True:
                result = results.get_nowait()
        except queue.Empty:
            pass
        try:
            item = frames.get(timeout=0.03)
            if item is None:
                break
            live = item
        except queue.Empty:
            pass
        if live is not None:
            cv2.imshow(TITLE, compose(live, result))
        cv2.waitKey(1)
    cv2.destroyAllWindows()


def _put_latest(q, item):
    """오래된 것은 버리고 가장 새 것만 남긴다."""
    try:
        q.get_nowait()
    except queue.Empty:
        pass
    try:
        q.put_nowait(item)
    except queue.Full:
        pass


class LiveView:
    """cam.grab() 대신 view.grab() 을 쓴다 (스레드와 번갈아 읽는다)."""

    def __init__(self, cam):
        self.cam = cam
        self.lock = threading.Lock()
        self.stop_flag = threading.Event()
        ctx = mp.get_context('spawn')               # torch/CUDA 를 쓰는 프로세스를 fork 하지 않는다
        self.frames, self.results = ctx.Queue(1), ctx.Queue(1)
        self.proc = ctx.Process(target=_viewer, args=(self.frames, self.results), daemon=True)
        self.proc.start()
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()

    def grab(self):
        with self.lock:
            return self.cam.grab()

    def _pump(self):
        while not self.stop_flag.is_set():
            try:
                bgr, _ = self.grab()
                _put_latest(self.frames, bgr)
            except RuntimeError as e:
                print('영상 읽기 실패:', e)
            time.sleep(0.05)

    def show(self, vis):
        _put_latest(self.results, vis)

    def close(self):
        self.stop_flag.set()
        self.thread.join(timeout=6)
        _put_latest(self.frames, None)
        self.proc.join(timeout=3)
        if self.proc.is_alive():
            self.proc.terminate()
