"""아두이노와 주고받는 시리얼 규칙 (설계서 8.5). ROS를 모르는 순수 파이썬이라 따로 시험할 수 있다.

설정: 115200 bps, 한 글자 + 줄바꿈
  PC → 아두이노 : S 가동, X 정지
  아두이노 → PC : K 명령 받음, A 도착해서 정지함, R 리셋 후 준비, H 1초마다 살아 있음
이상 처리: K가 0.5초 안에 없으면 1회 재전송, H가 3초 끊기면 경고
"""
import threading
import time

ACK_TIMEOUT = 0.5
HEARTBEAT_TIMEOUT = 3.0


class ConveyorLink:
    def __init__(self, port, on_arrived=None, on_ready=None, on_warning=None, log=print):
        """port: pyserial Serial 처럼 readline() / write() 가 있는 객체 (timeout 필수)."""
        self.port = port
        self.on_arrived = on_arrived or (lambda: None)
        self.on_ready = on_ready or (lambda: None)
        self.on_warning = on_warning or (lambda text: None)
        self.log = log
        self._ack = threading.Event()
        self._write_lock = threading.Lock()
        self._running = True
        self._last_heartbeat = time.monotonic()
        self._alive = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    # ---------------------------------------------------------------- 보내기
    def send(self, cmd):
        """S 또는 X 를 보낸다. K를 받으면 True. 못 받으면 한 번 다시 보낸다."""
        if cmd not in ('S', 'X'):
            raise ValueError(f'모르는 명령: {cmd!r}')
        for attempt in (1, 2):
            self._ack.clear()
            with self._write_lock:
                self.port.write((cmd + '\n').encode('ascii'))
            if self._ack.wait(ACK_TIMEOUT):
                return True
            self.log(f'{cmd}: 응답(K) 없음 ({attempt}/2)')
        self.on_warning(f'아두이노가 {cmd} 명령에 응답하지 않음')
        return False

    # ------------------------------------------------------------------ 받기
    def _read_loop(self):
        while self._running:
            try:
                raw = self.port.readline()
            except Exception as e:
                self.on_warning(f'시리얼 읽기 오류: {e}')
                time.sleep(0.5)
                continue
            self._check_heartbeat()
            line = raw.decode('ascii', errors='ignore').strip()
            if not line:
                continue
            code = line[0]
            if code == 'K':
                self._ack.set()
            elif code == 'A':
                self.log('끝단 도착 (A)')
                self.on_arrived()
            elif code == 'R':
                self.log('아두이노 준비됨 (R)')
                self.on_ready()
            elif code == 'H':
                self._last_heartbeat = time.monotonic()
                if not self._alive:
                    self._alive = True
                    self.log('아두이노 신호 복구')
            else:
                self.log(f'모르는 응답: {line!r}')

    def _check_heartbeat(self):
        if self._alive and time.monotonic() - self._last_heartbeat > HEARTBEAT_TIMEOUT:
            self._alive = False
            self.on_warning('아두이노 신호(H)가 3초 넘게 끊김')

    @property
    def alive(self):
        return self._alive

    def close(self):
        self._running = False
        self._thread.join(timeout=1.0)
