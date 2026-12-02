"""상태 이름 (설계서 8.3). task_manager, GUI, 기록이 같이 쓴다."""
from enum import Enum


class State(str, Enum):
    # 공통
    IDLE = 'IDLE'
    HOME = 'HOME'
    ERROR = 'ERROR'
    ESTOP = 'ESTOP'
    RECOVER = 'RECOVER'
    WAIT_CLEAR = 'WAIT_CLEAR'       # 다 만들고 GUI 의 "정리하기" 를 기다리는 중 (12/02 권오민)
    # 모드 1
    M1_SCAN = 'M1_SCAN'
    M1_PUSH = 'M1_PUSH'
    M1_PICK = 'M1_PICK'
    M1_PLACE = 'M1_PLACE'
    M1_VERIFY = 'M1_VERIFY'
    M1_FIX = 'M1_FIX'
    M1_RETURN = 'M1_RETURN'
    # 모드 2
    M2_COUNT = 'M2_COUNT'
    M2_SCAN = 'M2_SCAN'
    M2_PUSH = 'M2_PUSH'
    M2_PICK = 'M2_PICK'
    M2_PLACE_CONV = 'M2_PLACE_CONV'
    M2_WAIT_END = 'M2_WAIT_END'
    M2_PICK_END = 'M2_PICK_END'
    M2_STACK = 'M2_STACK'
    M2_VERIFY = 'M2_VERIFY'
    M2_RETURN = 'M2_RETURN'
