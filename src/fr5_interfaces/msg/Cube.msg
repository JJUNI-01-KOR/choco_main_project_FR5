# 단위 mm, deg / 좌표는 카메라 기준
string  label        # 색(red, orange, yellow, green, blue, purple) 또는 글자(1~9, A~I)
float32 x
float32 y
float32 z
float32 yaw
float32 confidence
bool    grip_ok_0    # 0도 축으로 잡을 수 있음
bool    grip_ok_90   # 90도 축으로 잡을 수 있음
bool[4] blocked      # 손가락 영역 0도+, 0도-, 90도+, 90도-
