uint8 MODE_LETTER=1
uint8 MODE_STACK=2
uint8 MODE_BOTH=3     # 통합 주문: 글자 배열 + 같은 색 쌓기 (11/24)
uint8    mode
string   letters        # 모드 1: 최대 3글자, 중복 금지
string[] stack_colors   # 모드 2: 아래층부터 최대 3개
