// 팀 CHOCO 컨베이어 펌웨어 (설계서 8.5)
//
// 시리얼 115200 bps, 한 글자 + 줄바꿈
//   PC → 아두이노 : S 가동, X 정지
//   아두이노 → PC : K 명령 받음, A 도착해서 정지함, R 리셋 후 준비, H 1초마다 살아 있음
//
// 끝단 센서가 큐브를 감지하면 PC를 거치지 않고 여기서 바로 벨트를 멈춘 뒤 A를 보낸다.
//
// 배선 (11/23): L9110 모터 드라이버 A-IA = 5번(PWM), A-IB = 6번 / 끝단 센서 = 8번
// 속도, 센서 극성, 필터 시간은 11/23 테스트용 코드와 같게 맞췄다 (PWM 200, 감지 시 LOW, 약 100 ms).
// 이 값을 바꾸면 큐브가 멈추는 자리가 달라져 P_CONV_END_PICK 을 다시 티칭해야 한다.

const uint8_t M_A    = 5;     // A-IA (PWM)
const uint8_t M_B    = 6;     // A-IB
const uint8_t SENSOR = 8;     // 끝단 센서

const bool    SENSOR_ACTIVE_LOW = true;   // 물체 감지 시 LOW (테스트 코드에서 확인)
const uint8_t BELT_PWM          = 200;    // 0~255. 테스트 코드의 SPEED 와 같은 값
const bool    BELT_REVERSE      = false;  // 벨트가 반대로 돌면 true

const unsigned long DEBOUNCE_MS  = 100;   // 테스트 코드의 필터(20 ms x 5회)와 같은 시간
const unsigned long HEARTBEAT_MS = 1000;

bool running = false;
unsigned long detectSince = 0;     // 센서가 감지 상태로 바뀐 시각 (0 = 감지 아님)
unsigned long lastHeartbeat = 0;

bool sensorDetected() {
  bool level = digitalRead(SENSOR);
  return SENSOR_ACTIVE_LOW ? (level == LOW) : (level == HIGH);
}

void beltRun() {
  // L9110: 한쪽에 PWM, 다른 쪽은 LOW. 5번과 6번 모두 PWM 핀이라 방향을 바꿀 수 있다
  if (BELT_REVERSE) {
    analogWrite(M_A, 0);
    analogWrite(M_B, BELT_PWM);
  } else {
    analogWrite(M_B, 0);
    analogWrite(M_A, BELT_PWM);
  }
  running = true;
}

void beltStop() {
  analogWrite(M_A, 0);
  analogWrite(M_B, 0);
  running = false;
}

void handleCommand(char c) {
  if (c == 'S') {
    Serial.println('K');
    if (sensorDetected()) {
      // 끝단에 큐브가 그대로 있으면 돌리지 않는다 (돌리면 벨트 밖으로 떨어진다)
      Serial.println('A');
    } else {
      detectSince = 0;
      beltRun();
    }
  } else if (c == 'X') {
    beltStop();
    Serial.println('K');
  }
  // 그 밖의 글자(줄바꿈 포함)는 무시
}

void setup() {
  pinMode(M_A, OUTPUT);
  pinMode(M_B, OUTPUT);
  pinMode(SENSOR, SENSOR_ACTIVE_LOW ? INPUT_PULLUP : INPUT);
  beltStop();

  Serial.begin(115200);
  Serial.println('R');
}

void loop() {
  unsigned long now = millis();

  // 1) 센서: 돌고 있을 때 DEBOUNCE_MS 이상 계속 감지되면 바로 정지 후 A
  if (running) {
    if (sensorDetected()) {
      if (detectSince == 0) detectSince = now;
      if (now - detectSince >= DEBOUNCE_MS) {
        beltStop();
        Serial.println('A');
        detectSince = 0;
      }
    } else {
      detectSince = 0;
    }
  }

  // 2) 명령
  while (Serial.available() > 0) {
    handleCommand((char)Serial.read());
  }

  // 3) 살아 있음 신호
  if (now - lastHeartbeat >= HEARTBEAT_MS) {
    lastHeartbeat = now;
    Serial.println('H');
  }
}
