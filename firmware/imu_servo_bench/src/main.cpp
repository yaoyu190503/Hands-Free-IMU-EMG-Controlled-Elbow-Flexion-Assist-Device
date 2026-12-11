#include <Arduino.h>
#include <SCServo.h>
#include <stdlib.h>
#include <string.h>

constexpr uint8_t kServoId = 6;
constexpr uint8_t kPhaseRegister = 18;
constexpr uint8_t kFineSpeedBit = 1 << 2;
constexpr uint8_t kStatusRegister = 65;
constexpr int kStep = 32;
constexpr int kBenchRange = 64;
constexpr int kMargin = 8;
constexpr int kTolerance = 3;
constexpr unsigned long kHeartbeatMs = 220;
constexpr unsigned long kNeutralMs = 250;
constexpr unsigned long kMoveMs = 1400;
constexpr char kBanner[] = "READY IMU_SERVO_BENCH 1";

enum class State { Disabled, WaitNeutral, Ready, Moving };
SMS_STS servo;
State state = State::Disabled;
unsigned long lastFrame = 0;
unsigned long neutralSince = 0;
unsigned long moveStarted = 0;
unsigned long lastPoll = 0;
bool seeingNeutral = false;
int lowPosition;
int highPosition;
int startPosition;
int goalPosition;
uint16_t speedRegister;
char movingPose;
char inputLine[20];
size_t inputLength = 0;
bool discardLine = false;

bool releaseTorque() {
  for (int attempt = 0; attempt < 3; ++attempt) {
    servo.EnableTorque(kServoId, 0);
    if (servo.readByte(kServoId, SMS_STS_TORQUE_ENABLE) == 0) {
      return true;
    }
  }
  return false;
}

void stopMove(const char *reason, State next) {
  state = State::Disabled;
  seeingNeutral = false;
  const bool released = releaseTorque();
  const int position = servo.ReadPos(kServoId);
  Serial.printf("STOP reason=%s position=%d torque_off=%d\n", reason, position, released);
  if (released) {
    state = next;
  }
}

void arm() {
  if (state != State::Disabled) {
    Serial.println("FAULT already_armed");
    return;
  }
  const int mode = servo.ReadMode(kServoId);
  const int phase = servo.readByte(kServoId, kPhaseRegister);
  const int status = servo.readByte(kServoId, kStatusRegister);
  const int minimum = servo.readWord(kServoId, SMS_STS_MIN_ANGLE_LIMIT_L);
  const int maximum = servo.readWord(kServoId, SMS_STS_MAX_ANGLE_LIMIT_L);
  const int position = servo.ReadPos(kServoId);
  if (mode != 0 || phase < 0 || status != 0 || minimum < 0 || maximum > 4095 ||
      position < minimum + kMargin + kStep || position > maximum - kMargin - kStep ||
      !releaseTorque()) {
    Serial.printf("FAULT arm mode=%d status=%d min=%d max=%d position=%d\n",
                  mode, status, minimum, maximum, position);
    return;
  }
  lowPosition = max(minimum + kMargin, position - kBenchRange);
  highPosition = min(maximum - kMargin, position + kBenchRange);
  speedRegister = (phase & kFineSpeedBit) ? 50 : 1;
  lastFrame = millis();
  seeingNeutral = false;
  state = State::WaitNeutral;
  Serial.printf("ARMED position=%d low=%d high=%d\n", position, lowPosition, highPosition);
}

void startMove(char pose) {
  startPosition = servo.ReadPos(kServoId);
  goalPosition = startPosition + (pose == 'T' ? kStep : -kStep);
  if (startPosition < lowPosition || startPosition > highPosition ||
      goalPosition < lowPosition || goalPosition > highPosition) {
    state = State::WaitNeutral;
    Serial.printf("LIMIT position=%d target=%d\n", startPosition, goalPosition);
    return;
  }
  if (servo.readByte(kServoId, kStatusRegister) != 0 ||
      servo.readByte(kServoId, SMS_STS_TORQUE_ENABLE) != 0) {
    stopMove("preflight", State::Disabled);
    return;
  }
  movingPose = pose;
  moveStarted = lastPoll = millis();
  state = State::Moving;
  servo.WritePosEx(kServoId, goalPosition, speedRegister, 5);
  if (servo.readWord(kServoId, SMS_STS_GOAL_POSITION_L) != goalPosition) {
    stopMove("target_unconfirmed", State::Disabled);
    return;
  }
  servo.EnableTorque(kServoId, 1);
  if (servo.readByte(kServoId, SMS_STS_TORQUE_ENABLE) != 1) {
    stopMove("enable_unconfirmed", State::Disabled);
    return;
  }
  Serial.printf("MOVE pose=%c start=%d target=%d\n", pose, startPosition, goalPosition);
}

void service(unsigned long now) {
  if (state == State::Disabled) {
    return;
  }
  if (now - lastFrame >= kHeartbeatMs) {
    if (state == State::Moving) {
      stopMove("heartbeat_lost", State::Disabled);
    } else {
      state = State::Disabled;
      Serial.println("FAULT heartbeat_lost");
    }
    return;
  }
  if (state != State::Moving || now - lastPoll < 25) {
    return;
  }
  lastPoll = now;
  const int position = servo.ReadPos(kServoId);
  const int lowTravel = min(startPosition, goalPosition) - kMargin;
  const int highTravel = max(startPosition, goalPosition) + kMargin;
  if (position < lowTravel || position > highTravel || servo.readByte(kServoId, kStatusRegister) != 0) {
    stopMove("feedback_fault", State::Disabled);
  } else if (abs(position - goalPosition) <= kTolerance) {
    stopMove("target", State::WaitNeutral);
  } else if (now - moveStarted >= kMoveMs) {
    stopMove("move_timeout", State::Disabled);
  }
}

void receivePose(char pose, unsigned long now) {
  if (state == State::Disabled) {
    return;
  }
  lastFrame = now;
  if (state == State::Moving && movingPose != pose) {
    stopMove(pose == 'N' ? "neutral" : "pose_changed", State::WaitNeutral);
  }
  if (state == State::WaitNeutral && pose == 'N') {
    if (!seeingNeutral) {
      seeingNeutral = true;
      neutralSince = now;
    } else if (now - neutralSince >= kNeutralMs) {
      state = State::Ready;
      Serial.println("NEUTRAL_READY");
    }
  } else if (pose != 'N') {
    seeingNeutral = false;
    if (state == State::Ready && (pose == 'T' || pose == 'H')) {
      startMove(pose);
    }
  }
}

void command(const char *line) {
  if (!strcmp(line, "HELLO")) {
    Serial.println(kBanner);
  } else if (!strcmp(line, "ARM")) {
    arm();
  } else if (!strcmp(line, "HALT")) {
    if (state == State::Moving) {
      stopMove("host_halt", State::Disabled);
    } else {
      state = State::Disabled;
      seeingNeutral = false;
      Serial.println("DISARMED");
    }
  } else if (strlen(line) == 3 && line[0] == 'P' && line[1] == ' ' && strchr("NTHU", line[2])) {
    receivePose(line[2], millis());
  }
}

void setup() {
  Serial.begin(115200);
  Serial1.begin(1000000, SERIAL_8N1, 18, 19);
  servo.pSerial = &Serial1;
  servo.IOTimeOut = 20;
  Serial.println(kBanner);
}

void loop() {
  service(millis());
  if (!Serial.available()) {
    delay(1);
    return;
  }
  const char c = static_cast<char>(Serial.read());
  if (c == '\n') {
    if (!discardLine) {
      inputLine[inputLength] = '\0';
      command(inputLine);
    }
    discardLine = false;
    inputLength = 0;
  } else if (c != '\r' && !discardLine) {
    if (c >= ' ' && c <= '~' && inputLength < sizeof(inputLine) - 1) {
      inputLine[inputLength++] = c;
    } else {
      discardLine = true;
    }
  }
}
