// Tests the alert unit's logic on a computer, without an ESP32.
// Run from the repository root:
//   g++ -std=c++17 -Wall -Wextra -static firmware/tests/test_alert_unit.cpp -o data/test_alert_unit.exe
//   ./data/test_alert_unit.exe

#include <stdio.h>

#include "../driveguard_alert_unit/patterns.h"

static int checks = 0;
static int failures = 0;

#define CHECK(condition)                                         \
  do {                                                           \
    checks++;                                                    \
    if (!(condition)) {                                          \
      failures++;                                                \
      printf("FAILED line %d: %s\n", __LINE__, #condition);      \
    }                                                            \
  } while (0)

static HostFrame frameOf(UnitState state) {
  HostFrame frame;
  frame.state = state;
  return frame;
}

static void makeFrame(uint8_t *bytes, uint8_t state, uint8_t perclos, uint8_t zone) {
  const uint8_t values[] = {HOST_MAGIC, state, perclos, zone, 28, 7, 0, FRAME_FOOTER};
  for (size_t i = 0; i < FRAME_SIZE; i++) bytes[i] = values[i];
  bytes[6] = frameChecksum(bytes);
}

static int feedAll(FrameParser &parser, const uint8_t *bytes, size_t count, HostFrame &out) {
  int found = 0;
  for (size_t i = 0; i < count; i++) found += parser.feed(bytes[i], out);
  return found;
}

static void testParser() {
  FrameParser parser;
  HostFrame out;
  uint8_t bytes[FRAME_SIZE];

  makeFrame(bytes, 2, 18, 1);
  CHECK(bytes[6] == 0x0A);  // the same message is checked in backend/tests/test_esp32_controller.py
  CHECK(feedAll(parser, bytes, FRAME_SIZE, out) == 1);
  CHECK(out.state == UnitState::Warning && out.perclos == 18 && out.zone == 1 && out.fps == 28 && out.sequence == 7);

  // A damaged message is dropped and the next one is still found.
  bytes[2] ^= 0x01;
  CHECK(feedAll(parser, bytes, FRAME_SIZE, out) == 0);
  CHECK(parser.rejected() == 1);
  makeFrame(bytes, 3, 40, 0);
  CHECK(feedAll(parser, bytes, FRAME_SIZE, out) == 1);
  CHECK(out.state == UnitState::Critical);

  // A message cut short does not swallow the one after it.
  CHECK(feedAll(parser, bytes, 3, out) == 0);
  CHECK(feedAll(parser, bytes, FRAME_SIZE, out) == 1);

  // Out-of-range values are refused even with a correct checksum.
  makeFrame(bytes, 6, 18, 1);
  CHECK(feedAll(parser, bytes, FRAME_SIZE, out) == 0);
  makeFrame(bytes, 0, 101, 1);
  CHECK(feedAll(parser, bytes, FRAME_SIZE, out) == 0);
  makeFrame(bytes, 0, PERCLOS_UNKNOWN, 4);
  CHECK(feedAll(parser, bytes, FRAME_SIZE, out) == 1);
}

static void testReply() {
  uint8_t bytes[FRAME_SIZE];
  buildReply(bytes, FLAG_ACK_PRESSED | FLAG_SILENCED, 482, UnitState::Warning, 9);
  CHECK(bytes[0] == 0xBB && bytes[1] == 0x09 && bytes[2] == 0x01 && bytes[3] == 0xE2);
  CHECK(bytes[4] == 0x02 && bytes[5] == 9 && bytes[6] == (0x09 ^ 0x01 ^ 0xE2 ^ 0x02 ^ 9) && bytes[7] == 0x55);
}

static void testButton() {
  Button button;
  CHECK(!button.update(true, 100));
  CHECK(!button.update(false, 103));  // bounce
  CHECK(!button.update(true, 105));
  CHECK(!button.update(true, 144));
  CHECK(button.update(true, 145));
  CHECK(button.pressedAt() == 105);
  CHECK(!button.update(true, 900));  // holding is still one press
  CHECK(!button.update(false, 1000));
  CHECK(!button.update(false, 1040));
}

static void testAcknowledgeAndRearm() {
  AlertLogic logic;
  logic.setTestState(UnitState::Warning, 1000);
  CHECK(!logic.onButton(990, 1030));  // pressed before the alarm
  CHECK(logic.onButton(1482, 1522));
  CHECK(logic.reactionMs() == 482);
  CHECK(logic.silenced() && toneFor(logic, 1600) == 0);
  CHECK(!(lightFor(logic, 1530) != COLOUR_WHITE));
  CHECK(!logic.onButton(1700, 1740));  // extra presses cannot extend the silence

  logic.tick(3521);
  CHECK(logic.silenced());
  logic.tick(3522);
  CHECK(!logic.silenced() && toneFor(logic, 3522) != 0);
}

static void testWorseDangerBreaksSilence() {
  AlertLogic logic;
  logic.setTestState(UnitState::Warning, 0);
  CHECK(logic.onButton(500, 540));
  logic.setTestState(UnitState::Critical, 600);
  CHECK(!logic.silenced());
  CHECK(logic.onButton(900, 940) && logic.reactionMs() == 300);
}

static void testEscalation() {
  AlertLogic logic;
  logic.setTestState(UnitState::Warning, 0);
  logic.setTestState(UnitState::Critical, 2000);  // the clock keeps running
  logic.tick(2999);
  CHECK(!logic.escalated());
  logic.tick(3000);
  CHECK(logic.escalated() && (logic.flags() & FLAG_ESCALATED));
  CHECK(logic.onButton(3400, 3440) && !logic.escalated());
  logic.setTestState(UnitState::Normal, 3500);
  CHECK(!logic.silenced() && !logic.isAlarm() && logic.flags() == 0);
  CHECK(!logic.onButton(3600, 3640));
}

static void testLinkTimeout() {
  AlertLogic logic;
  logic.tick(60000);
  CHECK(logic.state() == UnitState::Waiting);  // not a fault before first contact

  logic.onHostFrame(frameOf(UnitState::Normal), 60000);
  logic.tick(60500);
  CHECK(logic.state() == UnitState::Normal);
  logic.tick(60501);
  CHECK(logic.state() == UnitState::LinkLost && (logic.flags() & FLAG_LINK_FAULT));
  logic.onHostFrame(frameOf(UnitState::Normal), 61000);
  CHECK(logic.state() == UnitState::Normal && logic.flags() == 0);
  CHECK(!logic.setTestState(UnitState::Critical, 61010));  // no test commands when connected
  CHECK(logic.state() == UnitState::Normal);
}

static void testClockWrap() {
  // millis() returns to zero after about 49 days.
  AlertLogic logic;
  logic.setTestState(UnitState::Critical, 0xFFFFFF00u);
  CHECK(logic.onButton(0x00000100u, 0x00000128u));
  CHECK(logic.reactionMs() == 512);
}

static void testFlashRate() {
  const UnitState states[] = {UnitState::Attention, UnitState::Warning, UnitState::Critical, UnitState::Degraded,
                              UnitState::LinkLost};
  for (UnitState state : states) {
    AlertLogic logic;
    logic.setTestState(state, 0);
    int changes = 0;
    Colour previous = lightFor(logic, 0);
    for (uint32_t now = 1; now <= 9000; now++) {
      const Colour current = lightFor(logic, now);
      changes += current != previous;
      previous = current;
    }
    CHECK(changes > 0 && changes / 2 <= 3 * 9);
  }
}

static void testFalseAlarmButton() {
  AlertLogic logic;
  CHECK(!logic.onFalseAlarmButton(10));  // nothing to mark yet
  logic.setTestState(UnitState::Normal, 100);
  CHECK(!logic.onFalseAlarmButton(200));

  logic.setTestState(UnitState::Warning, 1000);
  CHECK(logic.onFalseAlarmButton(1500));
  CHECK(!logic.onFalseAlarmButton(1600));  // once per alert
  CHECK(logic.isAlarm() && !logic.silenced() && toneFor(logic, 1600) != 0);  // the alarm carries on
  CHECK(logic.markedWithin(FALSE_ALARM_NOTICE_MS, 1600));

  logic.setTestState(UnitState::Critical, 2000);  // worse, so it can be marked again
  logic.setTestState(UnitState::Attention, 3000);
  logic.setTestState(UnitState::Normal, 4000);
  CHECK(logic.onFalseAlarmButton(4000 + FALSE_ALARM_WINDOW_MS - 1));  // just after it ended

  logic.setTestState(UnitState::Warning, 20000);
  logic.setTestState(UnitState::Normal, 21000);
  CHECK(!logic.onFalseAlarmButton(21000 + FALSE_ALARM_WINDOW_MS));  // too late
}

static void testIndicatorLights() {
  AlertLogic logic;
  CHECK(linkLightOn(logic, 0) && !linkLightOn(logic, 500));  // blinks before connecting
  logic.onHostFrame(frameOf(UnitState::Warning), 1000);
  CHECK(linkLightOn(logic, 1000) && linkLightOn(logic, 1500));
  CHECK(pressLightOn(logic));
  CHECK(logic.onButton(1200, 1240));
  CHECK(!pressLightOn(logic));
  logic.tick(1600);
  CHECK(logic.state() == UnitState::LinkLost && !linkLightOn(logic, 1600) && !pressLightOn(logic));
  CHECK(!logic.onFalseAlarmButton(1650));  // the laptop could not record it
}

static void testHoldButton() {
  HoldButton button;
  CHECK(!button.update(true, 1000));
  CHECK(!button.isHolding(1100) && button.isHolding(1000 + HOLD_NOTICE_MS));
  CHECK(!button.update(true, 1000 + CALIBRATE_HOLD_MS - 1));
  CHECK(button.update(true, 1000 + CALIBRATE_HOLD_MS));
  CHECK(!button.update(true, 9000) && !button.isHolding(9000));  // once per hold

  CHECK(!button.update(false, 9100));
  CHECK(!button.update(true, 9200));
  CHECK(!button.update(false, 11000));  // let go too early
  CHECK(!button.update(true, 11100) && !button.update(true, 13000));
}

static void testCalibrationRules() {
  AlertLogic logic;
  CHECK(!logic.canCalibrate());  // no laptop yet

  HostFrame frame = frameOf(UnitState::Standby);
  logic.onHostFrame(frame, 1000);
  CHECK(logic.canCalibrate() && !logic.calibrating());  // zone 4: not calibrating
  frame.zone = 1;
  logic.onHostFrame(frame, 1100);
  CHECK(logic.calibrating());

  logic.onHostFrame(frameOf(UnitState::Warning), 1200);
  logic.setHolding(true);
  CHECK(!logic.canCalibrate() && !logic.holding());  // not during an alarm
  CHECK(logic.onButton(1300, 1340) && !logic.canCalibrate());  // nor while it is silenced
  logic.tick(2000);
  CHECK(logic.state() == UnitState::LinkLost && !logic.canCalibrate());
}

int main() {
  testParser();
  testReply();
  testButton();
  testAcknowledgeAndRearm();
  testWorseDangerBreaksSilence();
  testEscalation();
  testLinkTimeout();
  testClockWrap();
  testFlashRate();
  testFalseAlarmButton();
  testIndicatorLights();
  testHoldButton();
  testCalibrationRules();
  printf("%d checks, %d failed\n", checks, failures);
  return failures == 0 ? 0 : 1;
}
