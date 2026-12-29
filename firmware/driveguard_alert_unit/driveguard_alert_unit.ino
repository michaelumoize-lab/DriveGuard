// DriveGuard alert unit for the ESP32 (academic prototype, not certified).
//
// The laptop detects drowsiness and sends the alert state over USB. This unit
// shows it on the light, screen and buzzer, and sends back button presses.
//
// Libraries: Adafruit NeoPixel, Adafruit SSD1306, Adafruit GFX
// Needs version 3 or newer of "esp32 by Espressif Systems".
//
// To test without the laptop software, open Serial Monitor at 115200 baud with
// "New Line" selected and type: normal, attention, warning, critical, standby
// or degraded. Restart the ESP32 to leave test mode.

#include <Adafruit_NeoPixel.h>

#include "alert_logic.h"
#include "config.h"
#include "patterns.h"
#include "protocol.h"
#include "screen.h"

Adafruit_NeoPixel led(1, LED_PIN, NEO_GRB + NEO_KHZ800);
Screen screen;
FrameParser parser;
Button button;
Button falseAlarmButton;
HoldButton calibrateButton;
AlertLogic logic;

// The screen task reads this copy, so a slow redraw never delays an alarm.
AlertLogic screenCopy;
portMUX_TYPE screenLock = portMUX_INITIALIZER_UNLOCKED;

void screenTask(void *) {
  for (;;) {
    // Reconnect if the OLED stops answering. No Serial messages here: they would
    // mix with the replies to the laptop.
    if (!screen.isConnected() && !screen.connect()) {
      vTaskDelay(pdMS_TO_TICKS(SCREEN_RETRY_MS));
      continue;
    }
    portENTER_CRITICAL(&screenLock);
    const AlertLogic snapshot = screenCopy;
    portEXIT_CRITICAL(&screenLock);
    screen.draw(snapshot, millis());
    vTaskDelay(pdMS_TO_TICKS(SCREEN_INTERVAL_MS));
  }
}

void runTestCommand(const char *text, uint32_t now) {
  struct Command {
    const char *name;
    UnitState state;
  };
  const Command commands[] = {
      {"normal", UnitState::Normal},     {"attention", UnitState::Attention}, {"warning", UnitState::Warning},
      {"critical", UnitState::Critical}, {"standby", UnitState::Standby},     {"degraded", UnitState::Degraded},
  };
  for (const Command &command : commands) {
    if (strcmp(text, command.name) == 0) {
      logic.setTestState(command.state, now);
      Serial.printf("Test state: %s\n", command.name);
      return;
    }
  }
}

// Collects typed letters into a line. Ignored once the laptop is connected.
void readTestText(uint8_t byte, uint32_t now) {
  static char line[12];
  static size_t length = 0;

  if (logic.hostSeen()) {
    return;
  }
  if (byte >= 'a' && byte <= 'z' && length < sizeof(line) - 1) {
    line[length++] = static_cast<char>(byte);
    return;
  }
  line[length] = '\0';
  length = 0;
  if (byte == '\n' || byte == '\r') {
    runTestCommand(line, now);
  }
}

void readSerial(uint32_t now) {
  while (Serial.available() > 0) {
    const uint8_t byte = static_cast<uint8_t>(Serial.read());
    HostFrame frame;
    if (parser.feed(byte, frame)) {
      logic.onHostFrame(frame, now);
    } else {
      readTestText(byte, now);
    }
  }
}

// Replies every 250 ms, and at once when something changes. `events` holds the
// flags of any buttons pressed just now.
void sendReply(uint8_t events, uint32_t now) {
  static uint32_t lastSentAt = 0;
  static uint8_t lastFlags = 0;
  static UnitState lastState = UnitState::Waiting;
  static uint8_t sequence = 0;

  if (!logic.hostSeen()) {
    return;
  }
  const uint8_t flags = logic.flags();
  const bool changed = events != 0 || flags != lastFlags || logic.state() != lastState;
  if (!changed && now - lastSentAt < REPLY_INTERVAL_MS) {
    return;
  }

  uint8_t frame[FRAME_SIZE];
  const uint16_t reactionMs = (events & FLAG_ACK_PRESSED) ? logic.reactionMs() : 0;
  buildReply(frame, flags | events, reactionMs, logic.state(), sequence++);
  Serial.write(frame, FRAME_SIZE);

  lastSentAt = now;
  lastFlags = flags;
  lastState = logic.state();
}

void updateLight(uint32_t now) {
  digitalWrite(LINK_LED_PIN, linkLightOn(logic, now) ? HIGH : LOW);
  digitalWrite(PRESS_LED_PIN, pressLightOn(logic) ? HIGH : LOW);

  static Colour shown = COLOUR_OFF;
  const Colour wanted = lightFor(logic, now);
  if (wanted != shown) {
    led.setPixelColor(0, led.Color(wanted.red, wanted.green, wanted.blue));
    led.show();
    shown = wanted;
  }
}

void updateBuzzer(uint32_t now) {
  static uint32_t playing = 0;
  const uint32_t wanted = toneFor(logic, now);
  if (BUZZER_ENABLED && wanted != playing) {
    ledcWriteTone(BUZZER_PIN, wanted);
    playing = wanted;
  }
}

void setup() {
  Serial.begin(SERIAL_BAUD);
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  pinMode(FALSE_ALARM_BUTTON_PIN, INPUT_PULLUP);
  pinMode(CALIBRATE_BUTTON_PIN, INPUT_PULLUP);
  pinMode(LINK_LED_PIN, OUTPUT);
  pinMode(PRESS_LED_PIN, OUTPUT);

  led.begin();
  led.setBrightness(LED_BRIGHTNESS);
  led.show();

  if (BUZZER_ENABLED) {
    ledcAttach(BUZZER_PIN, 2000, 10);
    ledcWriteTone(BUZZER_PIN, 0);
  }

  if (!screen.connect()) {
    Serial.println("OLED not found. Trying again every second.");
  }
  // Core 0, low priority. loop() runs on core 1.
  xTaskCreatePinnedToCore(screenTask, "screen", 4096, nullptr, 1, nullptr, 0);
  Serial.println("DriveGuard alert unit ready.");
}

// Reads the three buttons and returns a flag for each one that did something.
uint8_t readButtons(uint32_t now) {
  uint8_t events = 0;

  if (button.update(digitalRead(BUTTON_PIN) == LOW, now) && logic.onButton(button.pressedAt(), now)) {
    events |= FLAG_ACK_PRESSED;
    if (logic.testMode()) Serial.printf("Reaction time: %u ms\n", logic.reactionMs());
  }
  if (falseAlarmButton.update(digitalRead(FALSE_ALARM_BUTTON_PIN) == LOW, now) && logic.onFalseAlarmButton(now)) {
    events |= FLAG_FALSE_ALARM;
    if (logic.testMode()) Serial.println("Marked as a false alarm.");
  }
  if (calibrateButton.update(digitalRead(CALIBRATE_BUTTON_PIN) == LOW, now) && logic.canCalibrate()) {
    events |= FLAG_CALIBRATE;
    if (logic.testMode()) Serial.println("Calibration requested.");
  }
  logic.setHolding(calibrateButton.isHolding(now));
  return events;
}

void loop() {
  const uint32_t now = millis();

  readSerial(now);
  logic.tick(now);

  const uint8_t events = readButtons(now);
  updateLight(now);
  updateBuzzer(now);
  sendReply(events, now);

  portENTER_CRITICAL(&screenLock);
  screenCopy = logic;
  portEXIT_CRITICAL(&screenLock);

  delay(1);
}
