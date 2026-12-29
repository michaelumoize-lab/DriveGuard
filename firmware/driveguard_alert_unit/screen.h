// Draws the alert unit's state on the 128x64 OLED.
#pragma once

#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <Wire.h>

#include "alert_logic.h"

class Screen {
 public:
  // Finds and starts the OLED. Returns false if it does not answer.
  bool connect() {
    Wire.end();
    freeBus();
    Wire.begin(OLED_SDA_PIN, OLED_SCL_PIN);
    const uint8_t addresses[] = {0x3C, 0x3D};
    for (uint8_t address : addresses) {
      if (answers(address)) {
        address_ = address;
        return display_.begin(SSD1306_SWITCHCAPVCC, address, true, false);
      }
    }
    return false;
  }

  bool isConnected() { return address_ != 0 && answers(address_); }

  void draw(const AlertLogic &logic, uint32_t now) {
    display_.clearDisplay();
    display_.setTextSize(1);
    display_.setTextColor(SSD1306_WHITE);

    drawTopLine(logic);
    drawBanner(logic.calibrating() ? lookName(logic.frame().zone) : stateName(logic.state()));

    display_.setTextSize(1);
    display_.setTextColor(SSD1306_WHITE);
    display_.setCursor(0, 46);
    display_.print(logic.markedWithin(FALSE_ALARM_NOTICE_MS, now) ? "Marked: false alarm" : hint(logic));

    display_.setCursor(0, 56);
    if (logic.reactionMs() > 0) {
      display_.printf("FPS %u  ACK %ums", logic.frame().fps, logic.reactionMs());
    } else {
      display_.printf("FPS %u  ACK --", logic.frame().fps);
    }
    display_.display();
  }

 private:
  static bool answers(uint8_t address) {
    Wire.beginTransmission(address);
    return Wire.endTransmission() == 0;
  }

  // The OLED keeps its power when the ESP32 restarts. If that happens in the
  // middle of a message, the OLED waits for the rest and blocks the bus. Nine
  // clock pulses and a stop signal let it finish.
  static void freeBus() {
    pinMode(OLED_SDA_PIN, INPUT_PULLUP);
    pinMode(OLED_SCL_PIN, OUTPUT_OPEN_DRAIN);
    for (int i = 0; i < 9; i++) {
      digitalWrite(OLED_SCL_PIN, LOW);
      delayMicroseconds(5);
      digitalWrite(OLED_SCL_PIN, HIGH);
      delayMicroseconds(5);
    }
    digitalWrite(OLED_SCL_PIN, LOW);
    pinMode(OLED_SDA_PIN, OUTPUT_OPEN_DRAIN);
    digitalWrite(OLED_SDA_PIN, LOW);
    delayMicroseconds(5);
    digitalWrite(OLED_SCL_PIN, HIGH);
    delayMicroseconds(5);
    digitalWrite(OLED_SDA_PIN, HIGH);
    delayMicroseconds(5);
  }

  void drawTopLine(const AlertLogic &logic) {
    display_.setCursor(0, 0);
    if (logic.testMode()) {
      display_.print("TEST MODE - NOT LIVE");
      return;
    }
    if (logic.calibrating()) {
      display_.print("CALIBRATING");
      return;
    }
    const bool live = logic.hostSeen() && logic.state() != UnitState::LinkLost;
    const uint8_t perclos = live ? logic.frame().perclos : PERCLOS_UNKNOWN;
    if (perclos == PERCLOS_UNKNOWN) {
      display_.print("PERCLOS --");
    } else {
      display_.printf("PERCLOS %u%%", perclos);
      display_.fillRect(2, 12, 124 * perclos / 100, 4, SSD1306_WHITE);
    }
    display_.drawRect(0, 10, 128, 8, SSD1306_WHITE);
    display_.setCursor(90, 0);
    display_.print(live ? zoneName(logic.frame().zone) : "--");
  }

  void drawBanner(const char *text) {
    display_.fillRect(0, 21, 128, 21, SSD1306_WHITE);
    display_.setTextSize(2);
    display_.setTextColor(SSD1306_BLACK);
    display_.setCursor(4, 24);
    display_.print(text);
  }

  // At most 10 characters fit in the banner.
  static const char *stateName(UnitState state) {
    switch (state) {
      case UnitState::Normal:
        return "NORMAL";
      case UnitState::Attention:
        return "ATTENTION";
      case UnitState::Warning:
        return "WARNING";
      case UnitState::Critical:
        return "CRITICAL";
      case UnitState::Standby:
        return "STANDBY";
      case UnitState::Degraded:
        return "NO VIEW";
      case UnitState::LinkLost:
        return "LINK LOST";
      case UnitState::Waiting:
        break;
    }
    return "WAITING";
  }

  // At most 21 characters fit on the line.
  static const char *hint(const AlertLogic &logic) {
    if (logic.holding()) return logic.calibrating() ? "Keep holding: cancel" : "PARK FIRST. Keep hold";
    if (logic.calibrating()) return lookHint(logic.frame().zone);
    if (logic.silenced()) return "Alarm silenced";
    if (logic.escalated()) return "PRESS THE BUTTON NOW";
    if (logic.isAlarm()) return "Press the button";
    switch (logic.state()) {
      case UnitState::Attention:
        return "Stay alert";
      case UnitState::Standby:
        return "Not monitoring yet";
      case UnitState::Degraded:
        return "Check face and light";
      case UnitState::LinkLost:
        return "HOST LINK LOST";
      case UnitState::Waiting:
        return "Start DriveGuard";
      default:
        return "Monitoring";
    }
  }

  static const char *lookName(uint8_t zone) {
    const char *const names[] = {"LOOK AHEAD", "LOOK LEFT", "LOOK RIGHT", "LOOK DOWN"};
    return names[zone];
  }

  static const char *lookHint(uint8_t zone) {
    const char *const hints[] = {"At the road ahead", "At the left mirror", "At the right mirror", "At the dashboard"};
    return hints[zone];
  }

  static const char *zoneName(uint8_t zone) {
    const char *const names[] = {"CENTER", "LEFT", "RIGHT", "DASH"};
    return zone < 4 ? names[zone] : "--";
  }

  uint8_t address_ = 0;
  Adafruit_SSD1306 display_{128, 64, &Wire, -1};
};
