// Pins and timings for the DriveGuard alert unit. Change settings here only.
#pragma once

#include <stdint.h>

// Pins
const uint8_t LED_PIN = 13;                 // WS2812 data in (DI)
const uint8_t BUTTON_PIN = 25;              // "I'm awake"
const uint8_t FALSE_ALARM_BUTTON_PIN = 26;  // "that alert was wrong"
const uint8_t CALIBRATE_BUTTON_PIN = 27;    // hold to start or cancel calibration
const uint8_t LINK_LED_PIN = 18;            // blue: laptop connected
const uint8_t PRESS_LED_PIN = 19;           // white: press the button now
const uint8_t OLED_SDA_PIN = 21;
const uint8_t OLED_SCL_PIN = 22;
const uint8_t BUZZER_PIN = 33;

// Set to true once the passive buzzer module is wired.
const bool BUZZER_ENABLED = false;

const uint8_t LED_BRIGHTNESS = 60;  // 0-255
const uint32_t SERIAL_BAUD = 115200;

// Timings in milliseconds
const uint32_t LINK_TIMEOUT_MS = 500;   // no laptop message for this long = link lost
const uint32_t ESCALATE_AFTER_MS = 3000;  // alarm not acknowledged for this long = escalate
const uint32_t REARM_AFTER_MS = 2000;   // silence after a press if the danger continues
const uint32_t DEBOUNCE_MS = 40;
const uint32_t CALIBRATE_HOLD_MS = 3000;
const uint32_t HOLD_NOTICE_MS = 300;  // a quick tap shows nothing
const uint32_t REPLY_INTERVAL_MS = 250;
const uint32_t SCREEN_INTERVAL_MS = 60;
const uint32_t SCREEN_RETRY_MS = 1000;
const uint32_t FALSE_ALARM_WINDOW_MS = 10000;  // an alert can still be marked this long after it ends
const uint32_t FALSE_ALARM_NOTICE_MS = 1500;
const uint32_t ACK_FLASH_MS = 150;
const uint32_t ACK_CHIRP_MS = 60;
const uint32_t ATTENTION_CHIRP_MS = 80;
