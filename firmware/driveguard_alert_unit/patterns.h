// Light colours and buzzer tones for each state.
// No Arduino code in here, so it can be tested on a computer.
#pragma once

#include "alert_logic.h"

struct Colour {
  uint8_t red;
  uint8_t green;
  uint8_t blue;

  bool operator!=(const Colour &other) const {
    return red != other.red || green != other.green || blue != other.blue;
  }
};

const Colour COLOUR_OFF = {0, 0, 0};
const Colour COLOUR_WHITE = {255, 255, 255};
const Colour COLOUR_GREEN = {0, 255, 0};
const Colour COLOUR_AMBER = {255, 120, 0};
const Colour COLOUR_RED = {255, 0, 0};
const Colour COLOUR_CYAN = {0, 255, 255};
const Colour COLOUR_MAGENTA = {255, 0, 255};

// True during the first half of each period.
inline bool blinkOn(uint32_t now, uint32_t periodMs) { return now % periodMs < periodMs / 2; }

// Rises from low to high and falls back again, once per period.
inline uint32_t sweep(uint32_t now, uint32_t periodMs, uint32_t low, uint32_t high) {
  const uint32_t half = periodMs / 2;
  const uint32_t position = now % periodMs;
  const uint32_t distance = position < half ? position : periodMs - position;
  return low + (high - low) * distance / half;
}

// Flashing stays below 3 times a second, the usual photosensitivity limit.
inline Colour lightFor(const AlertLogic &logic, uint32_t now) {
  if (logic.ackedWithin(ACK_FLASH_MS, now)) {
    return COLOUR_WHITE;
  }
  switch (logic.state()) {
    case UnitState::Normal:
      return COLOUR_GREEN;
    case UnitState::Attention:
      return blinkOn(now, 1000) ? COLOUR_AMBER : COLOUR_OFF;
    case UnitState::Warning:
      return logic.escalated() || blinkOn(now, 600) ? COLOUR_RED : COLOUR_OFF;
    case UnitState::Critical:
      return logic.escalated() || blinkOn(now, 360) ? COLOUR_RED : COLOUR_OFF;
    case UnitState::Degraded:
      return blinkOn(now, 1500) ? COLOUR_CYAN : COLOUR_OFF;
    case UnitState::LinkLost:
      return blinkOn(now, 1000) ? COLOUR_MAGENTA : COLOUR_RED;
    case UnitState::Standby:
    case UnitState::Waiting:
      break;
  }
  return {0, 0, static_cast<uint8_t>(sweep(now, 3000, 20, 255))};
}

// Blue light: steady while the laptop is connected, blinking while it is not.
inline bool linkLightOn(const AlertLogic &logic, uint32_t now) { return logic.connected() || blinkOn(now, 1000); }

// White light: on while an alarm is waiting for the "I'm awake" button.
inline bool pressLightOn(const AlertLogic &logic) { return logic.isAlarm() && !logic.silenced(); }

// Buzzer frequency in Hz; 0 means silent.
inline uint32_t toneFor(const AlertLogic &logic, uint32_t now) {
  if (logic.ackedWithin(ACK_CHIRP_MS, now)) {
    return 2200;
  }
  if (logic.silenced()) {
    return 0;
  }
  const uint32_t step = now / 20 * 20;  // change pitch at most 50 times a second
  if (logic.escalated()) {
    return sweep(step, 200, 3500, 4200);
  }
  switch (logic.state()) {
    case UnitState::Attention:
      return now - logic.stateSince() < ATTENTION_CHIRP_MS ? 1800 : 0;
    case UnitState::Warning:
      return blinkOn(now, 250) ? 2400 : 3200;
    case UnitState::Critical:
      return sweep(step, 600, 2500, 4000);
    case UnitState::LinkLost:
      return now % 1500 < 200 ? 1000 : 0;
    default:
      return 0;
  }
}
