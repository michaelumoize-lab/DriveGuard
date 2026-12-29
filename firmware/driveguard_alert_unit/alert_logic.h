// Decides what the alert unit should be doing: which state it is in, whether
// the alarm is silenced, when to escalate and how fast the driver reacted.
// No Arduino code in here, so it can be tested on a computer.
#pragma once

#include "config.h"
#include "protocol.h"

// Turns a bouncing button into clean presses.
class Button {
 public:
  // Returns true once per press. pressedAt() then gives when it began.
  bool update(bool isDown, uint32_t now) {
    if (isDown != candidate_) {
      candidate_ = isDown;
      since_ = now;
    }
    if (candidate_ == stable_ || now - since_ < DEBOUNCE_MS) {
      return false;
    }
    stable_ = candidate_;
    return stable_;
  }

  uint32_t pressedAt() const { return since_; }

 private:
  bool stable_ = false;
  bool candidate_ = false;
  uint32_t since_ = 0;
};

// Fires once when a button has been held long enough.
class HoldButton {
 public:
  bool update(bool isDown, uint32_t now) {
    if (!isDown) {
      down_ = false;
      return false;
    }
    if (!down_) {
      down_ = true;
      fired_ = false;
      since_ = now;
    }
    if (fired_ || now - since_ < CALIBRATE_HOLD_MS) {
      return false;
    }
    fired_ = true;
    return true;
  }

  // True while a hold is under way, for the message on the screen.
  bool isHolding(uint32_t now) const { return down_ && !fired_ && now - since_ >= HOLD_NOTICE_MS; }

 private:
  bool down_ = false;
  bool fired_ = false;
  uint32_t since_ = 0;
};

class AlertLogic {
 public:
  void onHostFrame(const HostFrame &frame, uint32_t now) {
    hostSeen_ = true;
    testMode_ = false;
    lastFrameAt_ = now;
    frame_ = frame;
    enter(frame.state, now);
  }

  // Typed test commands work only until the laptop software connects.
  bool setTestState(UnitState state, uint32_t now) {
    if (hostSeen_) {
      return false;
    }
    testMode_ = true;
    enter(state, now);
    return true;
  }

  // Silences the current alarm only. Returns true if there was one to silence.
  bool onButton(uint32_t pressedAt, uint32_t now) {
    if (!isAlarm() || silenced_) {
      return false;
    }
    const int32_t reaction = static_cast<int32_t>(pressedAt - alarmStartedAt_);
    if (reaction < 0) {
      return false;  // pressed before the alarm began, so not a response to it
    }
    reactionMs_ = reaction > 65535 ? 65535 : (reaction == 0 ? 1 : static_cast<uint16_t>(reaction));
    silenced_ = true;
    escalated_ = false;
    acknowledged_ = true;
    silencedAt_ = now;
    return true;
  }

  // Marks the current or most recent alert as wrong, once per alert. It only
  // records the driver's opinion: the alarm and the detection carry on.
  bool onFalseAlarmButton(uint32_t now) {
    const bool canMark = isAlert(state_) || (alertSeen_ && now - alertEndedAt_ < FALSE_ALARM_WINDOW_MS);
    if (!canMark || alertMarked_ || state_ == UnitState::LinkLost) {
      return false;
    }
    alertMarked_ = true;
    markedAt_ = now;
    return true;
  }

  // Calibration pauses drowsiness alerts, so it cannot be used to escape an alarm.
  bool canCalibrate() const { return (connected() || testMode_) && !isAlarm(); }
  void setHolding(bool isHolding) { holding_ = isHolding && canCalibrate(); }

  void tick(uint32_t now) {
    if (hostSeen_ && state_ != UnitState::LinkLost && now - lastFrameAt_ > LINK_TIMEOUT_MS) {
      enter(UnitState::LinkLost, now);
    }
    if (!isAlarm()) {
      return;
    }
    if (silenced_) {
      if (now - silencedAt_ >= REARM_AFTER_MS) {
        startAlarm(now);  // the danger is still there
      }
    } else if (now - alarmStartedAt_ >= ESCALATE_AFTER_MS) {
      escalated_ = true;
    }
  }

  uint8_t flags() const {
    uint8_t result = 0;
    if (escalated_) result |= FLAG_ESCALATED;
    if (state_ == UnitState::LinkLost) result |= FLAG_LINK_FAULT;
    if (silenced_) result |= FLAG_SILENCED;
    return result;
  }

  bool isAlarm() const { return isAlarmState(state_); }
  bool ackedWithin(uint32_t windowMs, uint32_t now) const { return acknowledged_ && now - silencedAt_ < windowMs; }

  bool markedWithin(uint32_t windowMs, uint32_t now) const { return alertMarked_ && now - markedAt_ < windowMs; }
  bool holding() const { return holding_; }
  bool calibrating() const { return connected() && state_ == UnitState::Standby && frame_.zone < 4; }
  bool connected() const { return hostSeen_ && state_ != UnitState::LinkLost; }

  UnitState state() const { return state_; }
  uint32_t stateSince() const { return stateSince_; }
  bool hostSeen() const { return hostSeen_; }
  bool testMode() const { return testMode_; }
  bool silenced() const { return silenced_; }
  bool escalated() const { return escalated_; }
  uint16_t reactionMs() const { return reactionMs_; }  // last measured, 0 = none yet
  const HostFrame &frame() const { return frame_; }

 private:
  static bool isAlarmState(UnitState state) { return state == UnitState::Warning || state == UnitState::Critical; }

  static bool isAlert(UnitState state) { return state == UnitState::Attention || isAlarmState(state); }

  // A new alert, or one that got worse, can be marked again.
  void trackAlert(UnitState next, uint32_t now) {
    const bool wasAlert = isAlert(state_);
    if (isAlert(next)) {
      if (!wasAlert || next > state_) {
        alertMarked_ = false;
      }
      alertSeen_ = true;
    } else if (wasAlert) {
      alertEndedAt_ = now;
    }
  }

  void enter(UnitState next, uint32_t now) {
    if (next == state_) {
      return;
    }
    const bool wasAlarm = isAlarm();
    const bool gotWorse = state_ == UnitState::Warning && next == UnitState::Critical;
    trackAlert(next, now);
    state_ = next;
    stateSince_ = now;

    if (!isAlarm()) {
      silenced_ = false;
      escalated_ = false;
    } else if (!wasAlarm || (gotWorse && silenced_)) {
      startAlarm(now);
    }
  }

  void startAlarm(uint32_t now) {
    silenced_ = false;
    escalated_ = false;
    alarmStartedAt_ = now;
  }

  UnitState state_ = UnitState::Waiting;
  HostFrame frame_;
  bool hostSeen_ = false;
  bool testMode_ = false;
  bool silenced_ = false;
  bool escalated_ = false;
  bool acknowledged_ = false;
  bool holding_ = false;
  bool alertSeen_ = false;
  bool alertMarked_ = false;
  uint16_t reactionMs_ = 0;
  uint32_t stateSince_ = 0;
  uint32_t lastFrameAt_ = 0;
  uint32_t alarmStartedAt_ = 0;
  uint32_t silencedAt_ = 0;
  uint32_t alertEndedAt_ = 0;
  uint32_t markedAt_ = 0;
};
