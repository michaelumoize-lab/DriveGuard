// The 8-byte messages between the laptop and the ESP32.
// Specification: docs/05_embedded_hardware_subsystem.md, section 4.
// No Arduino code in here, so it can be tested on a computer.
#pragma once

#include <stddef.h>
#include <stdint.h>

const size_t FRAME_SIZE = 8;
const uint8_t HOST_MAGIC = 0xAA;
const uint8_t MCU_MAGIC = 0xBB;
const uint8_t FRAME_FOOTER = 0x55;
const uint8_t PERCLOS_UNKNOWN = 255;

enum class UnitState : uint8_t {
  Normal = 0x00,
  Attention = 0x01,
  Warning = 0x02,
  Critical = 0x03,
  Standby = 0x04,   // not monitoring; a zone below 4 means calibrating, look there
  Degraded = 0x05,  // the camera cannot judge the driver
  Waiting = 0xFE,   // no laptop message since power-on; never sent
  LinkLost = 0xFF,
};

enum ReplyFlag : uint8_t {
  FLAG_ACK_PRESSED = 0x01,
  FLAG_ESCALATED = 0x02,
  FLAG_LINK_FAULT = 0x04,
  FLAG_SILENCED = 0x08,
  // 0x10 and 0x20 are reserved for the optional vibration and power modules.
  FLAG_FALSE_ALARM = 0x40,
  FLAG_CALIBRATE = 0x80,
};

struct HostFrame {
  UnitState state = UnitState::Standby;
  uint8_t perclos = PERCLOS_UNKNOWN;
  uint8_t zone = 4;
  uint8_t fps = 0;
  uint8_t sequence = 0;
};

// XOR of bytes 1 to 5.
inline uint8_t frameChecksum(const uint8_t *frame) {
  uint8_t result = 0;
  for (size_t i = 1; i <= 5; i++) {
    result ^= frame[i];
  }
  return result;
}

// Collects bytes one at a time and finds valid laptop messages among them.
class FrameParser {
 public:
  // Returns true when this byte completes a valid message.
  bool feed(uint8_t byte, HostFrame &out) {
    buffer_[length_++] = byte;
    dropUntilMagic(0);
    if (length_ < FRAME_SIZE) {
      return false;
    }
    if (!isValid()) {
      rejected_++;
      // A real message may have started inside the damaged one.
      dropUntilMagic(1);
      return false;
    }
    out.state = static_cast<UnitState>(buffer_[1]);
    out.perclos = buffer_[2];
    out.zone = buffer_[3];
    out.fps = buffer_[4];
    out.sequence = buffer_[5];
    length_ = 0;
    return true;
  }

  uint32_t rejected() const { return rejected_; }

 private:
  bool isValid() const {
    const bool perclosOk = buffer_[2] <= 100 || buffer_[2] == PERCLOS_UNKNOWN;
    return buffer_[7] == FRAME_FOOTER && buffer_[6] == frameChecksum(buffer_) && buffer_[1] <= 0x05 &&
           perclosOk && buffer_[3] <= 4;
  }

  void dropUntilMagic(size_t start) {
    while (start < length_ && buffer_[start] != HOST_MAGIC) {
      start++;
    }
    for (size_t i = start; i < length_; i++) {
      buffer_[i - start] = buffer_[i];
    }
    length_ -= start;
  }

  uint8_t buffer_[FRAME_SIZE] = {};
  size_t length_ = 0;
  uint32_t rejected_ = 0;
};

inline void buildReply(uint8_t *frame, uint8_t flags, uint16_t reactionMs, UnitState state, uint8_t sequence) {
  frame[0] = MCU_MAGIC;
  frame[1] = flags;
  frame[2] = static_cast<uint8_t>(reactionMs >> 8);
  frame[3] = static_cast<uint8_t>(reactionMs & 0xFF);
  frame[4] = static_cast<uint8_t>(state);
  frame[5] = sequence;
  frame[6] = frameChecksum(frame);
  frame[7] = FRAME_FOOTER;
}
