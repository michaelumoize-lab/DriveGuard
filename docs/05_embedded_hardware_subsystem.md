# Deliverable 5: Embedded Hardware Subsystem & Cyber-Physical HMI Specification

**Project:** DriveGuard  
**Author:** Michael Umoize (Computer Engineering)  
**Component:** Embedded Microcontroller, Closed-Loop Human-in-the-Loop (HITL) Actuators, and In-Cabin Telemetry  
**Implementation Status:** **IN PROGRESS (firmware and laptop link written, not yet run on hardware)**

> [!IMPORTANT]
> **Truthfulness & Scope Notice:** The ESP32 firmware is in `firmware/driveguard_alert_unit/`. Its logic is tested on a computer (`firmware/tests/`), but it has not yet been run on the board. The laptop side is `backend/app/alerts/esp32_controller.py`, tested against a simulated board. It is off by default (`ALERT_UNIT_PORT`, or `--alert-unit` on the desktop launchers). The buzzer and the optional extensions are still planned. `/dashboard/hardware` in the Next.js dashboard is a **browser-only simulation** of this protocol for academic visualization. All electrical current/power figures in Section 3.7 are **datasheet design estimates**, not measured bench results.

---

## 1. Executive Summary & Academic Engineering Motivation

In commercial automotive engineering (e.g., Euro NCAP DMS compliance, ISO 26262 Functional Safety), a driver monitoring system cannot exist solely as high-level application software. General-purpose operating systems (Windows, Linux, macOS) are non-deterministic, suffer from unpredictable thread scheduling and garbage collection latencies, and rely on browser or OS sound daemons that can be muted, delayed, or drowned out by in-cabin ambient noise.

To satisfy the rigorous requirements of an accredited **Computer Engineering (CpE)** curriculum, **DriveGuard** is designed to extend its on-device computer vision pipeline into a **cyber-physical safety system**.

A dedicated secondary microcontroller unit (**ESP32-WROOM-32**) acts as a **real-time safety co-processor**, communicating with the host Python engine over a full-duplex USB-UART serial link. The **core build** drives a multi-modal Human-Machine Interface (HMI)—combining visual (**0.96" SSD1306 OLED** + **WS2812 RGB Status LED**) and acoustic (**Passive Piezo Buzzer** via hardware LEDC PWM) warnings—while closing the control loop through a physical **Driver Acknowledge / Alarm-Stop Button** with reaction-time measurement and unacknowledged escalation. **Haptic vibration (DRV2605L + LRA/ERM)** and **electrical power profiling (INA219)** are specified as modular **optional I²C extensions** on the same bus.

```mermaid
flowchart TD
    subgraph Host ["Vision Processing Layer (Host PC — Local Python Engine)"]
        CV["MediaPipe 478 Landmarks & 6-DoF Head Pose"]
        PDBP["Personalized 4-Zone Baselines (PDBP)"]
        FSM_HOST["Deterministic DecisionEngine & AlertStateManager"]
        SERIAL["Non-Blocking Serial Controller (esp32_controller.py)"]

        CV --> PDBP --> FSM_HOST --> SERIAL
    end

    subgraph SerialBus ["Bidirectional Physical Interconnect"]
        UART["Full-Duplex USB-UART Serial Link (115200 Baud, 8-N-1)\nHost -> MCU: 8-Byte Telemetry (0xAA..0x55)\nMCU -> Host: 8-Byte Heartbeat & ACK (0xBB..0x55)"]
        SERIAL <-->|"UART TX / RX"| UART
    end

    subgraph EmbeddedController ["Embedded Safety Subsystem (ESP32-WROOM-32)"]
        ISR["UART RX Interrupt / Ring Buffer"]
        WDT["Hardware Watchdog Supervisor (500 ms Timeout)"]
        FSM["Safety Alert State Machine\n(NORMAL | STANDBY | ATTENTION | WARNING | CRITICAL | FAULT)"]
        TIMER["Reaction Time & Escalation Timer (HITL)"]

        UART <--> ISR
        ISR --> FSM
        ISR --> WDT
        WDT -.->|"Heartbeat Timeout"| FSM
        FSM <--> TIMER
        TIMER -->|"ACK / Escalation Frame"| UART
    end

    subgraph CoreI2C ["Core I2C Bus (SDA: GPIO 21, SCL: GPIO 22)"]
        OLED["0.96'' SSD1306 OLED HUD\n(Address: 0x3C)"]
    end

    subgraph CoreGPIO ["Core Direct Microcontroller I/O"]
        BUZZ["Passive Piezo Buzzer\n(GPIO 33 — LEDC Hardware PWM)"]
        RGB["WS2812 RGB LED Module\n(GPIO 13, one data wire)"]
        BTN["Driver Acknowledge / Alarm-Stop Button\n(GPIO 25 — INPUT_PULLUP)"]
    end

    subgraph OptionalI2C ["Optional Plug-In I2C Extensions (Shared GPIO 21 / 22)"]
        DRV["[Optional] TI DRV2605L Haptic Driver\n(Address: 0x5A) -> LRA/ERM Motor"]
        INA["[Optional] TI INA219 Power Monitor\n(Address: 0x40)"]
    end

    subgraph PhysicalWorld ["In-Cabin Physical Environment"]
        DRIVER["Driver Vigilance Response"]
    end

    FSM --> OLED
    FSM --> BUZZ
    FSM --> RGB
    FSM -.-> DRV
    FSM -.-> INA
    BTN -->|"Press (40 ms Debounce)"| TIMER
    BUZZ -.->|"Graded Acoustic Tones / Siren"| DRIVER
    RGB -.->|"Peripheral Color Status"| DRIVER
    OLED -.->|"Line-of-Sight Mini-HUD"| DRIVER
    DRV -.->|"Optional Tactile Pulse"| DRIVER
    DRIVER -.->|"Press to Acknowledge & Stop Current Alarm"| BTN
```

---

## 2. Hardware Bill of Materials (BOM) & Electrical Roles

All components operate on standard 3.3 V logic (with optional 5 V transistor staging for higher buzzer SPL). The BOM is explicitly split into **Core Build** components (required for Phase 9 delivery) and **Optional Extensions** (plug-in I²C modules sharing the same bus without firmware redesign).

### 2.1 Core Hardware BOM (Required)

| # | Component | Model / Part | Bus / Interface | Hardware Address / Pin | Primary Functional Role in DriveGuard |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Safety Co-Processor** | ESP32-WROOM-32 DevKit | USB-UART (`UART0`) | USB Serial (115200 baud, 8-N-1) | Binary packet parsing, real-time alert FSM, 500 ms hardware watchdog supervision, buzzer PWM, WS2812 control, and bidirectional heartbeat/ACK. |
| **2** | **In-Cabin Mini-HUD** | 0.96" Monochrome SSD1306 OLED (128×64) | I²C Bus | `0x3C` (`SDA=GPIO 21`, `SCL=GPIO 22`) | Line-of-sight peripheral dashboard displaying live alert state, PERCLOS bar gauge, gaze zone badge, link FPS, and fault/ACK messages. |
| **3** | **Graded Acoustic Alarm** | Passive Piezo Buzzer *(3.3 V module or 5 V piezo + 2N2222/BC547 NPN driver)* | Hardware Timer PWM | `GPIO 33` (`LEDC Ch 0`) | Generates distinct frequencies and sweeping sirens per alert severity (`ATTENTION`, `WARNING`, `CRITICAL`, `FAULT`, `ACK`) with zero OS audio latency. |
| **4** | **Peripheral Status Light** | WS2812 RGB LED module (5V, DI, GND) | One-wire data (800 kHz) | `DI=GPIO 13` | Glance-free peripheral visual indicator mapping every vigilance, calibration, acknowledgement, and watchdog fault state to a distinct color and blink cadence. |
| **5** | **Driver Acknowledge / Alarm-Stop Button** | Momentary Tactile Push Button | Digital GPIO (polled every ~1 ms) | `GPIO 25` (`INPUT_PULLUP` to `GND`) | Closes the control loop: silences the **current** alarm episode on press, measures driver reaction time ($t_{\text{reaction}}$ in ms), and sends an ACK frame back to the host. |
| **6** | **False Alarm Button** | Momentary Tactile Push Button | Digital GPIO (polled every ~1 ms) | `GPIO 26` (`INPUT_PULLUP` to `GND`) | Lets the driver mark an alert as wrong, for the evaluation data. It never silences an alarm or changes detection. |
| **7** | **Calibrate Button** | Momentary Tactile Push Button | Digital GPIO (polled every ~1 ms) | `GPIO 27` (`INPUT_PULLUP` to `GND`) | Held for 3 s to start calibration, or to cancel it. Refused during an alarm, because calibration pauses drowsiness alerts. The OLED shows where to look. |
| **8** | **Connection Light** | Blue LED + series resistor | Digital GPIO | `GPIO 18` | Steady while the laptop is connected, blinking while it is not. |
| **9** | **"Press Now" Light** | White LED + series resistor | Digital GPIO | `GPIO 19` | On while an alarm is waiting for the acknowledge button. |

### 2.2 Optional Hardware Extensions (Plug-In I²C Modules)

| # | Component | Model / IC | Bus / Interface | Hardware Address / Pin | Optional Role in DriveGuard |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **10** | **Haptic Controller & Motor** *(Optional)* | Texas Instruments DRV2605L + LRA Coin (or 10 mm ERM Disc) | I²C Bus | `0x5A` (shared `GPIO 21/22`) | Somatosensory steering-wheel/seat-pad vibration pulses for noisy cabin environments; auto-detected at boot via I²C probe. |
| **11** | **Energy Profiler** *(Optional)* | Texas Instruments INA219 | I²C Bus | `0x40` (shared `GPIO 21/22`) | High-side current and voltage sensing ($0.1\ \Omega$ shunt) for empirical thesis power-draw curves across vigilance states; auto-detected at boot. |

---

## 3. Detailed Component Implementation

### 3.1 ESP32 Real-Time Safety Co-Processor
* **Independent Execution Environment:** Runs FreeRTOS / bare-metal firmware decoupled from the host PC's operating system.
* **Non-Blocking Interrupt Architecture:**
  * **UART Reception:** Ring-buffered byte ingestion over USB-UART (`115200 baud, 8-N-1`) to prevent frame drops during telemetry streaming.
  * **Hardware Watchdog Supervisor (WDT):** A 500 ms timer resets on every valid Host → MCU telemetry packet. If the host freezes, crashes, or stops transmitting for > 500 ms, the MCU transitions to `SYSTEM_FAULT` (distinct fault tone, magenta/red RGB alert, and OLED `"HOST LINK LOST"` banner).
* **Firmware Structure:**
  * `loop()` (core 1, about every 1 ms): reads laptop messages, checks the link timeout, reads the button, updates the light and buzzer, and sends replies (every 250 ms and on every change).
  * `screenTask` (core 0, low priority, up to about 15 Hz): redraws the OLED from a copy of the state, so a slow redraw cannot delay an alarm. If the OLED stops answering, for example after the ESP32 restarts in the middle of a screen update, the task frees the I²C bus and reconnects every second.

### 3.2 Passive Piezo Buzzer & Hardware LEDC PWM
* **Why Passive Instead of Active?** DriveGuard uses a 4-tier severity model (`NORMAL`, `ATTENTION`, `WARNING`, `CRITICAL`) plus `SYSTEM_FAULT` and `ACK`. An active buzzer has a single fixed pitch and can only vary cadence. A **passive piezo buzzer** driven by ESP32 hardware `LEDC` PWM produces unmistakable frequency-graded warnings with zero CPU blocking and the same single-pin cost.
* **Electrical Drive Note:** Connect via a 3-pin passive buzzer module (onboard driver transistor) or a simple 2N2222 / BC547 NPN transistor + 1 kΩ base resistor powered from the ESP32 `5V/VIN` rail so the buzzer achieves cabin-audible loudness without exceeding ESP32 GPIO current limits (max 12–20 mA recommended).
* **Variable Frequency Warning Profiles:**
  * `DRIVER_ACK`: Crisp confirmation chirp ($2.2\text{ kHz}$, 60 ms).
  * `ATTENTION`: Gentle single chirp ($1.8\text{ kHz}$, 80 ms) — non-startling early cue.
  * `WARNING`: Pulsing dual-tone ($2.4\text{ kHz} \leftrightarrow 3.2\text{ kHz}$ at 4 Hz).
  * `CRITICAL`: High-urgency continuous sweeping siren ($2.5\text{ kHz} \leftrightarrow 4.0\text{ kHz}$).
  * `CRITICAL_ESCALATED` *(unacknowledged > 3.0 s)*: Maximum-duty rapid high-pitch siren ($3.5\text{ kHz} \leftrightarrow 4.2\text{ kHz}$).
  * `SYSTEM_FAULT` *(500 ms watchdog timeout)*: Distinct slow low-tone diagnostic beep ($1.0\text{ kHz}$, 200 ms every 1.5 s).

### 3.3 WS2812 RGB Status LED
* **Ergonomic Purpose:** Provides zero-cognitive-load peripheral visual status without requiring the driver to read small OLED text.
* **Wiring:** `5V` to `VIN`, `GND` to `GND`, and `DI` to `GPIO 13`. The module has its own driver chip and needs no external resistors. If the 3.3 V data signal is unreliable with 5 V power, power the module from `3V3`.
* **Flash Limit:** All flashing stays below 3 times a second, the usual photosensitivity limit.
* **State-to-Color Mapping:**

| System State | RGB Color & Pattern | Operational Meaning |
| :--- | :--- | :--- |
| `NORMAL` | **Solid Green** | Monitoring active, driver attentive, host link healthy |
| `CALIBRATING` / `STANDBY` | **Breathing Blue** | Connected to host; calibrating or awaiting valid PDBP profile |
| `DEGRADED` *(poor light / face lost)* | **Slow-Blink Cyan** | Vision sensor degraded (`INSUFFICIENT_DATA`) |
| `ATTENTION` | **Slow-Blink Amber (R+G)** | Early fatigue cue (closure ≥ 0.5 s, single yawn) |
| `WARNING` | **Fast-Blink Red** | Elevated fatigue (PERCLOS, prolonged blinks, persistent distraction) |
| `CRITICAL` | **Faster-Blink Red** (solid red once escalated) | Urgent hazard (microsleep ≥ 1.5 s, nodding microsleep) |
| `SYSTEM_FAULT` | **Alternating Magenta / Red** | 500 ms UART watchdog expired (host stopped / link broken) |
| `DRIVER_ACK` | **Brief White Flash (150 ms)** | Visual confirmation that alarm-stop button press was registered |

### 3.4 SSD1306 In-Cabin Mini-HUD
* **Ergonomic Safety Rationale:** Mounted near the instrument cluster / steering column in the driver's forward peripheral field to avoid glancing at a laptop screen.
* **Display Layout (128×64 monochrome):**
  ```text
  +--------------------------------+
  | PERCLOS: 18%    ZONE: CENTER   |  <- Top Status Bar
  | [||||||||                    ] |  <- Proportional PERCLOS Gauge
  | STATE: DROWSY WARNING          |  <- High-Contrast Inverted Banner
  | FPS: 28 | ACK: 482ms | LINK:OK |  <- Real-Time Diagnostic Footer
  +--------------------------------+
  ```
  *(When the optional INA219 module is present at `0x40`, the footer can cycle or display live power draw in mW.)*

### 3.5 Human-in-the-Loop (HITL) Driver Acknowledge / Alarm-Stop Button
* **Hardware:** Momentary tactile switch wired between `GPIO 25` (`INPUT_PULLUP`) and `GND`, read about every 1 ms with a 40 ms debounce. Buttons must not use GPIO 34, 35, 36 or 39: those pins have no internal pull-up. The reaction time uses the start of the press, not the end of the debounce.
* **Closed-Loop Control & Safety Rules:**
  1. **Reaction-Time Chronometry ($t_{\text{reaction}}$):** The millisecond `WARNING` or `CRITICAL` begins, the MCU records the start time (`millis()`).
  2. **Immediate Alarm Stoppage (Episode-Scoped):** Pressing the button immediately silences the passive buzzer (and optional haptics), flashes the RGB LED white for 150 ms, computes $t_{\text{reaction}}$ (ms), and transmits an immediate **MCU → Host ACK frame** (`0xBB ... 0x55`) so the Python backend logs the acknowledgement and silences its own laptop audio for the same 2.0 s. The detected danger is never reset by a button press.
  3. **No Permanent Mute (Safety Floor):** The button silences **only the active alarm episode** (with a brief 2.0 s re-arm grace window). It **never** disables monitoring or permanently mutes future alarms. If the host still reports an active hazard (e.g., eyes still closed or driver nods off again), the alarm automatically re-triggers.
  4. **Unacknowledged Escalation (> 3.0 s):** If a `WARNING` or `CRITICAL` alert is **not** acknowledged within **3.0 seconds**, the MCU sets the `ESCALATED_UNACK` flag, switches the buzzer to maximum-urgency siren cadence with a solid red light, and reports the escalation back to the host.

### 3.6 Optional Extension: DRV2605L & LRA/ERM Haptic Actuator
* Connected on the shared I²C bus (`0x5A`). Probed once at boot; if absent, firmware runs cleanly in core audio+visual mode with zero errors.
* When connected, mirrors alert tiers using Immersion TS2000 waveforms: Waveform #1 (*Strong Click*) for `ATTENTION`, Waveforms #10/#47 (*Double Click / Buzz*) for `WARNING`, and Waveform #14 (*Strong Buzz Loop*) for `CRITICAL` until acknowledged.

### 3.7 Optional Extension: INA219 Current & Power Profiler
* Connected on the shared I²C bus (`0x40`) with a $0.1\ \Omega$ shunt resistor for empirical thesis power-draw plots. Probed once at boot; omitted gracefully if not installed.
* **Datasheet Design Estimates (Not Yet Bench-Measured):**
  * *Core Idle / Normal (ESP32 + OLED + Green LED):* ~50–80 mA (@ 3.3–5 V rail)
  * *Core Critical Alert (OLED + Red Strobe + Piezo Siren):* ~90–130 mA
  * *With Optional Haptics Active (DRV2605L + LRA):* +70–100 mA surge during pulses

---

## 4. Bidirectional Serial Protocol & Fail-Safe Architecture

Rather than verbose JSON strings, host and MCU exchange packed, fixed-size **8-Byte Binary Frames** over USB-UART at **115200 baud (`8-N-1`)**.

### 4.1 Host → MCU: 8-Byte Telemetry Frame (10–30 Hz)

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|  Magic (0xAA) |   Alert State |  PERCLOS (0..100) | Gaze Zone |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
| Host Frame Rate | Heartbeat Seq | Checksum (XOR) | Footer (0x55) |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

The laptop sends every 100 ms, and at once when the state changes. This is separate from the camera rate, because the engine accepts frames up to 1500 ms apart. If detection produces no result for longer than 1500 ms, sending stops and the ESP32 reports a lost link.

The state follows the **live** danger. `AlertStateManager` keeps an alert on for a while after the driver recovers; during that time the ESP32 shows `ATTENTION`, not an alarm. If the face is lost during an alarm, the alarm continues.

1. **Magic (`0xAA`, 1 byte):** Host-to-MCU frame start delimiter.
2. **Alert State (`uint8`, 1 byte)** — aligned with DriveGuard's `AlertStateManager` & operational states:
   * `0x00`: `NORMAL` (monitoring active, attentive)
   * `0x01`: `ATTENTION` (early cue: extended closure ≥ 0.5 s, yawn)
   * `0x02`: `WARNING` (elevated PERCLOS, prolonged blinks, persistent distraction)
   * `0x03`: `CRITICAL` (microsleep ≥ 1.5 s, nodding microsleep)
   * `0x04`: `CALIBRATING` / `STANDBY` (uncalibrated or calibration in progress)
   * `0x05`: `DEGRADED` (`INSUFFICIENT_DATA`: poor lighting, blur, or face lost)
3. **PERCLOS (`uint8`, 1 byte):** Rolling 60 s P80 PERCLOS percentage (`0..100`; `255` = unobserved/unreliable).
4. **Gaze Zone (`uint8`, 1 byte):** `0x00` `CENTER` | `0x01` `LEFT_MIRROR` | `0x02` `RIGHT_MIRROR` | `0x03` `DASHBOARD` | `0x04` `OUT_OF_BOUNDS` / `UNKNOWN`. In state `0x04` this is the zone the driver should look at during calibration; `0x04` means not calibrating.
5. **Host Frame Rate (`uint8`, 1 byte):** Current vision loop FPS (`0..60`).
6. **Heartbeat Sequence (`uint8`, 1 byte):** Rolling counter (`0..255`) incremented on every transmitted packet.
7. **Checksum (`uint8`, 1 byte):** XOR of bytes 1 through 5 (`b[1] ^ b[2] ^ b[3] ^ b[4] ^ b[5]`).
8. **Footer (`0x55`, 1 byte):** Frame termination delimiter.

### 4.2 MCU → Host: 8-Byte Heartbeat & Acknowledgement Frame (4 Hz + Event-Driven)

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|  Magic (0xBB) |  Status Flags |  ReactionTime_ms (uint16 BE)  |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|  MCU Alert St | Heartbeat Seq | Checksum (XOR) | Footer (0x55) |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

1. **Magic (`0xBB`, 1 byte):** MCU-to-Host frame start delimiter.
2. **Status Flags (`uint8`, 1 byte, bitmask):**
   * Bit 0 (`0x01`): `ACK_PRESSED` — Driver pressed the alarm-stop button since last frame.
   * Bit 1 (`0x02`): `ESCALATED_UNACK` — Alert went unacknowledged > 3.0 s; escalation active.
   * Bit 2 (`0x04`): `WATCHDOG_FAULT` — MCU experienced a host-link timeout.
   * Bit 3 (`0x08`): `EPISODE_SILENCED` — Current alarm episode is silenced by driver ACK.
   * Bit 4 (`0x10`): `HAPTICS_PRESENT` — Optional DRV2605L detected on I²C.
   * Bit 5 (`0x20`): `INA219_PRESENT` — Optional INA219 detected on I²C.
   * Bit 6 (`0x40`): `FALSE_ALARM` — Driver marked the current or most recent alert as wrong (once per alert, up to 10 s after it ends). The host logs `DRIVER_MARKED_FALSE_ALARM` with the alert's level, reason and time.
   * Bit 7 (`0x80`): `CALIBRATE` — Calibrate button held for 3 s. The host starts or cancels calibration, and ignores requests older than 1 s so one made while paused has no later effect.
3. **ReactionTime_ms (`uint16` big-endian, 2 bytes):** Measured driver reaction time in milliseconds (`0..65535`; `0` when no new ACK).
4. **MCU Alert State (`uint8`, 1 byte):** Current state active on the MCU FSM (`0x00`..`0x05`, `0xFF` = `SYSTEM_FAULT`).
5. **Heartbeat Sequence (`uint8`, 1 byte):** Rolling MCU counter (`0..255`).
6. **Checksum (`uint8`, 1 byte):** XOR of bytes 1 through 5.
7. **Footer (`0x55`, 1 byte):** Frame termination delimiter.

### 4.3 Bidirectional Fail-Safe & Disconnect Contract

| Failure Scenario | Required System Behaviour |
| :--- | :--- |
| **Laptop freezes or link silent > 500 ms; or no detection result for > 1500 ms** | ESP32 watchdog expires → enters `SYSTEM_FAULT` → alternating magenta/red RGB LED, slow 1.0 kHz diagnostic beep, OLED displays `"HOST LINK LOST"`. Automatically recovers once valid host heartbeats resume. |
| **USB cable unplugged / ESP32 loses power** | Python `esp32_controller.py` catches `SerialException` inside its dedicated background thread without blocking or crashing the vision loop. **Laptop audio warnings remain active**, the console logs that the unit is offline, and the thread retries every 2.0 s. *(A `"HARDWARE OFFLINE"` label on the HUD and dashboard is planned.)* |
| **Corrupted UART bytes / framing glitch** | Frames failing `Magic`, `Footer`, or `XOR Checksum` are silently discarded and counted; state holds safely until next valid frame or watchdog timeout. |
| **Driver does not acknowledge alarm (> 3.0 s)** | ESP32 escalates to maximum siren + solid red light and sets `ESCALATED_UNACK` in the MCU → Host packet so the host logs an unacknowledged emergency event. |

---

## 5. Schematic & Breadboard Interconnect Guide

```text
                    +-------------------------------------------+
                    |             ESP32-WROOM-32                |
                    |                                           |
                    | [USB] <====> Host PC (115200 Baud UART)   |
                    |                                           |
                    | [3V3] ---------------+                    |
                    | [GND] -----------+---|--------------------+-------> Common GND Rail
                    |                  |   |                    |
                    | [GPIO 21 / SDA] -|---|---+                |
                    | [GPIO 22 / SCL] -|---|---|---+            |
                    |                  |   |   |   |            |
                    | [GPIO 33] -------|---|---|---|---|---> Passive Piezo Buzzer [+] (via 3-pin module
                    |                  |   |   |   |         or NPN 2N2222 driver on 5V rail) -> GND
                    |                  |   |   |   |            |
                    | [GPIO 13] -------|---|---|---|---|---> [DI]  WS2812 RGB LED module
                    | [VIN / 5V] ------|---|---|---|---|---> [5V]  ([GND] -> GND)
                    |                  |   |   |   |            |
                    | [GPIO 25] -------|---|---|---|---|---> Ack/Stop Button -> GND (INPUT_PULLUP)
                    | [GPIO 26] -------|---|---|---|---|---> False Alarm Button -> GND (INPUT_PULLUP)
                    | [GPIO 27] -------|---|---|---|---|---> Calibrate Button -> GND (INPUT_PULLUP)
                    | [GPIO 18] --[R]--|---|---|---|---|---> Blue LED (connection) -> GND
                    | [GPIO 19] --[R]--|---|---|---|---|---> White LED (press now) -> GND
                    +------------------|---|---|---|------------+
                                       |   |   |   |
        +=== CORE I2C =================+===+===+===+===+
        |   +--------------------------+   |   |   |   |
        |   |         +--------------------+   |   |   |
        |   |         |                        |   |   |
        | +-----+---------+-----+              |   |   |
        | | GND  VCC  SDA  SCL  |              |   |   |
        | |   0.96" SSD1306     |              |   |   |
        | |   OLED (0x3C)       |              |   |   |
        | +---------------------+              |   |   |
        +======================================|===|===+
                                               |   |
        +--- OPTIONAL I2C EXTENSIONS (Shared SDA/SCL) -+
        |   +---------------------+   +--------------+ |
        |   | TI DRV2605L (0x5A)  |   | TI INA219    | |
        |   | -> LRA / ERM Motor  |   | (0x40)       | |
        |   +---------------------+   +--------------+ |
        +----------------------------------------------+
```

---

## 6. Academic Defense & Rubric Mapping

This planned embedded subsystem bridges the software-to-hardware boundary, directly targeting key ABET and Computer Engineering assessment criteria once built and bench-tested:

1. **Hardware-Software Co-Design:** Intensive 478-point computer vision runs on the host PC, while deterministic safety timing, hardware PWM acoustics, peripheral RGB/OLED I/O, and watchdog supervision run on the bare-metal/FreeRTOS MCU.
2. **Safety-Critical Fail-Safe Engineering:** Demonstrates bidirectional fault tolerance—hardware watchdog on host failure, non-blocking laptop-audio fallback on serial disconnect, and episode-scoped (non-permanent) alarm acknowledgement with 3.0 s escalation.
3. **Multi-Modal Ergonomics (HMI):** Combines glance-free peripheral RGB status, line-of-sight OLED telemetry, and frequency-graded passive piezo alarms (with modular haptic expansion).
4. **Empirical Bench Verification (Planned for Phase 9):** Serial end-to-end latency (< 20 ms target), disconnect fail-safe tests, driver reaction-time logging, and optional INA219 current/power profiling.
