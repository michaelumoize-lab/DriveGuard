# Deliverable 5: Embedded Hardware Subsystem & Cyber-Physical HMI Specification

**Project:** DriveGuard  
**Author:** Michael Umoize (Computer Engineering)  
**Component:** Embedded Microcontroller, Closed-Loop Human-in-the-Loop (HITL) Actuators, and In-Cabin Telemetry  
**Implementation Status:** **PLANNED (Design Specification — Not Yet Built)**

> [!IMPORTANT]
> **Truthfulness & Scope Notice:** No physical ESP32 firmware, serial controller (`pyserial`), or breadboard hardware exists in the repository yet. `/dashboard/hardware` in the Next.js dashboard is a **browser-only simulation** of this protocol for academic visualization. All electrical current/power figures in Section 3.7 are **datasheet design estimates**, not measured bench results.

---

## 1. Executive Summary & Academic Engineering Motivation

In commercial automotive engineering (e.g., Euro NCAP DMS compliance, ISO 26262 Functional Safety), a driver monitoring system cannot exist solely as high-level application software. General-purpose operating systems (Windows, Linux, macOS) are non-deterministic, suffer from unpredictable thread scheduling and garbage collection latencies, and rely on browser or OS sound daemons that can be muted, delayed, or drowned out by in-cabin ambient noise.

To satisfy the rigorous requirements of an accredited **Computer Engineering (CpE)** curriculum, **DriveGuard** is designed to extend its on-device computer vision pipeline into a **cyber-physical safety system**.

A dedicated secondary microcontroller unit (**ESP32-WROOM-32**) acts as a **real-time safety co-processor**, communicating with the host Python engine over a full-duplex USB-UART serial link. The **core build** drives a multi-modal Human-Machine Interface (HMI)—combining visual (**0.96" SSD1306 OLED** + **4-pin Common-Cathode RGB Status LED**) and acoustic (**Passive Piezo Buzzer** via hardware LEDC PWM) warnings—while closing the control loop through a physical **Driver Acknowledge / Alarm-Stop Button** with reaction-time measurement and unacknowledged escalation. **Haptic vibration (DRV2605L + LRA/ERM)** and **electrical power profiling (INA219)** are specified as modular **optional I²C extensions** on the same bus.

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
        BUZZ["Passive Piezo Buzzer\n(GPIO 25 — LEDC Hardware PWM)"]
        RGB["4-Pin Common-Cathode RGB LED\n(GPIO 26/27/33 + 3x 220 Ohm)"]
        BTN["Driver Acknowledge / Alarm-Stop Button\n(GPIO 14 — INPUT_PULLUP ISR)"]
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
    BTN -->|"Falling-Edge ISR (40 ms Debounce)"| TIMER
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
| **1** | **Safety Co-Processor** | ESP32-WROOM-32 DevKit | USB-UART (`UART0`) | USB Serial (115200 baud, 8-N-1) | Binary packet parsing, real-time alert FSM, 500 ms hardware watchdog supervision, LEDC PWM generation, and bidirectional heartbeat/ACK. |
| **2** | **In-Cabin Mini-HUD** | 0.96" Monochrome SSD1306 OLED (128×64) | I²C Bus | `0x3C` (`SDA=GPIO 21`, `SCL=GPIO 22`) | Line-of-sight peripheral dashboard displaying live alert state, PERCLOS bar gauge, gaze zone badge, link FPS, and fault/ACK messages. |
| **3** | **Graded Acoustic Alarm** | Passive Piezo Buzzer *(3.3 V module or 5 V piezo + 2N2222/BC547 NPN driver)* | Hardware Timer PWM | `GPIO 25` (`LEDC Ch 0`) | Generates distinct frequencies and sweeping sirens per alert severity (`ATTENTION`, `WARNING`, `CRITICAL`, `FAULT`, `ACK`) with zero OS audio latency. |
| **4** | **Peripheral Status Light** | 4-Pin Common-Cathode RGB LED + 3× 220 Ω resistors | Hardware Timer PWM | `R=GPIO 26`, `G=GPIO 27`, `B=GPIO 33` (`LEDC Ch 1–3`) | Glance-free peripheral visual indicator mapping every vigilance, calibration, acknowledgement, and watchdog fault state to a distinct color and blink cadence. |
| **5** | **Driver Acknowledge / Alarm-Stop Button** | Momentary Tactile Push Button | Digital GPIO (Interrupt) | `GPIO 14` (`INPUT_PULLUP` to `GND`) | Closes the control loop: silences the **current** alarm episode on press, measures driver reaction time ($t_{\text{reaction}}$ in ms), and sends an ACK frame back to the host. |

### 2.2 Optional Hardware Extensions (Plug-In I²C Modules)

| # | Component | Model / IC | Bus / Interface | Hardware Address / Pin | Optional Role in DriveGuard |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **6** | **Haptic Controller & Motor** *(Optional)* | Texas Instruments DRV2605L + LRA Coin (or 10 mm ERM Disc) | I²C Bus | `0x5A` (shared `GPIO 21/22`) | Somatosensory steering-wheel/seat-pad vibration pulses for noisy cabin environments; auto-detected at boot via I²C probe. |
| **7** | **Energy Profiler** *(Optional)* | Texas Instruments INA219 | I²C Bus | `0x40` (shared `GPIO 21/22`) | High-side current and voltage sensing ($0.1\ \Omega$ shunt) for empirical thesis power-draw curves across vigilance states; auto-detected at boot. |

---

## 3. Detailed Component Implementation

### 3.1 ESP32 Real-Time Safety Co-Processor
* **Independent Execution Environment:** Runs FreeRTOS / bare-metal firmware decoupled from the host PC's operating system.
* **Non-Blocking Interrupt Architecture:**
  * **UART Reception:** Ring-buffered byte ingestion over USB-UART (`115200 baud, 8-N-1`) to prevent frame drops during telemetry streaming.
  * **Hardware Watchdog Supervisor (WDT):** A 500 ms timer resets on every valid Host → MCU telemetry packet. If the host freezes, crashes, or stops transmitting for > 500 ms, the MCU transitions to `SYSTEM_FAULT` (distinct fault tone, magenta/red RGB alert, and OLED `"HOST LINK LOST"` banner).
* **Firmware Task Breakdown:**
  * `Task_TelemetryIO` (High Priority): Validates incoming XOR checksums, unpacks Host → MCU frames, and transmits periodic (250 ms) + event-driven MCU → Host heartbeat/ACK frames.
  * `Task_SafetyFSM` (High Priority): Manages alert state transitions, acknowledge-button silencing, and 3.0 s unacknowledged escalation.
  * `Task_Actuation` (Medium Priority): Drives `LEDC` PWM channels for the passive buzzer and RGB LED (plus optional I²C DRV2605L waveforms if detected).
  * `Task_OLED_Refresh` (Low Priority, ~15–20 Hz): Renders the SSD1306 display buffer (plus optional INA219 readout if detected) without blocking actuator response time.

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

### 3.3 4-Pin Common-Cathode RGB Status LED
* **Ergonomic Purpose:** Provides zero-cognitive-load peripheral visual status without requiring the driver to read small OLED text.
* **Wiring:** Common cathode (`-`) connected directly to `GND`; Red (`GPIO 26`), Green (`GPIO 27`), and Blue (`GPIO 33`) anodes each connected through an individual **220 Ω current-limiting resistor** (~5–7 mA per channel at 3.3 V, well within ESP32 GPIO limits).
* **State-to-Color Mapping:**

| System State | RGB Color & Pattern | Operational Meaning |
| :--- | :--- | :--- |
| `NORMAL` | **Solid Green** | Monitoring active, driver attentive, host link healthy |
| `CALIBRATING` / `STANDBY` | **Breathing Blue** | Connected to host; calibrating or awaiting valid PDBP profile |
| `DEGRADED` *(poor light / face lost)* | **Slow-Blink Cyan** | Vision sensor degraded (`INSUFFICIENT_DATA`) |
| `ATTENTION` | **Slow-Blink Amber (R+G)** | Early fatigue cue (closure ≥ 0.5 s, single yawn) |
| `WARNING` | **Fast-Blink Red** | Elevated fatigue (PERCLOS, prolonged blinks, persistent distraction) |
| `CRITICAL` | **Rapid Red Strobe** | Urgent hazard (microsleep ≥ 1.5 s, nodding microsleep) |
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
* **Hardware:** Momentary tactile switch wired between `GPIO 14` (`INPUT_PULLUP`) and `GND`, triggering a falling-edge interrupt with 40 ms debounce.
* **Closed-Loop Control & Safety Rules:**
  1. **Reaction-Time Chronometry ($t_{\text{reaction}}$):** The millisecond `WARNING` or `CRITICAL` begins, the MCU latches a microsecond timer (`esp_timer_get_time()`).
  2. **Immediate Alarm Stoppage (Episode-Scoped):** Pressing the button immediately silences the passive buzzer (and optional haptics), flashes the RGB LED white for 150 ms, computes $t_{\text{reaction}}$ (ms), and transmits an immediate **MCU → Host ACK frame** (`0xBB ... 0x55`) so the Python backend logs the acknowledgement, triggers `AlertStateManager.force_recovery()` where safe, and silences laptop audio.
  3. **No Permanent Mute (Safety Floor):** The button silences **only the active alarm episode** (with a brief 2.0 s re-arm grace window). It **never** disables monitoring or permanently mutes future alarms. If the host still reports an active hazard (e.g., eyes still closed or driver nods off again), the alarm automatically re-triggers.
  4. **Unacknowledged Escalation (> 3.0 s):** If a `WARNING` or `CRITICAL` alert is **not** acknowledged within **3.0 seconds**, the MCU sets the `ESCALATED_UNACK` flag, switches the buzzer to maximum-urgency siren cadence with continuous red strobe, and reports the escalation back to the host.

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

1. **Magic (`0xAA`, 1 byte):** Host-to-MCU frame start delimiter.
2. **Alert State (`uint8`, 1 byte)** — aligned with DriveGuard's `AlertStateManager` & operational states:
   * `0x00`: `NORMAL` (monitoring active, attentive)
   * `0x01`: `ATTENTION` (early cue: extended closure ≥ 0.5 s, yawn)
   * `0x02`: `WARNING` (elevated PERCLOS, prolonged blinks, persistent distraction)
   * `0x03`: `CRITICAL` (microsleep ≥ 1.5 s, nodding microsleep)
   * `0x04`: `CALIBRATING` / `STANDBY` (uncalibrated or calibration in progress)
   * `0x05`: `DEGRADED` (`INSUFFICIENT_DATA`: poor lighting, blur, or face lost)
3. **PERCLOS (`uint8`, 1 byte):** Rolling 60 s P80 PERCLOS percentage (`0..100`; `255` = unobserved/unreliable).
4. **Gaze Zone (`uint8`, 1 byte):** `0x00` `CENTER` | `0x01` `LEFT_MIRROR` | `0x02` `RIGHT_MIRROR` | `0x03` `DASHBOARD` | `0x04` `OUT_OF_BOUNDS` / `UNKNOWN`.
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
3. **ReactionTime_ms (`uint16` big-endian, 2 bytes):** Measured driver reaction time in milliseconds (`0..65535`; `0` when no new ACK).
4. **MCU Alert State (`uint8`, 1 byte):** Current state active on the MCU FSM (`0x00`..`0x05`, `0xFF` = `SYSTEM_FAULT`).
5. **Heartbeat Sequence (`uint8`, 1 byte):** Rolling MCU counter (`0..255`).
6. **Checksum (`uint8`, 1 byte):** XOR of bytes 1 through 5.
7. **Footer (`0x55`, 1 byte):** Frame termination delimiter.

### 4.3 Bidirectional Fail-Safe & Disconnect Contract

| Failure Scenario | Required System Behaviour |
| :--- | :--- |
| **Host laptop freezes / AI loop stalls > 500 ms** | ESP32 watchdog expires → enters `SYSTEM_FAULT` → alternating magenta/red RGB LED, slow 1.0 kHz diagnostic beep, OLED displays `"HOST LINK LOST"`. Automatically recovers once valid host heartbeats resume. |
| **USB cable unplugged / ESP32 loses power** | Python `esp32_controller.py` catches `SerialException` inside its dedicated background thread without blocking or crashing the vision loop. **Laptop audio warnings remain active**, HUD & dashboard show `"HARDWARE OFFLINE"`, and a background reconnect watchdog retries every 2.0 s. |
| **Corrupted UART bytes / framing glitch** | Frames failing `Magic`, `Footer`, or `XOR Checksum` are silently discarded and counted; state holds safely until next valid frame or watchdog timeout. |
| **Driver does not acknowledge alarm (> 3.0 s)** | ESP32 escalates to maximum siren + rapid red strobe and sets `ESCALATED_UNACK` in the MCU → Host packet so the host logs an unacknowledged emergency event. |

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
                    | [GPIO 25] -------|---|---|---|---|---> Passive Piezo Buzzer [+] (via 3-pin module
                    |                  |   |   |   |         or NPN 2N2222 driver on 5V rail) -> GND
                    |                  |   |   |   |            |
                    | [GPIO 26] ---[220R]--|---|---|-------> [R] |
                    | [GPIO 27] ---[220R]--|---|---|-------> [G] | 4-Pin Common-Cathode RGB LED
                    | [GPIO 33] ---[220R]--|---|---|-------> [B] | [Cathode -] -> GND
                    |                  |   |   |   |            |
                    | [GPIO 14] -------|---|---|---|---|---> Tactile Ack/Stop Button -> GND
                    |  (INPUT_PULLUP)  |   |   |   |         (Falling-Edge ISR, 40 ms debounce)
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
