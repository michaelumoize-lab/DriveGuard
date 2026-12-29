// DriveGuard part test 2: "I'm awake" button.
//
// Library: none
// Wiring:  one leg -> GPIO 25, diagonally opposite leg -> GND (no resistor)
//
// Expected: one PRESSED line per press and one RELEASED line per release.
// If it prints PRESSED without being touched, turn the button by 90 degrees.

const uint8_t BUTTON_PIN = 25;
const unsigned long DEBOUNCE_MS = 40;

int lastReading = HIGH;
int stableState = HIGH;  // the internal pull-up makes "not pressed" HIGH
unsigned long lastChangeMs = 0;
unsigned long pressedAtMs = 0;
unsigned int pressCount = 0;

void setup() {
  Serial.begin(115200);
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  Serial.println("Press the button.");
}

void loop() {
  const int reading = digitalRead(BUTTON_PIN);
  const unsigned long now = millis();

  if (reading != lastReading) {
    lastReading = reading;
    lastChangeMs = now;
  }

  // Accept a change only after the contacts have stopped bouncing.
  if (reading != stableState && now - lastChangeMs >= DEBOUNCE_MS) {
    stableState = reading;
    if (stableState == LOW) {
      pressCount++;
      pressedAtMs = now;
      Serial.printf("PRESSED  (press number %u)\n", pressCount);
    } else {
      Serial.printf("RELEASED (held for %lu ms)\n", now - pressedAtMs);
    }
  }
}
