// DriveGuard part test 5: false alarm button, blue light and white light.
//
// Library: none
// Wiring:  button     -> GPIO 26, diagonally opposite leg -> GND
//          blue LED   -> GPIO 18 -> resistor -> long leg, short leg -> GND
//          white LED  -> GPIO 19 -> resistor -> long leg, short leg -> GND
//
// Expected: the blue light blinks once a second, and the white light is on
// while the button is held. If a light never comes on, turn that LED around.

const uint8_t BUTTON_PIN = 26;
const uint8_t BLUE_PIN = 18;
const uint8_t WHITE_PIN = 19;

void setup() {
  Serial.begin(115200);
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  pinMode(BLUE_PIN, OUTPUT);
  pinMode(WHITE_PIN, OUTPUT);
}

void loop() {
  static bool wasDown = false;
  const bool isDown = digitalRead(BUTTON_PIN) == LOW;

  digitalWrite(BLUE_PIN, millis() % 1000 < 500 ? HIGH : LOW);
  digitalWrite(WHITE_PIN, isDown ? HIGH : LOW);

  if (isDown != wasDown) {
    Serial.println(isDown ? "PRESSED" : "RELEASED");
    wasDown = isDown;
  }
  delay(20);
}
