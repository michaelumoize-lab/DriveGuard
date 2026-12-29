// DriveGuard wiring test: every part at once.
//
// Libraries: Adafruit NeoPixel, Adafruit SSD1306, Adafruit GFX
// Serial Monitor: 115200 baud
//
// At start: white light, blue light, then the RGB light shows red, green, blue.
// Then:     button 1 turns on the white light
//           button 2 turns on the blue light
//           button 3 turns the RGB light purple
// The screen shows which buttons are pressed.

#include <Adafruit_GFX.h>
#include <Adafruit_NeoPixel.h>
#include <Adafruit_SSD1306.h>
#include <Wire.h>

const uint8_t BUTTON_PINS[] = {25, 26, 27};  // awake, false alarm, calibrate
const uint8_t WHITE_PIN = 19;                // beside button 1
const uint8_t BLUE_PIN = 18;
const uint8_t RGB_PIN = 13;
const uint8_t SDA_PIN = 21;
const uint8_t SCL_PIN = 22;

Adafruit_NeoPixel rgb(1, RGB_PIN, NEO_GRB + NEO_KHZ800);
Adafruit_SSD1306 display(128, 64, &Wire, -1);
bool screenFound = false;

void showRgb(uint8_t red, uint8_t green, uint8_t blue) {
  rgb.setPixelColor(0, rgb.Color(red, green, blue));
  rgb.show();
}

bool isPressed(int index) { return digitalRead(BUTTON_PINS[index]) == LOW; }

void startScreen() {
  Wire.begin(SDA_PIN, SCL_PIN);
  const uint8_t addresses[] = {0x3C, 0x3D};
  for (uint8_t address : addresses) {
    Wire.beginTransmission(address);
    if (Wire.endTransmission() == 0) {
      screenFound = display.begin(SSD1306_SWITCHCAPVCC, address);
      Serial.printf("OLED found at 0x%02X\n", address);
      return;
    }
  }
  Serial.println("OLED NOT FOUND: check VDD, GND, SDA (21) and SCK (22)");
}

void testLights() {
  Serial.println("White light on (pin 19)");
  digitalWrite(WHITE_PIN, HIGH);
  delay(1000);
  digitalWrite(WHITE_PIN, LOW);

  Serial.println("Blue light on (pin 18)");
  digitalWrite(BLUE_PIN, HIGH);
  delay(1000);
  digitalWrite(BLUE_PIN, LOW);

  Serial.println("RGB light: red, green, blue (pin 13)");
  showRgb(60, 0, 0);
  delay(1000);
  showRgb(0, 60, 0);
  delay(1000);
  showRgb(0, 0, 60);
  delay(1000);
  showRgb(0, 0, 0);
}

void drawScreen(const bool *pressed) {
  if (!screenFound) {
    return;
  }
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.print("DriveGuard wiring");
  for (int i = 0; i < 3; i++) {
    display.setCursor(0, 18 + i * 16);
    display.printf("Button %d: %s", i + 1, pressed[i] ? "PRESSED" : "-");
  }
  display.display();
}

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("\nDriveGuard wiring test");

  for (uint8_t pin : BUTTON_PINS) {
    pinMode(pin, INPUT_PULLUP);
  }
  pinMode(WHITE_PIN, OUTPUT);
  pinMode(BLUE_PIN, OUTPUT);
  rgb.begin();
  showRgb(0, 0, 0);

  startScreen();
  testLights();

  for (int i = 0; i < 3; i++) {
    if (isPressed(i)) {
      Serial.printf("Button %d reads PRESSED without a touch: turn it 90 degrees\n", i + 1);
    }
  }
  Serial.println("Now press each button.");
}

void loop() {
  static bool before[3] = {false, false, false};
  bool pressed[3];

  for (int i = 0; i < 3; i++) {
    pressed[i] = isPressed(i);
    if (pressed[i] != before[i]) {
      Serial.printf("Button %d %s\n", i + 1, pressed[i] ? "PRESSED" : "released");
      before[i] = pressed[i];
    }
  }

  digitalWrite(WHITE_PIN, pressed[0] ? HIGH : LOW);
  digitalWrite(BLUE_PIN, pressed[1] ? HIGH : LOW);
  showRgb(pressed[2] ? 60 : 0, 0, pressed[2] ? 60 : 0);
  drawScreen(pressed);
  delay(30);
}
