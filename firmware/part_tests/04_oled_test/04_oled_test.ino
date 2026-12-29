// DriveGuard part test 4: OLED display.
//
// Libraries: Adafruit SSD1306, Adafruit GFX
// Wiring:    VCC -> 3V3, GND -> GND, SDA -> GPIO 21, SCL -> GPIO 22
//
// Expected: a DriveGuard title, a test number and a bar that fills up.
// The number is made up for the test; it is not a real PERCLOS reading.

#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <Wire.h>

const uint8_t SDA_PIN = 21;
const uint8_t SCL_PIN = 22;
const uint8_t OLED_ADDRESS = 0x3C;  // use the address found by part test 3
const int SCREEN_WIDTH = 128;
const int SCREEN_HEIGHT = 64;

Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);

int percent = 0;

void setup() {
  Serial.begin(115200);
  Wire.begin(SDA_PIN, SCL_PIN);

  if (!display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDRESS)) {
    // begin() reports a memory failure only, not a missing screen.
    Serial.println("Not enough memory for the display.");
    while (true) {
      delay(1000);
    }
  }
  Serial.println("Display started. Look at the screen.");
}

void loop() {
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);

  display.setTextSize(2);
  display.setCursor(0, 0);
  display.print("DriveGuard");

  display.setTextSize(1);
  display.setCursor(0, 26);
  display.printf("Screen test: %d%%", percent);

  display.drawRect(0, 44, SCREEN_WIDTH, 14, SSD1306_WHITE);
  display.fillRect(2, 46, (SCREEN_WIDTH - 4) * percent / 100, 10, SSD1306_WHITE);
  display.display();

  percent = (percent + 5) % 105;
  delay(200);
}
