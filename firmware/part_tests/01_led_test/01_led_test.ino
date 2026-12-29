// DriveGuard part test 1: WS2812 RGB light.
//
// Library: Adafruit NeoPixel
// Wiring:  5V -> VIN (or 5V), GND -> GND, DI -> GPIO 13
//
// Expected: red, green, blue, white, off, one second each, repeating.
// If red and green are swapped, change NEO_GRB to NEO_RGB below.

#include <Adafruit_NeoPixel.h>

const uint8_t LED_PIN = 13;
const uint8_t LED_COUNT = 1;
const uint8_t BRIGHTNESS = 40;  // 0-255; low keeps the current small

Adafruit_NeoPixel led(LED_COUNT, LED_PIN, NEO_GRB + NEO_KHZ800);

void showColour(const char *name, uint8_t red, uint8_t green, uint8_t blue) {
  Serial.println(name);
  led.setPixelColor(0, led.Color(red, green, blue));
  led.show();
  delay(1000);
}

void setup() {
  Serial.begin(115200);
  led.begin();
  led.setBrightness(BRIGHTNESS);
  led.show();
}

void loop() {
  showColour("RED", 255, 0, 0);
  showColour("GREEN", 0, 255, 0);
  showColour("BLUE", 0, 0, 255);
  showColour("WHITE", 255, 255, 255);
  showColour("OFF", 0, 0, 0);
}
