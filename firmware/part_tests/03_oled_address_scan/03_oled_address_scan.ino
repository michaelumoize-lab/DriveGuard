// DriveGuard part test 3: find the OLED's I2C address.
//
// Library: none (Wire comes with the ESP32 boards package)
// Wiring:  VCC -> 3V3, GND -> GND, SDA -> GPIO 21, SCL -> GPIO 22
//
// Expected: "Found a device at 0x3C" (sometimes 0x3D).
// If nothing is found, check that SDA and SCL are not swapped.

#include <Wire.h>

const uint8_t SDA_PIN = 21;
const uint8_t SCL_PIN = 22;

void setup() {
  Serial.begin(115200);
  Wire.begin(SDA_PIN, SCL_PIN);
}

void loop() {
  int found = 0;
  Serial.println("Scanning...");

  for (uint8_t address = 0x08; address <= 0x77; address++) {
    Wire.beginTransmission(address);
    if (Wire.endTransmission() == 0) {
      Serial.printf("Found a device at 0x%02X\n", address);
      found++;
    }
  }

  if (found == 0) {
    Serial.println("Nothing found. Check the four OLED wires.");
  }
  delay(3000);
}
