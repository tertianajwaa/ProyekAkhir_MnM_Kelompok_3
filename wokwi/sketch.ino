// Simulasi Wokwi SIGNA (ESP32-S3)

#include <Wire.h>
#include <math.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

// pin sensor dan periferal
const uint8_t PIN_LDR[5]   = {1, 2, 3, 4, 5};
const uint8_t PIN_TOUCH[5] = {8, 9, 10, 11, 12};
const uint8_t PIN_SDA      = 6;
const uint8_t PIN_SCL      = 7;
const uint8_t PIN_AUDIO    = 13;

const uint8_t MPU_ADDR  = 0x68;
const uint8_t OLED_ADDR = 0x3C;

Adafruit_SSD1306 display(128, 64, &Wire, -1);
bool oledOk = false;
bool mpuOk  = false;

unsigned long lastSendMs = 0;
unsigned long lastOledMs = 0;

// inisialisasi mpu
bool initMPU() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);
  Wire.write(0x00);
  if (Wire.endTransmission() != 0) return false;
  return true;
}

// baca accel dan gyro
bool readMPU(float &roll, float &pitch, float &gyroMag) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU_ADDR, (uint8_t)14) != 14) return false;

  int16_t ax = (Wire.read() << 8) | Wire.read();
  int16_t ay = (Wire.read() << 8) | Wire.read();
  int16_t az = (Wire.read() << 8) | Wire.read();
  Wire.read(); Wire.read();
  int16_t gx = (Wire.read() << 8) | Wire.read();
  int16_t gy = (Wire.read() << 8) | Wire.read();
  int16_t gz = (Wire.read() << 8) | Wire.read();

  float fax = ax / 16384.0f;
  float fay = ay / 16384.0f;
  float faz = az / 16384.0f;
  roll  = atan2f(fay, faz) * 57.2958f;
  pitch = atan2f(-fax, sqrtf(fay * fay + faz * faz)) * 57.2958f;

  float fgx = gx / 131.0f;
  float fgy = gy / 131.0f;
  float fgz = gz / 131.0f;
  gyroMag = sqrtf(fgx * fgx + fgy * fgy + fgz * fgz);
  return true;
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);

  for (int i = 0; i < 5; i++) {
    pinMode(PIN_LDR[i], INPUT);
    pinMode(PIN_TOUCH[i], INPUT_PULLUP);
  }
  pinMode(PIN_AUDIO, OUTPUT);

  Wire.begin(PIN_SDA, PIN_SCL, 100000);
  mpuOk  = initMPU();
  oledOk = display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);

  if (oledOk) {
    display.clearDisplay();
    display.setTextColor(SSD1306_WHITE);
    display.setTextSize(1);
    display.setCursor(0, 0);
    display.println("SIGNA BISINDO WOKWI");
    display.println("-------------------");
    display.print("IMU 0x68 : "); display.println(mpuOk ? "OK" : "ERR");
    display.println("OLED 0x3C: OK");
    display.println("5x LDR + 5x Touch");
    display.display();
    delay(800);
  }
}

void loop() {
  unsigned long now = millis();
  if (now - lastSendMs < 100) return;
  lastSendMs = now;

  int ldr[5];
  int touch[5];
  bool anyTouch = false;
  for (int i = 0; i < 5; i++) {
    ldr[i] = analogRead(PIN_LDR[i]);
    touch[i] = (digitalRead(PIN_TOUCH[i]) == LOW) ? 1 : 0;
    if (touch[i]) anyTouch = true;
  }

  if (anyTouch) {
    tone(PIN_AUDIO, 1200, 40);
  }

  float roll = 0, pitch = 0, gerak = 0;
  if (mpuOk) readMPU(roll, pitch, gerak);

  // kirim data json ke serial
  Serial.print("{\"l\":[");
  for (int i = 0; i < 5; i++) {
    Serial.print(ldr[i]);
    if (i < 4) Serial.print(",");
  }
  Serial.print("],\"t\":[");
  for (int i = 0; i < 5; i++) {
    Serial.print(touch[i]);
    if (i < 4) Serial.print(",");
  }
  Serial.print("],\"r\":"); Serial.print(roll, 1);
  Serial.print(",\"p\":");   Serial.print(pitch, 1);
  Serial.print(",\"g\":");   Serial.print(gerak, 1);
  Serial.print(",\"m\":");   Serial.print(mpuOk ? 1 : 0);
  Serial.println("}");

  if (oledOk && (now - lastOledMs >= 150)) {
    lastOledMs = now;
    display.clearDisplay();
    display.setTextSize(1);
    display.setCursor(0, 0);
    display.print("SIGNA  R:");
    display.print((int)roll);
    display.print(" P:");
    display.print((int)pitch);

    const char *lbl[5] = {"J", "T", "G", "M", "K"};
    for (int i = 0; i < 5; i++) {
      int y = 13 + i * 10;
      int pct = map(ldr[i], 0, 4095, 0, 100);
      int barW = map(pct, 0, 100, 0, 74);
      display.setCursor(0, y);
      display.print(lbl[i]);
      display.print(":");
      display.drawRect(14, y, 76, 7, SSD1306_WHITE);
      display.fillRect(15, y + 1, barW, 5, SSD1306_WHITE);
      display.setCursor(94, y);
      if (touch[i]) {
        display.print("TCH!");
      } else {
        display.print(pct);
        display.print("%");
      }
    }
    display.display();
  }
}
