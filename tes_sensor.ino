// Tes sensor LDR, MPU6500, dan OLED (ESP32-S3 Mini)
// Baud: 115200, perintah serial: m, p, g, s, j, r

#include <Wire.h>
#include <math.h>

#define PAKAI_OLED 1
#if PAKAI_OLED
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
Adafruit_SSD1306 layar(128, 64, &Wire, -1, 100000UL, 100000UL);
#endif

// pin sensor
const uint8_t JUMLAH_JARI = 5;
const uint8_t PIN_JARI[JUMLAH_JARI]  = {1, 2, 3, 4, 5};
const char*   NAMA_JARI[JUMLAH_JARI] = {"Jempol", "Telunjuk", "Tengah", "Manis", "Kelingking"};
uint8_t pinSdaAktif = 6;
uint8_t pinSclAktif = 7;

enum Mode { MONITOR, PLOT_JARI, PLOT_MPU };
Mode mode = MONITOR;

bool    mpuAda  = false;
uint8_t mpuAddr = 0x68;
uint8_t mpuWho  = 0;
bool    oledAda = false;
uint8_t oledAddr = 0x3C;
int nilaiMin[JUMLAH_JARI], nilaiMax[JUMLAH_JARI];

// baca ldr
int bacaLDR(uint8_t pin) {
  long total = 0;
  for (uint8_t i = 0; i < 16; i++) { total += analogRead(pin); delayMicroseconds(100); }
  return total / 16;
}

void resetMinMax() {
  for (uint8_t i = 0; i < JUMLAH_JARI; i++) { nilaiMin[i] = 4095; nilaiMax[i] = 0; }
}

const char* statusLDR(int v) {
  if (v < 30)   return "CEK! ~0V";
  if (v > 4060) return "CEK! ~3.3V";
  return "ok";
}

// scan i2c
uint8_t scanPadaPin(uint8_t sda, uint8_t scl, bool cetak) {
  Wire.end();
  delay(10);
  Wire.begin(sda, scl);
  Wire.setClock(100000);
  delay(20);

  if (cetak) Serial.printf("Scan I2C (SDA=GPIO %d, SCL=GPIO %d, 100 kHz)...\n", sda, scl);
  uint8_t ketemu = 0;
  for (uint8_t a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) {
      ketemu++;
      if (cetak) {
        const char *ket = "";
        if (a == 0x68 || a == 0x69) ket = "  <- MPU6500";
        else if (a == 0x3C || a == 0x3D) ket = "  <- OLED SSD1306";
        Serial.printf("  [OK] Perangkat ditemukan di 0x%02X%s\n", a, ket);
      }
    }
  }
  return ketemu;
}

void diagnosaI2C() {
  // cek kondisi awal jalur i2c
  Wire.end();
  pinMode(6, INPUT_PULLUP);
  pinMode(7, INPUT_PULLUP);
  delay(5);
  int v6 = digitalRead(6);
  int v7 = digitalRead(7);
  Serial.printf("Cek jalur awal: GPIO 6=%s, GPIO 7=%s (normalnya keduanya HIGH)\n",
                v6 ? "HIGH" : "LOW!", v7 ? "HIGH" : "LOW!");
  if (!v6 || !v7) {
    Serial.println("  [PERINGATAN] Ada pin I2C yang ketarik ke LOW/GND!");
    Serial.println("  -> Cek apakah ada modul belum dapat VCC 3V3, kabel korslet ke GND, atau pin VCC/GND terbalik.");
  }

  pinSdaAktif = 6; pinSclAktif = 7;
  uint8_t n = scanPadaPin(6, 7, true);
  if (n > 0) return;

  // cek jika sda dan scl terbalik
  Serial.println("  Tidak ada di SDA=6, SCL=7. Mencoba cek apakah SDA & SCL terbalik (7 & 6)...");
  uint8_t nSwap = scanPadaPin(7, 6, true);
  if (nSwap > 0) {
    pinSdaAktif = 7; pinSclAktif = 6;
    Serial.println("  [KETEMU!] Kabel SDA dan SCL kamu TERBALIK! (Sekarang memakai SDA=7, SCL=6 sementara).");
    return;
  }

  Wire.end();
  Wire.begin(6, 7);
  Wire.setClock(100000);
  Serial.println("  [KOSONG] Tidak ada perangkat I2C yang merespons sama sekali.");
  Serial.println("  Checklist cepat:");
  Serial.println("   1. Cek VCC (3V3) dan GND benar-benar nyambung ke OLED & MPU6500 (cek rel breadboard tidak terputus).");
  Serial.println("   2. Di modul MPU6500: apakah ada pin NCS/CS? Harus ke 3V3 agar masuk mode I2C.");
  Serial.println("   3. Jika modul MPU6500 punya regulator 3.3V di VCC (GY-6500), coba cek tegangan 3V3 atau pin 5V jika tertulis VCC=5V.");
  Serial.println("   4. Pastikan pin di board ESP32-S3 Mini benar-benar GPIO 6 (SDA) dan GPIO 7 (SCL).");
}

// mpu6500
uint8_t mpuBacaReg(uint8_t addr, uint8_t reg) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return 0xFF;
  if (Wire.requestFrom(addr, (uint8_t)1) != 1) return 0xFF;
  return Wire.read();
}

void mpuTulis(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(mpuAddr);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

bool mpuInit() {
  uint8_t kandidat[2] = {0x68, 0x69};
  bool ketemu = false;
  for (uint8_t i = 0; i < 2; i++) {
    Wire.beginTransmission(kandidat[i]);
    if (Wire.endTransmission() == 0) {
      mpuAddr = kandidat[i];
      ketemu = true;
      break;
    }
  }
  if (!ketemu) return false;

  mpuWho = mpuBacaReg(mpuAddr, 0x75);
  const char *jenis = (mpuWho == 0x70) ? "(MPU6500 asli)"
                    : (mpuWho == 0x71) ? "(MPU9250)"
                    : (mpuWho == 0x68) ? "(MPU6050)"
                    : "(chip lain/klon)";
  Serial.printf("MPU di 0x%02X, WHO_AM_I = 0x%02X %s\n", mpuAddr, mpuWho, jenis);
  if (mpuWho == 0x00 || mpuWho == 0xFF) return false;

  // konfigurasi register mpu
  mpuTulis(0x6B, 0x80);
  delay(100);
  mpuTulis(0x6B, 0x01);
  delay(20);
  mpuTulis(0x6C, 0x00);
  mpuTulis(0x19, 0x04);
  mpuTulis(0x1A, 0x03);
  mpuTulis(0x1B, 0x00);
  mpuTulis(0x1C, 0x00);
  mpuTulis(0x1D, 0x03);
  return true;
}

bool mpuBaca(float &ax, float &ay, float &az, float &gx, float &gy, float &gz, float &suhu) {
  Wire.beginTransmission(mpuAddr);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(mpuAddr, (uint8_t)14) != 14) return false;
  int16_t r[7];
  for (uint8_t i = 0; i < 7; i++) {
    uint8_t hi = Wire.read();
    uint8_t lo = Wire.read();
    r[i] = (int16_t)((hi << 8) | lo);
  }
  ax = r[0] / 16384.0f; ay = r[1] / 16384.0f; az = r[2] / 16384.0f;
  suhu = (mpuWho == 0x68) ? (r[3] / 340.0f + 36.53f) : (r[3] / 333.87f + 21.0f);
  gx = r[4] / 131.0f;   gy = r[5] / 131.0f;   gz = r[6] / 131.0f;
  return true;
}

// oled
#if PAKAI_OLED
void oledInit() {
  oledAda = false;
  uint8_t kandidat[2] = {0x3C, 0x3D};
  for (uint8_t i = 0; i < 2; i++) {
    Wire.beginTransmission(kandidat[i]);
    if (Wire.endTransmission() == 0) {
      oledAddr = kandidat[i];
      oledAda = layar.begin(SSD1306_SWITCHCAPVCC, oledAddr, true, false);
      break;
    }
  }
  if (oledAda) {
    Serial.printf("OLED SSD1306 OK di alamat 0x%02X.\n", oledAddr);
    layar.clearDisplay();
    layar.setTextColor(SSD1306_WHITE);
    layar.setTextSize(2);
    layar.setCursor(10, 6);
    layar.print("SIGNA S3");
    layar.setTextSize(1);
    layar.setCursor(10, 32);
    layar.print("TES SENSOR AKTIF");
    layar.display();
  } else {
    Serial.println("OLED SSD1306 TIDAK terdeteksi di 0x3C / 0x3D.");
  }
}

void oledUpdate(const int ldr[5], bool mpuOk, float roll, float pitch) {
  if (!oledAda) return;
  layar.clearDisplay();
  layar.setTextColor(SSD1306_WHITE);
  layar.setTextSize(1);
  layar.setCursor(0, 0);
  layar.printf("TES S3  MPU:%s", mpuOk ? "OK" : "TIDAK");
  layar.drawFastHLine(0, 9, 128, SSD1306_WHITE);
  layar.setCursor(0, 14);
  if (mpuOk) layar.printf("R:%5.1f  P:%5.1f", roll, pitch);
  else       layar.print("MPU tidak terbaca");
  layar.setCursor(0, 28);
  layar.printf("1:%4d 2:%4d 3:%4d", ldr[0], ldr[1], ldr[2]);
  layar.setCursor(0, 40);
  layar.printf("4:%4d 5:%4d", ldr[3], ldr[4]);
  layar.setCursor(0, 54);
  layar.printf("SDA:%d SCL:%d 0x%02X", pinSdaAktif, pinSclAktif, mpuAddr);
  layar.display();
}
#endif

// perintah serial
void prosesSerial() {
  while (Serial.available()) {
    char c = tolower(Serial.read());
    switch (c) {
      case 'm': mode = MONITOR;   Serial.println("\nMode: MONITOR"); break;
      case 'p': mode = PLOT_JARI; break;
      case 'g': mode = PLOT_MPU;  break;
      case 's':
        diagnosaI2C();
        mpuAda = mpuInit();
#if PAKAI_OLED
        oledInit();
#endif
        break;
      case 'r': resetMinMax(); Serial.println("MIN/MAX direset."); break;
      case 'j':
        Serial.println("\nMIN/MAX sejak reset (tekuk-luruskan tiap jari beberapa kali dulu):");
        for (uint8_t i = 0; i < JUMLAH_JARI; i++)
          Serial.printf("  %-10s GPIO%-2d min=%4d  max=%4d  selisih=%4d %s\n",
                        NAMA_JARI[i], PIN_JARI[i], nilaiMin[i], nilaiMax[i],
                        nilaiMax[i] - nilaiMin[i],
                        (nilaiMax[i] - nilaiMin[i]) >= 300 ? "BAGUS" :
                        (nilaiMax[i] - nilaiMin[i]) >= 150 ? "cukup" : "KURANG PEKA");
        delay(3000);
        break;
    }
  }
}

// setup dan loop
void setup() {
  Serial.begin(115200);
  unsigned long tSer = millis();
  while (!Serial && millis() - tSer < 2500) delay(10);

  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);
  for (uint8_t i = 0; i < JUMLAH_JARI; i++) pinMode(PIN_JARI[i], INPUT);

  Serial.println("\n===== TES SENSOR LDR (GPIO 1-5) + MPU6500 + OLED (SDA=6, SCL=7) =====");
  diagnosaI2C();
  mpuAda = mpuInit();
  Serial.println(mpuAda ? "MPU6500 OK." : "MPU6500 TIDAK terdeteksi.");
#if PAKAI_OLED
  oledInit();
#endif
  resetMinMax();
  Serial.println("Perintah: m=monitor  p=plot jari  g=plot MPU  s=scan I2C  j=min/max  r=reset\n");
  delay(1200);
}

void loop() {
  prosesSerial();

  int ldr[JUMLAH_JARI];
  for (uint8_t i = 0; i < JUMLAH_JARI; i++) {
    ldr[i] = bacaLDR(PIN_JARI[i]);
    nilaiMin[i] = min(nilaiMin[i], ldr[i]);
    nilaiMax[i] = max(nilaiMax[i], ldr[i]);
  }

  float ax = 0, ay = 0, az = 0, gx = 0, gy = 0, gz = 0, suhu = 0, roll = 0, pitch = 0;
  bool mpuOk = mpuAda && mpuBaca(ax, ay, az, gx, gy, gz, suhu);
  if (mpuOk) {
    roll  = atan2(ay, az) * RAD_TO_DEG;
    pitch = atan2(-ax, sqrt(ay * ay + az * az)) * RAD_TO_DEG;
  }

#if PAKAI_OLED
  oledUpdate(ldr, mpuOk, roll, pitch);
#endif

  if (mode == PLOT_JARI) {
    Serial.printf("Jempol:%d,Telunjuk:%d,Tengah:%d,Manis:%d,Kelingking:%d\n",
                  ldr[0], ldr[1], ldr[2], ldr[3], ldr[4]);
    delay(30);
    return;
  }

  if (mode == PLOT_MPU) {
    Serial.printf("Roll:%.1f,Pitch:%.1f,GyroX:%.1f,GyroY:%.1f,GyroZ:%.1f\n", roll, pitch, gx, gy, gz);
    delay(30);
    return;
  }

  // MODE MONITOR
  Serial.println("--------------------------------------------------------------");
  for (uint8_t i = 0; i < JUMLAH_JARI; i++) {
    float volt = ldr[i] * 3.3f / 4095.0f;
    int bar = map(ldr[i], 0, 4095, 0, 30);
    Serial.printf("%-10s GPIO%-2d ADC=%4d  %.2fV  [", NAMA_JARI[i], PIN_JARI[i], ldr[i], volt);
    for (int b = 0; b < 30; b++) Serial.print(b < bar ? '#' : ' ');
    Serial.printf("] %s\n", statusLDR(ldr[i]));
  }
  if (mpuOk) {
    Serial.printf("Accel (g)   : X=%6.2f  Y=%6.2f  Z=%6.2f   |total|=%.2f (diam harus ~1.00)\n",
                  ax, ay, az, sqrt(ax * ax + ay * ay + az * az));
    Serial.printf("Gyro (deg/s): X=%6.1f  Y=%6.1f  Z=%6.1f   (diam harus mendekati 0)\n", gx, gy, gz);
    Serial.printf("Roll=%6.1f  Pitch=%6.1f  Suhu=%.1f C\n", roll, pitch, suhu);
  } else {
    Serial.println("MPU6500: tidak terbaca (ketik 's' untuk diagnosa & scan ulang)");
  }
  delay(400);
}
