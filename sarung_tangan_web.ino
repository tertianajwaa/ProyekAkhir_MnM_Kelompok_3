// Firmware sarung tangan SIGNA (ESP32-S3 Mini)
// Board: ESP32S3 Dev Module, USB CDC On Boot: Enabled, Baud: 115200

#include <Wire.h>
#include <math.h>

// opsi fitur
#define PAKAI_OLED  1
#define PAKAI_WIFI  0
#define PAKAI_TOUCH 0

#if PAKAI_WIFI
#include <WiFi.h>
#include <ESPmDNS.h>
const char *WIFI_SSID     = "SSID_WIFI";
const char *WIFI_PASS     = "PASSWORD_WIFI";
const char *AP_SSID       = "SIGNA-Glove";
const char *AP_PASS       = "signa1234";
const char *MDNS_HOST     = "signa";
const uint16_t HTTP_PORT  = 80;
const uint16_t WS_PORT    = 81;
#endif

#if PAKAI_OLED
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
const uint8_t OLED_ADDR = 0x3C;
Adafruit_SSD1306 layar(128, 64, &Wire, -1, 100000UL, 100000UL);
#endif

// pin sensor dan i2c
const uint8_t JUMLAH_JARI = 5;
const uint8_t PIN_JARI[JUMLAH_JARI]  = {5, 4, 3, 2, 1};
const uint8_t PIN_TOUCH[JUMLAH_JARI] = {8, 9, 10, 11, 12};
const uint8_t PIN_SDA  = 6;
const uint8_t PIN_SCL  = 7;
uint8_t       mpuAddr  = 0x68;
const unsigned long PERIODE_KIRIM_MS = 40;

// variabel sensor dan orientasi
bool    mpuAda = false;
uint8_t mpuWho = 0;
float   biasGx = 0, biasGy = 0, biasGz = 0;
float   rollF = 0, pitchF = 0;
float   qw = 1, qx = 0, qy = 0, qz = 0;
float   jAx = 0, jAy = 0, jAz = 0;
unsigned long tMpuUs = 0;
float   jumlahGerak = 0;
uint16_t nGerak = 0;
float   nilaiHalus[JUMLAH_JARI];
unsigned long tKirim = 0;

// variabel oled
bool oledAda = false;
char kataLayar[41] = "";
char abaLayar[41]  = "";
int  persenLayar[JUMLAH_JARI] = {0};
unsigned long tPersen = 0, tLayar = 0;
bool pernahDariWeb = false;
String bufferPerintah = "";

#if PAKAI_WIFI
WiFiServer httpServer(HTTP_PORT);
WiFiServer wsServer(WS_PORT);
WiFiClient wsClient;
bool wsTerhubung = false;
bool modeAP = false;
String alamatIP = "192.168.4.1";

static inline uint32_t rotl32(uint32_t x, uint8_t n) {
  return (x << n) | (x >> (32 - n));
}

void sha1Hash(const uint8_t *data, size_t len, uint8_t out[20]) {
  uint32_t h0 = 0x67452301UL, h1 = 0xEFCDAB89UL, h2 = 0x98BADCFEUL, h3 = 0x10325476UL, h4 = 0xC3D2E1F0UL;
  uint8_t msg[128];
  memset(msg, 0, sizeof(msg));
  if (len > 119) len = 119;
  memcpy(msg, data, len);
  msg[len] = 0x80;
  size_t totalLen = (len + 9 <= 64) ? 64 : 128;
  uint64_t bitLen = (uint64_t)len * 8ULL;
  for (int i = 0; i < 8; i++) msg[totalLen - 1 - i] = (uint8_t)((bitLen >> (i * 8)) & 0xFF);
  for (size_t chunk = 0; chunk < totalLen; chunk += 64) {
    uint32_t w[80];
    for (int i = 0; i < 16; i++) {
      w[i] = ((uint32_t)msg[chunk + i * 4] << 24) | ((uint32_t)msg[chunk + i * 4 + 1] << 16) |
             ((uint32_t)msg[chunk + i * 4 + 2] << 8) | ((uint32_t)msg[chunk + i * 4 + 3]);
    }
    for (int i = 16; i < 80; i++) w[i] = rotl32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
    for (int i = 0; i < 80; i++) {
      uint32_t f, k;
      if (i < 20)      { f = (b & c) | ((~b) & d);        k = 0x5A827999UL; }
      else if (i < 40) { f = b ^ c ^ d;                   k = 0x6ED9EBA1UL; }
      else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDCUL; }
      else             { f = b ^ c ^ d;                   k = 0xCA62C1D6UL; }
      uint32_t temp = rotl32(a, 5) + f + e + k + w[i];
      e = d; d = c; c = rotl32(b, 30); b = a; a = temp;
    }
    h0 += a; h1 += b; h2 += c; h3 += d; h4 += e;
  }
  uint32_t hs[5] = {h0, h1, h2, h3, h4};
  for (int i = 0; i < 5; i++) {
    out[i * 4] = hs[i] >> 24; out[i * 4 + 1] = hs[i] >> 16;
    out[i * 4 + 2] = hs[i] >> 8; out[i * 4 + 3] = hs[i];
  }
}

String base64Encode20(const uint8_t in[20]) {
  static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  String out;
  out.reserve(28);
  for (int i = 0; i < 20; i += 3) {
    uint32_t v = ((uint32_t)in[i] << 16) | ((i + 1 < 20 ? (uint32_t)in[i + 1] : 0) << 8) | (i + 2 < 20 ? (uint32_t)in[i + 2] : 0);
    out += tbl[(v >> 18) & 0x3F];
    out += tbl[(v >> 12) & 0x3F];
    out += (i + 1 < 20) ? tbl[(v >> 6) & 0x3F] : '=';
    out += (i + 2 < 20) ? tbl[v & 0x3F] : '=';
  }
  return out;
}

void wsKirimFrame(uint8_t opcode, const uint8_t *data, size_t len) {
  if (!wsTerhubung || !wsClient || !wsClient.connected()) { wsTerhubung = false; return; }
  uint8_t hdr[4];
  size_t hlen = 0;
  hdr[hlen++] = 0x80 | (opcode & 0x0F);
  if (len < 126) hdr[hlen++] = (uint8_t)len;
  else { hdr[hlen++] = 126; hdr[hlen++] = (len >> 8) & 0xFF; hdr[hlen++] = len & 0xFF; }
  if (wsClient.write(hdr, hlen) != hlen || (len && wsClient.write(data, len) != len)) {
    wsClient.stop(); wsTerhubung = false;
  }
}
void wsKirimTeks(const char *teks) { wsKirimFrame(0x01, (const uint8_t *)teks, strlen(teks)); }
#endif

void kirimJSON(const char *jsonBaris) {
#if PAKAI_WIFI
  if (wsTerhubung) wsKirimTeks(jsonBaris);
#endif
  Serial.println(jsonBaris);
}

// mpu6500 i2c
void mpuTulis(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(mpuAddr);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

uint8_t mpuBacaReg(uint8_t reg) {
  Wire.beginTransmission(mpuAddr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return 0xFF;
  if (Wire.requestFrom(mpuAddr, (uint8_t)1) != 1) return 0xFF;
  return Wire.read();
}

bool mpuInit() {
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(100000);
  delay(25);
  uint8_t kandidat[2] = {0x68, 0x69};
  bool ketemu = false;
  for (uint8_t i = 0; i < 2; i++) {
    Wire.beginTransmission(kandidat[i]);
    if (Wire.endTransmission() == 0) { mpuAddr = kandidat[i]; ketemu = true; break; }
  }
  if (!ketemu) return false;

  mpuWho = mpuBacaReg(0x75);
  if (mpuWho == 0x00 || mpuWho == 0xFF) return false;

  // reset dan setup register mpu6500
  mpuTulis(0x6B, 0x80);
  delay(100);
  mpuTulis(0x6B, 0x01);
  delay(20);
  mpuTulis(0x6C, 0x00);
  mpuTulis(0x19, 0x04);
  mpuTulis(0x1A, 0x03);
  mpuTulis(0x1B, 0x08);
  mpuTulis(0x1C, 0x00);
  mpuTulis(0x1D, 0x03);
  delay(20);
  return true;
}

bool mpuBaca(float &ax, float &ay, float &az, float &gx, float &gy, float &gz) {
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
  gx = r[4] / 65.5f;    gy = r[5] / 65.5f;    gz = r[6] / 65.5f;
  return true;
}

float wrap180(float a) {
  while (a > 180) a -= 360;
  while (a < -180) a += 360;
  return a;
}

// filter orientasi quaternion
void orientasiAwal() {
  float ax, ay, az, gx, gy, gz;
  if (!mpuBaca(ax, ay, az, gx, gy, gz)) return;
  float r = atan2(ay, az) * 0.5f;
  float p = atan2(-ax, sqrt(ay * ay + az * az)) * 0.5f;
  qw = cos(r) * cos(p);
  qx = sin(r) * cos(p);
  qy = cos(r) * sin(p);
  qz = -sin(r) * sin(p);
  tMpuUs = micros();
}

void updateOrientasi(float ax, float ay, float az, float gx, float gy, float gz, float dt) {
  float wx = gx * DEG_TO_RAD, wy = gy * DEG_TO_RAD, wz = gz * DEG_TO_RAD;
  float besar = sqrt(ax * ax + ay * ay + az * az);
  if (besar > 0.8f && besar < 1.2f) {
    ax /= besar; ay /= besar; az /= besar;
    float vx = 2 * (qx * qz - qw * qy);
    float vy = 2 * (qw * qx + qy * qz);
    float vz = qw * qw - qx * qx - qy * qy + qz * qz;
    wx += 1.0f * (ay * vz - az * vy);
    wy += 1.0f * (az * vx - ax * vz);
    wz += 1.0f * (ax * vy - ay * vx);
  }
  float h = 0.5f * dt;
  float nw = qw + h * (-qx * wx - qy * wy - qz * wz);
  float nx = qx + h * ( qw * wx + qy * wz - qz * wy);
  float ny = qy + h * ( qw * wy - qx * wz + qz * wx);
  float nz = qz + h * ( qw * wz + qx * wy - qy * wx);
  float n = sqrt(nw * nw + nx * nx + ny * ny + nz * nz);
  qw = nw / n; qx = nx / n; qy = ny / n; qz = nz / n;
}

// kalibrasi bias gyro
bool kalibrasiGyro() {
  double sx = 0, sy = 0, sz = 0;
  float mn[3] = { 1000,  1000,  1000};
  float mx[3] = {-1000, -1000, -1000};
  int n = 0;
  float ax, ay, az, gx, gy, gz;
  for (int i = 0; i < 400; i++) {
    if (mpuBaca(ax, ay, az, gx, gy, gz)) {
      sx += gx; sy += gy; sz += gz; n++;
      float g[3] = {gx, gy, gz};
      for (int k = 0; k < 3; k++) { mn[k] = min(mn[k], g[k]); mx[k] = max(mx[k], g[k]); }
    }
    delay(4);
  }
  bool diam = n > 200;
  for (int k = 0; k < 3; k++) if (mx[k] - mn[k] > 8.0f) diam = false;
  if (diam) { biasGx = sx / n; biasGy = sy / n; biasGz = sz / n; }
  if (mpuBaca(ax, ay, az, gx, gy, gz)) {
    rollF  = atan2(ay, az) * RAD_TO_DEG;
    pitchF = atan2(-ax, sqrt(ay * ay + az * az)) * RAD_TO_DEG;
  }
  tMpuUs = micros();
  jumlahGerak = 0;
  nGerak = 0;
  jAx = jAy = jAz = 0;
  return diam;
}

// perintah dari web (G, W:, S:, P:)
void jalankanPerintah(const String &barisAsli) {
  String baris = barisAsli;
  baris.trim();
  if (baris.length() == 0) return;

  if (baris == "G") {
    if (!mpuAda) mpuAda = mpuInit();
    bool ok = mpuAda && kalibrasiGyro();
    char buf[128];
    snprintf(buf, sizeof(buf), "{\"info\":\"gyro\",\"ok\":%d,\"mpu\":%d,\"bias\":[%.2f,%.2f,%.2f]}",
             ok ? 1 : 0, mpuAda ? 1 : 0, biasGx, biasGy, biasGz);
    kirimJSON(buf);
  } else if (baris.startsWith("W:")) {
    pernahDariWeb = true;
    strlcpy(kataLayar, baris.c_str() + 2, sizeof(kataLayar));
    abaLayar[0] = '\0';
  } else if (baris.startsWith("S:")) {
    pernahDariWeb = true;
    strlcpy(abaLayar, baris.c_str() + 2, sizeof(abaLayar));
  } else if (baris.startsWith("P:")) {
    int p[5];
    if (sscanf(baris.c_str() + 2, "%d,%d,%d,%d,%d", &p[0], &p[1], &p[2], &p[3], &p[4]) == 5) {
      for (uint8_t i = 0; i < JUMLAH_JARI; i++) persenLayar[i] = constrain(p[i], 0, 100);
      tPersen = millis();
      pernahDariWeb = true;
    }
  }
}

void prosesPerintahSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (bufferPerintah.length() > 0) jalankanPerintah(bufferPerintah);
      bufferPerintah = "";
    } else if (bufferPerintah.length() < 80) {
      bufferPerintah += c;
    }
  }
}

#if PAKAI_WIFI
bool wsHandshake(WiFiClient &c) {
  unsigned long t0 = millis();
  String req = "";
  while (c.connected() && millis() - t0 < 1200) {
    while (c.available()) {
      req += (char)c.read();
      if (req.endsWith("\r\n\r\n") || req.length() > 1500) break;
    }
    if (req.endsWith("\r\n\r\n")) break;
    delay(1);
  }
  String reqLow = req;
  reqLow.toLowerCase();
  int idx = reqLow.indexOf("sec-websocket-key:");
  if (idx < 0) return false;
  int akhir = req.indexOf("\r\n", idx);
  if (akhir < 0) return false;
  String key = req.substring(idx + 18, akhir);
  key.trim();
  String gabung = key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
  uint8_t digest[20];
  sha1Hash((const uint8_t *)gabung.c_str(), gabung.length(), digest);
  c.print("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " +
          base64Encode20(digest) + "\r\n\r\n");
  return true;
}

void wsTangani() {
  WiFiClient baru = wsServer.available();
  if (baru) {
    baru.setNoDelay(true);
    if (wsHandshake(baru)) {
      if (wsClient && wsClient.connected()) wsClient.stop();
      wsClient = baru;
      wsTerhubung = true;
      pernahDariWeb = true;
      char siapBuf[128];
      snprintf(siapBuf, sizeof(siapBuf), "{\"info\":\"siap\",\"mpu\":%d,\"who\":%d,\"ip\":\"%s\"}",
               mpuAda ? 1 : 0, mpuWho, alamatIP.c_str());
      wsKirimTeks(siapBuf);
    } else {
      baru.stop();
    }
  }
  if (!wsTerhubung) return;
  if (!wsClient || !wsClient.connected()) { wsTerhubung = false; return; }
  while (wsClient.available() >= 2) {
    uint8_t b0 = wsClient.read(), b1 = wsClient.read();
    uint8_t opcode = b0 & 0x0F;
    bool masked = (b1 & 0x80) != 0;
    size_t len = b1 & 0x7F;
    unsigned long t0 = millis();
    if (len == 126) {
      while (wsClient.available() < 2 && millis() - t0 < 100) delay(1);
      if (wsClient.available() < 2) break;
      len = ((size_t)wsClient.read() << 8) | wsClient.read();
    } else if (len == 127) { wsClient.stop(); wsTerhubung = false; return; }
    uint8_t mask[4] = {0, 0, 0, 0};
    if (masked) {
      while (wsClient.available() < 4 && millis() - t0 < 100) delay(1);
      if (wsClient.available() < 4) break;
      for (int i = 0; i < 4; i++) mask[i] = wsClient.read();
    }
    if (len > 256) {
      for (size_t i = 0; i < len && wsClient.connected(); i++) {
        while (!wsClient.available() && millis() - t0 < 150) delay(1);
        if (wsClient.available()) wsClient.read();
      }
      continue;
    }
    uint8_t payload[257];
    size_t dibaca = 0;
    while (dibaca < len && millis() - t0 < 150) {
      if (wsClient.available()) {
        uint8_t v = wsClient.read();
        payload[dibaca] = masked ? (v ^ mask[dibaca & 3]) : v;
        dibaca++;
      }
    }
    payload[dibaca] = '\0';
    if (opcode == 0x08) { wsKirimFrame(0x08, nullptr, 0); wsClient.stop(); wsTerhubung = false; return; }
    else if (opcode == 0x09) wsKirimFrame(0x0A, payload, dibaca);
    else if (opcode == 0x01) {
      String teks = String((const char *)payload);
      int pos = 0;
      while (pos < (int)teks.length()) {
        int nl = teks.indexOf('\n', pos);
        if (nl < 0) nl = teks.length();
        jalankanPerintah(teks.substring(pos, nl));
        pos = nl + 1;
      }
    }
  }
}

void httpTangani() {
  WiFiClient c = httpServer.available();
  if (!c) return;
  unsigned long t0 = millis();
  while (c.connected() && millis() - t0 < 200) { if (c.available()) break; }
  while (c.available()) c.read();
  c.printf("HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
           "SIGNA ESP32-S3 Aktif | IP=%s | WS=ws://%s:%u | MPU6500=%s (0x%02X)\n",
           alamatIP.c_str(), alamatIP.c_str(), WS_PORT, mpuAda ? "OK" : "TIDAK", mpuWho);
  c.stop();
}

void wifiMulai() {
  WiFi.setSleep(false);
  bool tersambungSTA = false;
  if (WIFI_SSID[0] != '\0') {
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    unsigned long t0 = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - t0 < 10000) delay(250);
    tersambungSTA = (WiFi.status() == WL_CONNECTED);
  }
  if (tersambungSTA) {
    modeAP = false;
    alamatIP = WiFi.localIP().toString();
  } else {
    modeAP = true;
    WiFi.mode(WIFI_AP);
    WiFi.softAP(AP_SSID, AP_PASS);
    delay(150);
    alamatIP = WiFi.softAPIP().toString();
  }
  if (MDNS.begin(MDNS_HOST)) {
    MDNS.addService("http", "tcp", HTTP_PORT);
    MDNS.addService("ws", "tcp", WS_PORT);
  }
  httpServer.begin();
  wsServer.begin();
}
#endif

// oled ssd1306
#if PAKAI_OLED
void tulisTengah(const char *teks, uint8_t ukuran, int y) {
  const uint8_t maks = 128 / (6 * ukuran);
  String sisa = teks;
  while (sisa.length() > 0 && y < 44) {
    int potong = sisa.length();
    if (potong > maks) {
      potong = sisa.lastIndexOf(' ', maks);
      if (potong <= 0) potong = maks;
    }
    String barisTeks = sisa.substring(0, potong);
    sisa = sisa.substring(potong);
    sisa.trim();
    layar.setTextSize(ukuran);
    layar.setCursor((128 - (int)barisTeks.length() * 6 * ukuran) / 2, y);
    layar.print(barisTeks);
    y += 8 * ukuran;
  }
}

void tampilPesanOLED(const char *baris1, const char *baris2) {
  if (!oledAda) return;
  layar.clearDisplay();
  layar.setTextColor(SSD1306_WHITE);
  tulisTengah("SIGNA", 2, 4);
  if (baris1 && baris1[0]) tulisTengah(baris1, 1, 28);
  if (baris2 && baris2[0]) tulisTengah(baris2, 1, 42);
  layar.display();
}

void gambarLayar() {
  if (!oledAda) return;
  bool dariWeb = (tPersen > 0 && millis() - tPersen < 2000);
#if PAKAI_WIFI
  bool aktifWeb = wsTerhubung || dariWeb;
#else
  bool aktifWeb = dariWeb;
#endif

  layar.clearDisplay();
  layar.setTextColor(SSD1306_WHITE);

  // baris atas
  layar.setTextSize(1);
  layar.setCursor(0, 0);
  layar.print("SIGNA S3");
#if PAKAI_WIFI
  const char *status = wsTerhubung ? "WI-FI OK" : (modeAP ? "HOTSPOT" : "MENUNGGU");
#else
  const char *status = aktifWeb ? "TERSAMBUNG" : "USB SIAP";
#endif
  layar.setCursor(128 - (int)strlen(status) * 6, 0);
  layar.print(status);
  layar.drawFastHLine(0, 9, 128, SSD1306_WHITE);

  // tengah: aba-aba, kata dikenali, atau status tunggu
#if PAKAI_WIFI
  if (!wsTerhubung) {
    tulisTengah(modeAP ? AP_SSID : "Alamat IP:", 1, 14);
    tulisTengah(alamatIP.c_str(), 1, 26);
  } else
#endif
  if (abaLayar[0]) {
    tulisTengah(abaLayar, 1, 18);
  } else if (kataLayar[0]) {
    size_t n = strlen(kataLayar);
    if (n <= 10) tulisTengah(kataLayar, 2, 20);
    else if (n <= 20) tulisTengah(kataLayar, 2, 12);
    else tulisTengah(kataLayar, 1, 18);
  } else {
    tulisTengah(pernahDariWeb ? "Siap berisyarat" : "Buka website", 1, 22);
  }

  // bawah: batang tekukan 5 jari (makin tinggi makin nekuk)
  const char *huruf[JUMLAH_JARI] = {"J", "T", "Tg", "M", "K"};
  for (uint8_t i = 0; i < JUMLAH_JARI; i++) {
    int x = 6 + i * 25;
    int p = dariWeb ? persenLayar[i] : (int)(nilaiHalus[i] * 100 / 4095);
    int tinggi = map(constrain(p, 0, 100), 0, 100, 1, 11);
    layar.drawRect(x, 44, 16, 12, SSD1306_WHITE);
    layar.fillRect(x, 56 - tinggi, 16, tinggi, SSD1306_WHITE);
    layar.setTextSize(1);
    layar.setCursor(x + (strlen(huruf[i]) == 1 ? 5 : 2), 57);
    layar.print(huruf[i]);
  }
  layar.display();
}

void layarMulai() {
  uint8_t kandidat[2] = {0x3C, 0x3D};
  for (uint8_t i = 0; i < 2; i++) {
    Wire.beginTransmission(kandidat[i]);
    if (Wire.endTransmission() == 0) {
      oledAda = layar.begin(SSD1306_SWITCHCAPVCC, kandidat[i], true, false);
      break;
    }
  }
  if (!oledAda) return;
  tampilPesanOLED("Kalibrasi gyro...", "Diamkan tangan");
}
#endif

void mpuUpdate() {
  if (!mpuAda) return;
  float ax, ay, az, gx, gy, gz;
  if (!mpuBaca(ax, ay, az, gx, gy, gz)) return;
  gx -= biasGx; gy -= biasGy; gz -= biasGz;

  unsigned long now = micros();
  float dt = (now - tMpuUs) / 1e6f;
  tMpuUs = now;
  if (dt > 0.2f) dt = 0.2f;

  updateOrientasi(ax, ay, az, gx, gy, gz, dt);

  jAx += ax - 2 * (qx * qz - qw * qy);
  jAy += ay - 2 * (qw * qx + qy * qz);
  jAz += az - (qw * qw - qx * qx - qy * qy + qz * qz);

  float rollAcc  = atan2(ay, az) * RAD_TO_DEG;
  float pitchAcc = atan2(-ax, sqrt(ay * ay + az * az)) * RAD_TO_DEG;
  float rollPred  = rollF + gx * dt;
  float pitchPred = pitchF + gy * dt;
  rollF  = wrap180(rollPred + 0.04f * wrap180(rollAcc - rollPred));
  pitchF = pitchPred + 0.04f * (pitchAcc - pitchPred);

  jumlahGerak += sqrt(gx * gx + gy * gy + gz * gz);
  nGerak++;
}

// baca ldr
int bacaLDR(uint8_t pin) {
  long total = 0;
  for (uint8_t i = 0; i < 8; i++) { total += analogRead(pin); delayMicroseconds(150); }
  return total / 8;
}

// setup dan loop
void setup() {
  Serial.begin(115200);
  unsigned long tSer = millis();
  while (!Serial && millis() - tSer < 1200) delay(10);

  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);
  for (uint8_t i = 0; i < JUMLAH_JARI; i++) pinMode(PIN_JARI[i], INPUT);

  mpuAda = mpuInit();
#if PAKAI_OLED
  layarMulai();
#endif
  if (mpuAda) {
    kalibrasiGyro();
    orientasiAwal();
  }

  for (uint8_t i = 0; i < JUMLAH_JARI; i++) nilaiHalus[i] = bacaLDR(PIN_JARI[i]);

#if PAKAI_WIFI
  wifiMulai();
#endif

  char siapBuf[128];
  snprintf(siapBuf, sizeof(siapBuf), "{\"info\":\"siap\",\"mpu\":%d,\"who\":%d}", mpuAda ? 1 : 0, mpuWho);
  kirimJSON(siapBuf);
}

void loop() {
  prosesPerintahSerial();
#if PAKAI_WIFI
  httpTangani();
  wsTangani();
#endif
  mpuUpdate();

  if (millis() - tKirim < PERIODE_KIRIM_MS) { delay(2); return; }
  tKirim = millis();

  int ldr[JUMLAH_JARI];
  for (uint8_t i = 0; i < JUMLAH_JARI; i++) {
    nilaiHalus[i] = 0.5f * bacaLDR(PIN_JARI[i]) + 0.5f * nilaiHalus[i];
    ldr[i] = (int)nilaiHalus[i];
  }
  float gerak = nGerak ? jumlahGerak / nGerak : 0;
  float lx = nGerak ? jAx / nGerak : 0;
  float ly = nGerak ? jAy / nGerak : 0;
  float lz = nGerak ? jAz / nGerak : 0;
  jumlahGerak = 0;
  nGerak = 0;
  jAx = jAy = jAz = 0;

  char jsonBuf[240];
#if PAKAI_TOUCH
  uint32_t t[JUMLAH_JARI];
  for (uint8_t i = 0; i < JUMLAH_JARI; i++) t[i] = touchRead(PIN_TOUCH[i]);
  snprintf(jsonBuf, sizeof(jsonBuf),
           "{\"l\":[%d,%d,%d,%d,%d],\"r\":%.1f,\"p\":%.1f,\"g\":%.1f,\"m\":%d,\"q\":[%.4f,%.4f,%.4f,%.4f],\"a\":[%.3f,%.3f,%.3f],\"t\":[%lu,%lu,%lu,%lu,%lu]}",
           ldr[0], ldr[1], ldr[2], ldr[3], ldr[4],
           mpuAda ? rollF : 0.0f, mpuAda ? pitchF : 0.0f, mpuAda ? gerak : 0.0f,
           mpuAda ? 1 : 0, qw, qx, qy, qz, lx, ly, lz,
           (unsigned long)t[0], (unsigned long)t[1], (unsigned long)t[2], (unsigned long)t[3], (unsigned long)t[4]);
#else
  snprintf(jsonBuf, sizeof(jsonBuf),
           "{\"l\":[%d,%d,%d,%d,%d],\"r\":%.1f,\"p\":%.1f,\"g\":%.1f,\"m\":%d,\"q\":[%.4f,%.4f,%.4f,%.4f],\"a\":[%.3f,%.3f,%.3f]}",
           ldr[0], ldr[1], ldr[2], ldr[3], ldr[4],
           mpuAda ? rollF : 0.0f, mpuAda ? pitchF : 0.0f, mpuAda ? gerak : 0.0f,
           mpuAda ? 1 : 0, qw, qx, qy, qz, lx, ly, lz);
#endif
  kirimJSON(jsonBuf);

#if PAKAI_OLED
  if (millis() - tLayar >= 200) {
    tLayar = millis();
    gambarLayar();
  }
#endif
}
