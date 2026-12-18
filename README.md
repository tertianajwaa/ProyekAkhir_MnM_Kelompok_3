# SIGNA: Sarung Tangan Penerjemah Bahasa Isyarat Indonesia

![Arsitektur Sistem SIGNA](arsitektur_signa.jpg)

## Deskripsi dan Pengenalan

SIGNA adalah sistem sarung tangan pintar berbasis mikrokontroler ESP32 S3 Mini yang dirancang untuk menerjemahkan gerakan Bahasa Isyarat Indonesia (BISINDO) menjadi teks, tampilan visual pada layar OLED, kembaran digital tangan 3D, serta keluaran suara secara langsung. Sistem ini dibuat untuk membantu menjembatani komunikasi antara teman Tuli dan masyarakat umum tanpa bergantung pada kamera maupun koneksi internet.

Perangkat keras membaca tekukan lima jari melalui rangkaian sensor optik LED dan LDR GL5528 yang dipasang di dalam selang silikon lentur, serta membaca kemiringan dan dinamika gerak tangan melalui sensor inersia 6 sumbu MPU6500. Seluruh data dikirim melalui antarmuka USB Serial ke aplikasi web SIGNA v2.0 (Signa HandSense) untuk ditampilkan secara langsung pada model tangan 3D dan diklasifikasikan oleh model ONNX lokal secara luring. Pada punggung sarung tangan juga tertanam tag NFC pasif agar pengguna cukup menempelkan perangkat untuk membuka antarmuka web SIGNA secara cepat.

## Fitur Utama

1. Pembacaan tekukan lima jari menggunakan lima set LED (resistor 220 ohm) dan LDR GL5528 (pembagi tegangan 10 kilo ohm) pada kanal ADC 12 bit dengan oversampling dan filter pemulusan.
2. Pelacakan orientasi 3D bebas gimbal lock dan kecepatan gerak tangan menggunakan IMU 6 sumbu MPU6500 pada bus I2C bersama layar OLED 0,96 inci SSD1306.
3. Koneksi cepat ke aplikasi web menggunakan tag NFC pasif yang tertanam pada sarung tangan.
4. Dukungan ekspansi lima titik sensor sentuh kapasitif (copper tape pada GPIO 8 hingga GPIO 12) serta amplifier audio I2S MAX98357A.
5. Aplikasi web SIGNA v2.0 berbasis React, TypeScript, Vite, Three.js, dan ONNX Runtime Web dengan Web Serial API, mode simulasi, pratinjau tangan 3D, router pengenalan ganda, penyimpanan IndexedDB, dan sintesis suara Bahasa Indonesia.
6. Server trainer AI lokal berbasis Python pada folder `trainer` untuk pelatihan model ONNX satu klik langsung dari antarmuka web.

## Spesifikasi Perangkat Keras dan Pemetaan Pin

<table>
  <thead>
    <tr>
      <th>Komponen</th>
      <th>Pin ESP32 S3 Mini</th>
      <th>Fungsi</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>5x LED dan LDR GL5528</td>
      <td>GPIO 1, 2, 3, 4, 5 (ADC1)</td>
      <td>Mengukur tekukan jari jempol hingga kelingking</td>
    </tr>
    <tr>
      <td>5x Copper Tape (Opsional)</td>
      <td>GPIO 8, 9, 10, 11, 12 (Touch)</td>
      <td>Mendeteksi sentuhan kapasitif pada ujung jari</td>
    </tr>
    <tr>
      <td>MPU6500 (Alamat 0x68)</td>
      <td>SDA GPIO 6, SCL GPIO 7, NCS 3V3, AD0 GND</td>
      <td>Membaca orientasi 3 sumbu dan kecepatan gerak tangan</td>
    </tr>
    <tr>
      <td>OLED 0,96 Inci SSD1306 (0x3C)</td>
      <td>SDA GPIO 6, SCL GPIO 7, VCC 3V3, GND</td>
      <td>Menampilkan status koneksi, grafik jari, dan hasil terjemahan</td>
    </tr>
    <tr>
      <td>Tag NFC Pasif (NTAG215)</td>
      <td>Independen pada punggung sarung tangan</td>
      <td>Membuka halaman web SIGNA secara instan saat disentuhkan</td>
    </tr>
    <tr>
      <td>MAX98357A dan Speaker (Opsional)</td>
      <td>DIN GPIO 13, BCLK GPIO 14, LRC GPIO 15, VIN 5V</td>
      <td>Keluaran suara mandiri langsung dari perangkat keras</td>
    </tr>
  </tbody>
</table>

## Struktur Repositori

1. `sarung_tangan_web.ino` : Firmware utama ESP32 S3 Mini untuk pembacaan sensor, pengiriman JSON, dan kendali OLED dua arah.
2. `tes_sensor.ino` : Program pengujian sensor LDR, diagnosa jalur I2C, MPU6500, dan tampilan OLED.
3. `app/` : Aplikasi web SIGNA v2.0 berbasis React, TypeScript, Vite, Three.js, dan ONNX Runtime Web.
4. `trainer/` : Server pelatihan AI lokal berbasis Python (uv) untuk melatih model ONNX dari antarmuka web.
5. `wokwi/` : Proyek simulasi rangkaian Wokwi beserta kode uji.

## Cara Menjalankan

### 1. Unggah Firmware ke ESP32 S3 Mini

1. Buka `sarung_tangan_web.ino` di Arduino IDE.
2. Pilih board `ESP32S3 Dev Module` dan aktifkan opsi `USB CDC On Boot: Enabled`.
3. Pasang library `Adafruit SSD1306` dan `Adafruit GFX Library` melalui Library Manager.
4. Unggah program ke papan ESP32 S3 Mini pada baud rate `115200`.

### 2. Jalankan Aplikasi Web SIGNA v2.0

1. Pastikan Node.js sudah terpasang pada komputer.
2. Buka terminal lalu masuk ke folder `app` dan jalankan perintah berikut:

```bash
cd app
npm install
npm run sync-ort
npm run dev
```

3. Buka browser Chrome atau Microsoft Edge lalu akses alamat `http://localhost:4174` atau `http://127.0.0.1:4174`.

### 3. Jalankan Trainer AI Lokal (Opsional untuk Pelatihan Model)

1. Pastikan `uv` (Python package manager) sudah terpasang.
2. Buka terminal baru lalu masuk ke folder `trainer` dan jalankan perintah berikut:

```bash
cd trainer
uv sync
uv run signa-trainer-server
```

## Rencana Pengembangan

Pengembangan berikutnya difokuskan pada integrasi modul catu daya portabel (baterai LiPo 3,7 V, modul pengisi daya TP4056, saklar daya, dan penaik tegangan MT3608 5 V) serta aktivasi penuh komunikasi nirkabel WiFi agar sarung tangan dapat digunakan secara mandiri tanpa kabel USB.
