# Soccer Analyst

Pendamping analisis pertandingan sepak bola real-time dengan antarmuka editorial terang, data live API tanpa cache statis, Head-to-Head 5 musim, serta analisis visual *Share Screen* (`YOLOv5` + `yolov8n-pose` + proyeksi garis `OPER %` / `CELAH %` / `TEMBAK %`).

## Fitur Utama
- **100% Live API (`ESPN Public Soccer API`)**: Klasemen, jadwal live & terdekat, hasil musim berjalan (`< 6` laga otomatis gabung musim kemarin), boxscore terbaru, skuad & usia eksak pemain, serta sinkronisasi live tiap **8 detik** (dengan *Jeda Tampilan Anti-Spoiler* `0–30 dtk`).
- **Pengaya Opsional (`OpenFoot API`)**: Isi `OPENFOOT_API_KEY` di `.env` untuk menarik susunan pemain resmi & `xG` (membutuhkan paket OpenFoot Developer).
- **Head-to-Head (5 Musim Terakhir)**: Rekor menang–seri–kalah, daftar skor pertemuan terakhir beserta pencetak gol, serta pemain skuad aktif yang pernah berkontribusi gol/assist H2H.
- **Share Screen Real-Time (GPU NVIDIA)**:
  - Deteksi pemain & bola via repo lokal `yolov5-master` (`yolov5m.pt` FP16 @ `960px`) + `ByteTrack` + clustering warna jersey.
  - Estimasi arah condong badan pembawa bola via `yolov8n-pose.pt` (crop ringan).
  - Deteksi celah pertahanan (`CELAH %`) dan garis taktis di mode **Split (Video Bergaris + Peta 2D)**.
  - Fallback **Native Python Capture (`mss`)** bila tab streaming terkena layar hitam DRM + OCR papan skor opsional.

## Menjalankan Aplikasi
1. Pastikan Python 3.13 dan repo `yolov5-master` tersedia (atur `YOLOV5_REPO_DIR` di `.env` bila lokasinya berbeda).
2. Letakkan bobot `yolov5m.pt` (v7.0) dan `yolov8n-pose.pt` di `models_store/`.
3. Jalankan `setup_and_run.bat` — browser otomatis terbuka ke `http://127.0.0.1:8000`.

## Pengujian
```powershell
.venv\Scripts\python.exe -m pytest tests -v
```
