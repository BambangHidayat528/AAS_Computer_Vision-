# OCR Plat Nomor Kendaraan dengan Visual Language Model (VLM) via LM Studio

Proyek Asesmen Akhir Semester (AAS) - Mata Kuliah **Computer Vision (RE604)**
Program Studi Teknik Robotika.

Program ini melakukan **Optical Character Recognition (OCR)** pada plat nomor
kendaraan Indonesia menggunakan **Visual Language Model (VLM)** (misalnya
`llava`, `bakllava`, `qwen2-vl`) yang dijalankan melalui **LM Studio** dan
diintegrasikan dengan **Python**. Hasil prediksi dievaluasi menggunakan metrik
**Character Error Rate (CER)**.

Dataset: [Indonesian License Plate Dataset](https://www.kaggle.com/datasets/juanthomaswijaya/indonesian-license-plate-dataset)
(gunakan folder `test`).

---

## 1. Cara Kerja

1. Program membaca gambar plat nomor dari folder dataset.
2. Ground truth (nomor plat sebenarnya) diambil dari file label (CSV/TXT) bila
   ada, atau dari nama file gambar.
3. Setiap gambar dikirim ke LM Studio (server OpenAI-compatible di
   `http://localhost:1234/v1`) memakai model multimodal dengan prompt:

   > *"What is the license plate number shown in this image? Respond only with the plate number."*

4. Hasil disimpan ke file CSV dengan kolom: `image, ground_truth, prediction, CER_score`.
5. Program menghitung CER tiap gambar dan rata-ratanya.

### Rumus CER

```
CER = (S + D + I) / N
```

- `S` = jumlah karakter substitusi (salah)
- `D` = jumlah karakter yang dihapus
- `I` = jumlah karakter yang disisipkan
- `N` = jumlah karakter pada ground truth

Perbandingan dilakukan setelah normalisasi (huruf besar, tanpa spasi/simbol).

---

## 2. Persiapan Lingkungan

### a. Install Python & dependency

Pastikan Python 3.10+ terpasang, lalu:

```powershell
# (opsional) buat virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# install dependency
pip install -r requirements.txt
```

### b. Setup LM Studio (langkah per langkah)

1. Unduh dan install **LM Studio**: https://lmstudio.ai
2. **Download model VLM (vision)**. Buka tab **Search / Discover** (ikon kaca
   pembesar), lalu cari & unduh salah satu model yang **mendukung input gambar**:
   - `gemma-4-e4b` (Gemma, ~6.3 GB) — support image input, boleh dipakai.
   - `qwen2-vl-2b-instruct` (ringan, cepat) — **direkomendasikan untuk OCR**.
   - `llava-v1.5-7b` atau `bakllava`.

   > Pastikan model punya ikon/label **vision** (mata / "V" / "Supports image
   > input"). Model teks biasa (tanpa vision) TIDAK bisa membaca gambar.

3. **Load model.** Klik model yang sudah diunduh agar termuat ke memori.
4. **Nyalakan server.** Buka tab **Developer** (atau **Local Server**) →
   pilih model VLM → klik **Start Server**. Server jalan di
   `http://localhost:1234` (OpenAI-compatible).
5. **Catat nama/identifier model** yang muncul di panel server (mis.
   `gemma-4-e4b` atau `qwen2-vl-2b-instruct`). Nama itu yang dipakai di opsi
   `--model` saat menjalankan program.

> Uji cepat koneksi (opsional), pastikan server sudah "Start":
> ```powershell
> curl http://localhost:1234/v1/models
> ```

---

## 2.5 Menyiapkan Dataset & Ground Truth

Dataset sudah tersedia di repo ini, terbagi per split:

```
images/test/  (197 gambar)   labels/test/  (anotasi YOLO)
images/train/ (1530 gambar)  labels/train/
images/val/   (179 gambar)   labels/val/
```

Untuk pengujian OCR, gunakan folder **test**. Langkahnya:

1. **Bangun ground truth** dari label YOLO `labels/test` menjadi `labels.csv`:

```powershell
python build_ground_truth.py --labels-dir labels/test --classes classes.names --out labels.csv
```

   Ini menghasilkan `labels.csv` berisi kolom `filename,label`, contoh:

```csv
filename,label
test001_1,B9140BCD
test001_2,B2407UZO
```

   `plate_ocr.py` otomatis mencocokkan ground truth berdasarkan nama file gambar
   (dengan/atau tanpa ekstensi), jadi `test001_1.jpg` akan cocok dengan baris
   `test001_1` di CSV. (Karakter tanggal seperti `11-25` di bagian bawah plat
   tidak ikut karena tidak ada di anotasi.)

---

## 3. Menjalankan Program

Format dasar:

```powershell
python plate_ocr.py --images "PATH\KE\FOLDER\gambar" --labels labels.csv --model "gemma-4-e4b" --out results.csv
```

Contoh (gambar di `images/test`, ground truth dari `labels.csv`, uji 5 dulu):

```powershell
python plate_ocr.py --images "images\test" --labels labels.csv --model "gemma-4-e4b" --out results.csv --limit 5
```

> Ganti `--model` sesuai model yang di-Start di LM Studio (mis.
> `qwen2-vl-2b-instruct`). Jalankan tanpa `--limit` untuk memproses semua gambar.

### Opsi command-line

| Opsi         | Default                      | Keterangan                                            |
| ------------ | ---------------------------- | ----------------------------------------------------- |
| `--images`   | (wajib)                      | Folder dataset berisi gambar plat (folder `test`).    |
| `--labels`   | (auto-deteksi)               | File CSV/TXT ground truth. Kosong = ambil dari nama file. |
| `--model`    | `qwen2-vl-2b-instruct`       | Nama model VLM di LM Studio.                           |
| `--api-base` | `http://localhost:1234/v1`   | URL server LM Studio.                                 |
| `--out`      | `results.csv`                | File CSV hasil.                                       |
| `--limit`    | `0` (semua)                  | Batasi jumlah gambar (mis. `--limit 20` untuk uji cepat). |
| `--max-side` | `640`                        | Perkecil sisi terpanjang gambar (px) sebelum dikirim → lebih ringan/cepat. `0` = tanpa resize. |
| `--max-tokens` | `32`                       | Batas token jawaban model (plat pendek, 32 cukup).    |

> Tips: uji dulu dengan `--limit 5` untuk memastikan koneksi ke LM Studio bekerja
> sebelum memproses seluruh dataset.

### Ground truth

- Jika folder dataset punya file label (`labels.csv`, `_annotations.csv`, `gt.txt`,
  dll.) dengan kolom nama file + nomor plat, program otomatis memakainya.
- Jika tidak, ground truth diambil dari **nama file** (mis. `B1234XYZ.jpg` →
  `B1234XYZ`). Pastikan penamaan file sesuai, atau sediakan file label sendiri
  dengan `--labels`.

---

## 4. Contoh Output CSV

```csv
image,ground_truth,prediction,CER_score
B1234XYZ.jpg,B1234XYZ,B1234XYZ,0.0000
D5678AB.jpg,D5678AB,D567BAB,0.1429
```

Di akhir eksekusi, program menampilkan ringkasan: jumlah gambar, jumlah prediksi
tepat, dan **rata-rata CER**.

---

## 5. Struktur Proyek

```
AAS-computer-vision/
├── plate_ocr.py           # Program utama OCR (VLM) + evaluasi CER
├── build_ground_truth.py  # Ubah anotasi YOLO -> labels.csv (ground truth)
├── classes.names          # Daftar kelas karakter (0-9, A-Z)
├── images/{test,train,val}/   # Gambar plat per split
├── labels/{test,train,val}/   # Anotasi YOLO per karakter
├── requirements.txt       # Dependency Python
├── README.md              # Dokumentasi ini
├── .gitignore
├── labels.csv             # Dihasilkan build_ground_truth.py
└── results.csv            # Dihasilkan setelah run
```

---

## 6. Troubleshooting

- **Connection refused / timeout** → pastikan server LM Studio sudah **Start**
  dan berjalan di port 1234.
- **Model tidak menerima gambar** → pilih model *vision* (VLM), bukan model teks
  biasa.
- **Prediksi kosong / aneh** → coba model VLM lain atau perbesar `--max_tokens`
  di dalam kode; kualitas OCR sangat bergantung pada kemampuan model.
