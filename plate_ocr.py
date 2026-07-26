"""
OCR Plat Nomor Kendaraan menggunakan Visual Language Model (VLM) via LM Studio.

Alur program:
  1. Membaca gambar plat nomor dari folder dataset (folder "test").
  2. Mengambil ground truth (nomor plat sebenarnya) dari file label atau nama file.
  3. Mengirim setiap gambar ke LM Studio (model multimodal seperti llava/qwen2-vl)
     dengan prompt OCR melalui OpenAI-compatible API (http://localhost:1234/v1).
  4. Menyimpan hasil prediksi ke CSV: image, ground_truth, prediction, CER_score.
  5. Menghitung Character Error Rate (CER) untuk tiap gambar dan rata-ratanya.

CER = (S + D + I) / N
  S = jumlah karakter substitusi
  D = jumlah karakter yang dihapus
  I = jumlah karakter yang disisipkan
  N = jumlah karakter pada ground truth

Referensi: https://lmstudio.ai/docs/python/llm-prediction/image-input

Mata Kuliah: Computer Vision (RE604) - Teknik Robotika
"""

import argparse
import base64
import csv
import os
import re
import sys
import time
from pathlib import Path

import requests

try:
    from PIL import Image  # Pillow: untuk memperkecil gambar (opsional).
    import io
    _HAS_PIL = True
except Exception:  # noqa: BLE001
    _HAS_PIL = False

# Ekstensi gambar yang didukung LM Studio server (JPEG, PNG, WebP).
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

PROMPT = (
    "This image shows an Indonesian vehicle license plate. "
    "Read ONLY the main plate number (the large letters and digits on the main line). "
    "Ignore the small expiry date at the bottom (for example 11-25). "
    "Respond with only the plate number, uppercase, no spaces, no other words."
)

# Pola plat Indonesia: 1-2 huruf wilayah + 1-4 angka + 1-3 huruf.
PLATE_RE = re.compile(r"[A-Z]{1,2}\s?\d{1,4}\s?[A-Z]{0,3}")


# --------------------------------------------------------------------------- #
# 1. Character Error Rate (CER)
# --------------------------------------------------------------------------- #
def levenshtein(ref: str, hyp: str):
    """Hitung jarak edit (Levenshtein) beserta rincian S, D, I.

    Mengembalikan tuple (substitusi, penghapusan, penyisipan, total_distance).
    ref = ground truth, hyp = prediksi.
    """
    n, m = len(ref), len(hyp)

    # dp[i][j] = jarak edit antara ref[:i] dan hyp[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,        # penghapusan
                dp[i][j - 1] + 1,        # penyisipan
                dp[i - 1][j - 1] + cost  # substitusi / cocok
            )

    # Backtrack untuk memisahkan S, D, I
    i, j = n, m
    S = D = I = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            S += 1
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            D += 1
            i -= 1
        else:
            I += 1
            j -= 1

    return S, D, I, dp[n][m]


def normalize_plate(text: str) -> str:
    """Normalisasi teks plat: huruf besar, hanya alfanumerik (buang spasi/simbol)."""
    if text is None:
        return ""
    text = text.upper()
    text = re.sub(r"[^A-Z0-9]", "", text)
    return text


def compute_cer(ground_truth: str, prediction: str) -> float:
    """Hitung CER = (S + D + I) / N pada teks yang sudah dinormalisasi."""
    gt = normalize_plate(ground_truth)
    pred = normalize_plate(prediction)

    n = len(gt)
    if n == 0:
        # Jika ground truth kosong: 0 bila prediksi juga kosong, selain itu 1.
        return 0.0 if len(pred) == 0 else 1.0

    S, D, I, _ = levenshtein(gt, pred)
    return (S + D + I) / n


# --------------------------------------------------------------------------- #
# 2. Ground truth loader
# --------------------------------------------------------------------------- #
def load_label_map(images_dir: Path, labels_path: str | None) -> dict:
    """Muat mapping {nama_file_gambar: nomor_plat} dari file label bila ada.

    Mendukung file CSV dengan kolom (filename/image, label/plate/text/plate_number),
    atau file .txt berisi 'namafile,plat' per baris. Bila tidak ada, kembalikan {}.
    """
    candidates = []
    if labels_path:
        candidates.append(Path(labels_path))
    # Auto-deteksi file label umum di dalam folder gambar.
    for name in ("labels.csv", "label.csv", "_annotations.csv",
                 "annotations.csv", "gt.csv", "labels.txt", "gt.txt"):
        candidates.append(images_dir / name)

    for path in candidates:
        if not path.exists():
            continue
        mapping = {}
        try:
            if path.suffix.lower() == ".csv":
                with open(path, newline="", encoding="utf-8-sig") as f:
                    reader = csv.DictReader(f)
                    fields = [c.lower() for c in (reader.fieldnames or [])]
                    fname_key = _pick(fields, ["filename", "image", "file", "img", "name"])
                    label_key = _pick(fields, ["label", "plate", "plate_number",
                                               "text", "ground_truth", "gt", "number"])
                    if fname_key is None or label_key is None:
                        continue
                    # Peta balik ke nama kolom asli (case-insensitive)
                    orig = {c.lower(): c for c in reader.fieldnames}
                    for row in reader:
                        fn = row[orig[fname_key]].strip()
                        lb = row[orig[label_key]].strip()
                        base = os.path.basename(fn)
                        mapping[base] = lb
                        # Simpan juga versi stem (tanpa ekstensi) agar cocok
                        # meski ekstensi gambar berbeda dari yang ada di CSV.
                        mapping.setdefault(Path(base).stem, lb)
            else:  # .txt
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        parts = re.split(r"[,\t;]", line, maxsplit=1)
                        if len(parts) == 2:
                            base = os.path.basename(parts[0].strip())
                            lb = parts[1].strip()
                            mapping[base] = lb
                            mapping.setdefault(Path(base).stem, lb)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] Gagal membaca label {path}: {exc}", file=sys.stderr)
            continue

        if mapping:
            print(f"[info] Ground truth dimuat dari file label: {path} "
                  f"({len(mapping)} entri)")
            return mapping

    print("[info] Tidak ada file label ditemukan. "
          "Ground truth akan diambil dari nama file gambar.")
    return {}


def _pick(fields, options):
    for opt in options:
        if opt in fields:
            return opt
    return None


def ground_truth_from_filename(filename: str) -> str:
    """Ambil ground truth dari nama file.

    Contoh: 'B1234XYZ.jpg' -> 'B1234XYZ'
            'B 1234 XYZ_1.png' -> 'B1234XYZ'
    Membuang ekstensi dan suffix indeks seperti '_1', '(1)'.
    """
    stem = Path(filename).stem
    stem = re.sub(r"[\s_\-]*\(?\d+\)?$", "", stem) if re.search(r"[_\-]\d+$", stem) else stem
    return stem


# --------------------------------------------------------------------------- #
# 3. LM Studio inference (OpenAI-compatible API)
# --------------------------------------------------------------------------- #
def encode_image_base64(image_path: Path, max_side: int = 640) -> str:
    """Encode gambar ke data URL base64.

    Bila Pillow tersedia dan sisi terpanjang > max_side, gambar diperkecil
    (dan dikirim sebagai JPEG) agar token gambar lebih sedikit -> proses lebih
    ringan & cepat. Bila Pillow tidak ada, gambar dikirim apa adanya.
    """
    if _HAS_PIL and max_side and max_side > 0:
        try:
            with Image.open(image_path) as im:
                im = im.convert("RGB")
                w, h = im.size
                if max(w, h) > max_side:
                    scale = max_side / float(max(w, h))
                    im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))))
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=90)
                data = base64.b64encode(buf.getvalue()).decode("utf-8")
                return f"data:image/jpeg;base64,{data}"
        except Exception:  # noqa: BLE001
            pass  # fallback ke pengiriman file asli

    mime = "image/jpeg"
    ext = image_path.suffix.lower()
    if ext == ".png":
        mime = "image/png"
    elif ext == ".webp":
        mime = "image/webp"
    data = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{data}"


def clean_prediction(text: str) -> str:
    """Ambil bagian yang paling mirip nomor plat dari output model."""
    if not text:
        return ""
    up = text.upper()
    matches = PLATE_RE.findall(up)
    if matches:
        # Pilih kandidat dengan karakter alfanumerik terbanyak.
        best = max(matches, key=lambda m: len(re.sub(r"[^A-Z0-9]", "", m)))
        return best.strip()
    # Tidak ada pola plat -> pakai baris pertama yang tidak kosong.
    for line in up.splitlines():
        if line.strip():
            return line.strip()
    return ""


def predict_plate(api_base: str, model: str, image_path: Path,
                  timeout: int = 120, max_tokens: int = 32,
                  max_side: int = 640) -> str:
    """Kirim gambar ke LM Studio dan kembalikan teks prediksi plat."""
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url",
                     "image_url": {"url": encode_image_base64(image_path, max_side)}},
                ],
            }
        ],
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"]["content"]
    return clean_prediction(content.strip())


# --------------------------------------------------------------------------- #
# 4. Main
# --------------------------------------------------------------------------- #
def find_images(images_dir: Path):
    files = [p for p in sorted(images_dir.rglob("*"))
             if p.suffix.lower() in IMAGE_EXTS]
    return files


def main():
    parser = argparse.ArgumentParser(
        description="OCR plat nomor via VLM di LM Studio.")
    parser.add_argument("--images", required=True,
                        help="Folder dataset (folder 'test') berisi gambar plat.")
    parser.add_argument("--labels", default=None,
                        help="(Opsional) file CSV/TXT berisi ground truth. "
                             "Jika kosong, ground truth diambil dari nama file.")
    parser.add_argument("--model", default="qwen2-vl-2b-instruct",
                        help="Nama/identifier model VLM di LM Studio "
                             "(mis. llava, bakllava, qwen2-vl-2b-instruct).")
    parser.add_argument("--api-base", default="http://localhost:1234/v1",
                        help="Base URL server LM Studio (OpenAI-compatible).")
    parser.add_argument("--out", default="results.csv",
                        help="Path file CSV hasil.")
    parser.add_argument("--limit", type=int, default=0,
                        help="Batasi jumlah gambar yang diproses (0 = semua).")
    parser.add_argument("--max-side", type=int, default=640,
                        help="Perkecil sisi terpanjang gambar ke nilai ini (px) "
                             "sebelum dikirim, agar lebih ringan. 0 = jangan resize.")
    parser.add_argument("--max-tokens", type=int, default=32,
                        help="Batas token jawaban model (plat pendek, 32 cukup).")
    args = parser.parse_args()

    images_dir = Path(args.images)
    if not images_dir.exists():
        sys.exit(f"[error] Folder dataset tidak ditemukan: {images_dir}")

    images = find_images(images_dir)
    if not images:
        sys.exit(f"[error] Tidak ada gambar (jpg/png/webp) di: {images_dir}")

    if args.limit and args.limit > 0:
        images = images[:args.limit]

    label_map = load_label_map(images_dir, args.labels)

    print(f"[info] Model         : {args.model}")
    print(f"[info] LM Studio API  : {args.api_base}")
    print(f"[info] Jumlah gambar  : {len(images)}")
    print(f"[info] Output CSV     : {args.out}\n")

    rows = []
    total_cer = 0.0
    ok = 0

    for idx, img in enumerate(images, 1):
        fname = img.name
        gt = (label_map.get(fname)
              or label_map.get(img.stem)
              or ground_truth_from_filename(fname))

        try:
            t0 = time.time()
            pred = predict_plate(args.api_base, args.model, img,
                                 max_tokens=args.max_tokens, max_side=args.max_side)
            dt = time.time() - t0
        except Exception as exc:  # noqa: BLE001
            print(f"[{idx}/{len(images)}] {fname} -> ERROR: {exc}")
            pred = ""
            dt = 0.0

        cer = compute_cer(gt, pred)
        total_cer += cer
        ok += 1

        rows.append({
            "image": fname,
            "ground_truth": gt,
            "prediction": pred,
            "CER_score": f"{cer:.4f}",
        })

        print(f"[{idx}/{len(images)}] {fname} | GT={gt} | "
              f"Pred={pred} | CER={cer:.3f} | {dt:.1f}s")

    # Simpan CSV
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image", "ground_truth", "prediction", "CER_score"])
        writer.writeheader()
        writer.writerows(rows)

    mean_cer = total_cer / ok if ok else 0.0
    exact = sum(1 for r in rows if float(r["CER_score"]) == 0.0)

    print("\n===================== RINGKASAN =====================")
    print(f"Total gambar diproses : {ok}")
    print(f"Prediksi tepat (CER=0): {exact} ({exact / ok * 100:.1f}%)")
    print(f"Rata-rata CER         : {mean_cer:.4f}")
    print(f"Hasil disimpan ke     : {args.out}")
    print("=====================================================")


if __name__ == "__main__":
    main()
