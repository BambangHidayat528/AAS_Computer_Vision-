"""
Membangun ground truth (nomor plat) dari anotasi YOLO menjadi satu file CSV.

Dataset Indonesian License Plate menyimpan anotasi per-karakter dalam format YOLO:
setiap baris = "class_id x_center y_center width height" (koordinat ternormalisasi).
Nama kelas (0-9, A-Z) ada di file classes.names.

Skrip ini membaca setiap file label (mis. labels/val/val100_1.txt), mengurutkan
karakter berdasarkan posisi (baris atas->bawah, lalu kiri->kanan), lalu menyusun
string nomor plat. Hasilnya ditulis ke CSV dengan kolom: filename,label sehingga
bisa dipakai sebagai ground truth oleh plate_ocr.py (opsi --labels).

Contoh:
  python build_ground_truth.py --labels-dir labels/val --classes classes.names --out labels.csv
"""

import argparse
import csv
from pathlib import Path


def load_classes(classes_path: Path) -> list[str]:
    """Muat daftar nama kelas (indeks baris = class_id)."""
    with open(classes_path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() != ""]


def parse_label_file(label_path: Path, classes: list[str], row_tol: float = 0.15) -> str:
    """Ubah satu file label YOLO menjadi string nomor plat.

    Karakter dikelompokkan per baris berdasarkan y_center (toleransi row_tol),
    baris diurutkan dari atas ke bawah, dan di dalam baris diurutkan kiri->kanan.
    """
    chars = []  # (y_center, x_center, karakter)
    with open(label_path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            x_center = float(parts[1])
            y_center = float(parts[2])
            if 0 <= cls_id < len(classes):
                chars.append((y_center, x_center, classes[cls_id]))

    if not chars:
        return ""

    # Kelompokkan menjadi baris berdasarkan kedekatan y_center.
    chars.sort(key=lambda c: c[0])
    rows: list[list[tuple[float, float, str]]] = []
    for ch in chars:
        placed = False
        for row in rows:
            if abs(row[0][0] - ch[0]) <= row_tol:
                row.append(ch)
                placed = True
                break
        if not placed:
            rows.append([ch])

    # Urutkan baris atas->bawah, tiap baris kiri->kanan, lalu gabungkan.
    rows.sort(key=lambda r: sum(c[0] for c in r) / len(r))
    plate = ""
    for row in rows:
        row.sort(key=lambda c: c[1])
        plate += "".join(c[2] for c in row)
    return plate


def main():
    parser = argparse.ArgumentParser(
        description="Bangun ground truth CSV dari anotasi YOLO plat nomor.")
    parser.add_argument("--labels-dir", default="labels/val",
                        help="Folder berisi file label YOLO (.txt).")
    parser.add_argument("--classes", default="classes.names",
                        help="File daftar nama kelas (0-9, A-Z).")
    parser.add_argument("--out", default="labels.csv",
                        help="File CSV hasil (kolom: filename,label).")
    parser.add_argument("--img-ext", default="",
                        help="(Opsional) ekstensi gambar untuk kolom filename, "
                             "mis. '.jpg'. Kosong = simpan tanpa ekstensi (stem).")
    args = parser.parse_args()

    classes_path = Path(args.classes)
    labels_dir = Path(args.labels_dir)
    if not classes_path.exists():
        raise SystemExit(f"[error] File classes tidak ditemukan: {classes_path}")
    if not labels_dir.exists():
        raise SystemExit(f"[error] Folder label tidak ditemukan: {labels_dir}")

    classes = load_classes(classes_path)
    label_files = sorted(labels_dir.glob("*.txt"))
    if not label_files:
        raise SystemExit(f"[error] Tidak ada file .txt di: {labels_dir}")

    rows = []
    for lf in label_files:
        plate = parse_label_file(lf, classes)
        name = lf.stem + args.img_ext
        rows.append({"filename": name, "label": plate})

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "label"])
        writer.writeheader()
        writer.writerows(rows)

    contoh = ", ".join(f"{r['filename']}={r['label']}" for r in rows[:5])
    print(f"[info] {len(rows)} entri ground truth ditulis ke {args.out}")
    print(f"[info] Contoh: {contoh}")


if __name__ == "__main__":
    main()
