"""Penilaian manual: siapkan lembar untuk dua penilai, lalu hitung hasilnya setelah diisi."""
import csv
import random

import numpy as np

from .metrik import kappa
from .util import Galat, sidik, tulis_json

PENILAI = ("penilai_1", "penilai_2")


def jalankan(cfg, rinci):
    """Kembalikan bagian untuk ringkasan.md. `rinci` = semua baris jawaban.csv."""
    jumlah = cfg.get("penilaian_manual")
    if not jumlah:
        return []
    d = cfg["dir_hasil"] / "penilaian"
    lembar = {p: d / f"{p}.csv" for p in PENILAI}
    contoh = _contoh(rinci, jumlah, cfg["seed"])
    if not any(p.exists() for p in lembar.values()):
        for i, path in enumerate(lembar.values()):
            _tulis_lembar(path, contoh, cfg["seed"] + i)
        # Nama model dan database disimpan terpisah supaya penilai tidak mengetahuinya.
        tulis_json(d / "kunci.json", {_id(b): [b["model"], b["kondisi"], b["qid"], b["f1"]] for b in contoh})
    isi = [_baca_lembar(p) for p in lembar.values()]
    f1 = {_id(b): b["f1"] for b in contoh}
    if any(set(x) != set(f1) for x in isi):
        raise Galat(f"Isi {d} tidak cocok dengan jawaban sekarang. Pindahkan folder itu untuk membuat lembar baru.")
    terisi = [k for k in f1 if all(x[k] for x in isi)]
    if len(terisi) < len(f1):
        return ["## Penilaian manual",
                f"{len(terisi)} dari {len(f1)} jawaban sudah dinilai kedua penilai. Isi kolom `benar` di folder "
                "`penilaian/` dengan 1 (benar) atau 0 (salah), lalu jalankan lagi tahap ringkas."]
    a, b = ([x[k] for k in terisi] for x in isi)
    sepakat = float(np.mean([x == y for x, y in zip(a, b)]))
    k = kappa(a, b)
    pasti = [(int(x), f1[i]) for i, x, y in zip(terisi, a, b) if x == y]

    def rata(nilai):
        f = [s for n, s in pasti if n == nilai]
        return f"{np.mean(f):.3f} ({len(f)} jawaban)" if f else "tidak ada"
    return ["## Penilaian manual",
            f"{len(terisi)} jawaban, dua penilai. Sepakat {sepakat:.1%}, kappa Cohen "
            f"{'tidak bisa dihitung' if k is None else f'{k:.3f}'}. "
            f"Rata-rata F1 jawaban yang dinilai benar oleh keduanya: {rata(1)}; dinilai salah: {rata(0)}."]


def _id(b):
    # Diawali huruf supaya Excel tidak mengubah ID yang mirip angka, misalnya 12345e10.
    return "j" + sidik([b["model"], b["qid"], b["jawaban"]])


def _contoh(rinci, jumlah, seed):
    """Jumlah yang sama dari tiap LLM. Jawaban sama persis dari beberapa database hanya dinilai sekali."""
    per_model = {}
    for b in rinci:
        if b["kondisi"] != "tanpa_rag":
            per_model.setdefault(b["model"], {}).setdefault(_id(b), b)
    if not per_model:
        return []
    tiap = jumlah // len(per_model)
    rng = random.Random(seed)
    return [b for m in per_model.values() for b in rng.sample(list(m.values()), min(tiap, len(m)))]


def _tulis_lembar(path, contoh, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    baris = list(contoh)
    random.Random(seed).shuffle(baris)
    # utf-8-sig supaya Excel membaca hurufnya dengan benar.
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "pertanyaan", "jawaban_acuan", "jawaban_llm", "benar"])
        w.writerows([_id(b), b["pertanyaan"], b["acuan"], b["jawaban"], ""] for b in baris)


def _baca_lembar(path):
    if not path.exists():
        raise Galat(f"{path} tidak ada. Pindahkan folder {path.parent} untuk membuat lembar baru.")
    with open(path, encoding="utf-8-sig", newline="") as f:
        # Excel dengan setelan Indonesia menyimpan CSV dengan titik koma.
        pemisah = ";" if f.readline().startswith(("id;", '"id";')) else ","
        f.seek(0)
        hasil = {b["id"]: (b["benar"] or "").strip() for b in csv.DictReader(f, delimiter=pemisah)}
    salah = {v for v in hasil.values()} - {"", "0", "1"}
    if salah:
        raise Galat(f"Kolom benar di {path} hanya boleh berisi 1 atau 0, ditemukan: {sorted(salah)}")
    return hasil
