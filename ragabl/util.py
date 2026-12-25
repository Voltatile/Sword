import hashlib
import json
import os
from pathlib import Path

import yaml

AKAR = Path(__file__).resolve().parent.parent


class Galat(Exception):
    """Kesalahan yang pesannya cukup ditampilkan tanpa traceback."""


def baca_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["dir_data"] = AKAR / "data"
    cfg["dir_hasil"] = AKAR / "hasil" / cfg["nama"]
    return cfg


def sidik(objek):
    """Hash pendek yang stabil, dipakai untuk mengenali data atau konteks yang sama."""
    teks = json.dumps(objek, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(teks.encode("utf-8")).hexdigest()[:16]


def kondisi_rag(cfg):
    """Semua sumber konteks: tiap database, lalu tiap database dengan ef_search lain, misalnya "qdrant@16"."""
    p = cfg["pencarian"]
    # FAISS di sini pencarian eksak, jadi tidak punya ef_search.
    return p["database"] + [f"{db}@{ef}" for db in p["database"] if db != "faiss" for ef in p.get("ef_search_lain", [])]


def urutan_putaran(n, putaran):
    """Urutan n hal yang diuji di tiap putaran (rancangan Williams).

    Untuk n genap dan putaran = n, tiap hal mendapat setiap giliran tepat sekali dan
    tidak pernah didahului hal yang sama dua kali. Jadi laptop yang makin panas tidak
    merugikan salah satunya.
    """
    dasar = [0]
    for i in range(1, n):
        dasar.append((i + 1) // 2 if i % 2 else n - i // 2)
    return [[(x + p) % n for x in dasar] for p in range(putaran)]


def baca_ukuran(path, pengaturan):
    """Hasil pengukuran yang sudah ada, None bila belum. Gagal bila dibuat dengan pengaturan lain."""
    if not Path(path).exists():
        return None
    isi = json.loads(Path(path).read_text(encoding="utf-8"))
    if isi["pengaturan"] != pengaturan:
        raise Galat(f"Pengaturan berubah sejak {path} dibuat. "
                    f"Ganti `nama` di config, atau pindahkan folder {Path(path).parent}.")
    return isi


def baca_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(baris) for baris in f if baris.strip()]


def tulis_jsonl(path, baris):
    tulis_teks(path, "".join(json.dumps(b, ensure_ascii=False) + "\n" for b in baris))


def tulis_json(path, objek):
    tulis_teks(path, json.dumps(objek, ensure_ascii=False, indent=2) + "\n")


def tulis_teks(path, teks):
    """Tulis lewat berkas sementara supaya berkas lama tidak rusak bila proses terputus."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sementara = path.with_name(path.name + ".tmp")
    with open(sementara, "w", encoding="utf-8", newline="\n") as f:
        f.write(teks)
    os.replace(sementara, path)
