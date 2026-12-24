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
