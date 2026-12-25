"""Membuat embedding korpus dan pertanyaan lewat Ollama, bisa dilanjutkan bila terputus."""
import json
import time

import numpy as np

from . import ollama
from .data import muat
from .util import Galat, sidik, tulis_json


def kunci_vektor(cfg):
    korpus, pertanyaan = muat(cfg)
    return sidik([cfg["embedding"]["model"], [c["teks"] for c in korpus], [q["pertanyaan"] for q in pertanyaan]])


def _dir(cfg):
    return cfg["dir_data"] / "embedding" / kunci_vektor(cfg)


def _norm(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def jalankan(cfg):
    korpus, pertanyaan = muat(cfg)
    d, e = _dir(cfg), cfg["embedding"]
    d.mkdir(parents=True, exist_ok=True)
    status = d / "selesai.json"
    n = len(korpus)
    selesai = json.loads(status.read_text())["selesai"] if status.exists() else 0
    if selesai < n:
        if selesai:
            peta = np.load(d / "korpus.npy", mmap_mode="r+")
        else:
            dim = len(ollama.embed(e["model"], ["tes"])[0])
            peta = np.lib.format.open_memmap(d / "korpus.npy", mode="w+", dtype=np.float32, shape=(n, dim))
        mulai, awal = time.perf_counter(), selesai
        while selesai < n:
            akhir = min(selesai + e["batch"], n)
            peta[selesai:akhir] = _norm(ollama.embed(e["model"], [c["teks"] for c in korpus[selesai:akhir]]))
            selesai = akhir
            if (selesai // e["batch"]) % 10 == 0 or selesai == n:
                peta.flush()
                tulis_json(status, {"selesai": selesai, "total": n})
                laju = (selesai - awal) / (time.perf_counter() - mulai)
                print(f"embedding {selesai}/{n} ({laju:.1f} chunk/detik, "
                      f"sisa {(n - selesai) / laju / 60:.0f} menit)", flush=True)
    if not (d / "pertanyaan.npy").exists():
        v = [ollama.embed(e["model"], [q["pertanyaan"]])[0] for q in pertanyaan]
        np.save(d / "pertanyaan.npy", _norm(v))
    ollama.lepas_semua()


def muat_vektor(cfg):
    d = _dir(cfg)
    if not (d / "pertanyaan.npy").exists():
        raise Galat("Embedding belum ada. Jalankan tahap embed dulu.")
    return np.load(d / "korpus.npy"), np.load(d / "pertanyaan.npy")
