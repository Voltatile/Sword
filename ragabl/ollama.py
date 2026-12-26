"""Klien kecil untuk API Ollama."""
import os
import time

import requests

from .util import Galat

URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")


def _panggil(metode, jalur, isi=None, batas=1800):
    try:
        r = requests.request(metode, URL + jalur, json=isi, timeout=batas)
    except requests.ConnectionError:
        raise Galat(f"Ollama tidak bisa dihubungi di {URL}. Buka aplikasi Ollama dulu.")
    if r.status_code == 404 and isi:
        raise Galat(f"Model belum ada. Jalankan: ollama pull {isi['model']}")
    if not r.ok:
        raise Galat(f"Ollama menjawab {r.status_code}: {r.text[:500]}")
    return r.json()


def versi():
    return _panggil("GET", "/api/version", batas=10)["version"]


def model_terpasang():
    return {m["name"]: m for m in _panggil("GET", "/api/tags", batas=30)["models"]}


def embed(model, teks):
    # truncate=False: lebih baik gagal daripada diam-diam memotong isi chunk.
    # Ollama membuka koneksi baru untuk tiap teks. Pada korpus besar, port sementara Windows bisa habis
    # dan baru kosong lagi setelah beberapa menit, jadi tunggu (paling lama 5 menit) lalu ulangi.
    for sisa in range(10, -1, -1):
        try:
            return _panggil("POST", "/api/embed", {"model": model, "input": teks, "truncate": False})["embeddings"]
        except Galat as g:
            if "buffer space" not in str(g) or not sisa:
                raise
            print("port jaringan Windows habis, menunggu 30 detik", flush=True)
            time.sleep(30)


def chat(model, pesan, opsi):
    return _panggil("POST", "/api/chat", {
        "model": model, "messages": pesan, "stream": False,
        "think": False, "options": opsi, "keep_alive": "30m",
    })


def model_aktif():
    return _panggil("GET", "/api/ps", batas=30)["models"]


def lepas_semua():
    """Keluarkan semua model dari RAM/VRAM."""
    for m in model_aktif():
        _panggil("POST", "/api/generate", {"model": m["name"], "keep_alive": 0})
