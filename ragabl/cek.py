"""Memeriksa apakah laptop siap menjalankan eksperimen."""
import shutil
import subprocess

from . import ollama
from .util import AKAR, Galat


def jalankan(cfg):
    masalah = []

    def lapor(ok, teks, saran=""):
        print(("OK    " if ok else "GAGAL ") + teks + ("" if ok or not saran else f"\n      -> {saran}"))
        if not ok:
            masalah.append(teks)

    try:
        r = subprocess.run(["docker", "info", "--format", "{{.MemTotal}}"], capture_output=True, text=True, timeout=30)
        gb = int(r.stdout.strip()) / 2**30 if r.returncode == 0 else 0
        lapor(gb > 0, "Docker berjalan", "Buka Docker Desktop dan tunggu sampai siap")
        if gb and "milvus" in cfg["pencarian"]["database"]:
            lapor(gb >= 7.5, f"Memori untuk Docker {gb:.1f} GB",
                  "Milvus butuh 8 GB. Isi %UserProfile%\\.wslconfig dengan [wsl2] memory=10GB, lalu wsl --shutdown")
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        lapor(False, "Docker berjalan", "Pasang atau buka Docker Desktop")

    bebas = shutil.disk_usage(AKAR).free / 2**30
    lapor(bebas >= 15, f"Ruang kosong di disk proyek {bebas:.0f} GB", "Sediakan sekitar 15 GB")

    try:
        lapor(True, f"Ollama {ollama.versi()}")
        ada = ollama.model_terpasang()
        for m in [cfg["embedding"]["model"], *cfg["jawaban"]["model"]]:
            lapor(m in ada or f"{m}:latest" in ada, f"model {m}", f"ollama pull {m}")
    except Galat as e:
        lapor(False, "Ollama berjalan", str(e))
    if masalah:
        raise Galat(f"{len(masalah)} hal perlu dibereskan dulu.")
