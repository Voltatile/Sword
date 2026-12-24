"""Menyalakan, mematikan, dan mengukur RAM kontainer database."""
import re
import subprocess
import threading
import time

from . import basisdata
from .util import AKAR, Galat

SEMUA_PROFIL = ["--profile", "qdrant", "--profile", "pgvector", "--profile", "milvus"]


def _compose(*arg, periksa=True):
    try:
        r = subprocess.run(["docker", "compose", *arg], cwd=AKAR, capture_output=True, text=True, encoding="utf-8")
    except FileNotFoundError:
        raise Galat("Perintah docker tidak ditemukan. Pasang Docker Desktop dulu.")
    if periksa and r.returncode:
        raise Galat("docker compose gagal (Docker Desktop sudah dibuka?):\n" + r.stderr.strip()[-1500:])
    return r.stdout


def nyalakan(nama, batas=300):
    matikan_semua()
    _compose("--profile", nama, "up", "-d", nama)
    akhir = time.monotonic() + batas
    while not basisdata.siap(nama):
        if time.monotonic() > akhir:
            log = _compose("--profile", nama, "logs", "--tail", "30", nama, periksa=False)
            raise Galat(f"{nama} tidak siap setelah {batas} detik. Log terakhir:\n{log}")
        time.sleep(1)


def matikan_semua():
    _compose(*SEMUA_PROFIL, "down", "-v")


def yang_menyala():
    return _compose(*SEMUA_PROFIL, "ps", "--services").split()


def ram_mb(nama):
    idk = _compose("--profile", nama, "ps", "-q", nama).strip()
    r = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", idk],
                       capture_output=True, text=True)
    return urai_ram(r.stdout)


def urai_ram(teks):
    cocok = re.match(r"\s*([\d.]+)\s*([KMGT]?i?B)", teks)
    if not cocok:
        return None
    kali = {"B": 1 / 2**20, "KiB": 1 / 2**10, "MiB": 1, "GiB": 2**10, "TiB": 2**20}
    return round(float(cocok[1]) * kali[cocok[2]], 1)


class PemantauRam:
    """Mencatat RAM tertinggi sebuah kontainer selama blok `with`."""

    def __init__(self, nama):
        self.nama, self.puncak = nama, 0.0
        self._selesai = threading.Event()
        self._utas = threading.Thread(target=self._jalan, daemon=True)

    def _jalan(self):
        while not self._selesai.is_set():
            self.puncak = max(self.puncak, ram_mb(self.nama) or 0)
            self._selesai.wait(0.5)

    def __enter__(self):
        self._utas.start()
        return self

    def __exit__(self, *_):
        self._selesai.set()
        self._utas.join()
