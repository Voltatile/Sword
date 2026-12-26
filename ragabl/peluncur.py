"""Bagian yang berjalan di Windows: menjalankan program di kontainer dan melayani permintaannya."""
import json
import socket
import subprocess
from pathlib import Path

from . import host, kontainer, lingkungan, mesin
from .server_ollama import ServerOllama
from .util import AKAR, Galat

# Tahap yang hasilnya bergantung pada lingkungan, jadi lingkungannya dicatat.
MENGUKUR = {"semua", "cari", "jawab", "laju"}
PORT_KUNCI = 11436


class Pelayan:
    """Setiap metode publik adalah satu permintaan yang boleh dikirim program."""

    def __init__(self, cfg, server=None):
        self._batas = cfg["pengaman"]
        self._server = server
        self._pantau = self._pantau_gpu = None

    def longgar(self):
        kontainer.kosongkan_cache()
        return mesin.tunggu_longgar(self._batas)

    def vram(self):
        return mesin.vram_terpakai_mb()

    def ram_bebas(self):
        return mesin.ram_gb()[0]

    def lapisan_gpu(self):
        return self._server.lapisan_gpu()

    def nyalakan(self, db):
        kontainer.nyalakan(db)

    def matikan(self):
        self.pantau_selesai()
        kontainer.matikan_database()

    def log(self, db):
        return kontainer.log(db)

    def ram(self, db):
        return kontainer.ram_mb(db)

    def disk(self, db):
        return kontainer.disk(db)

    def pantau_gpu_mulai(self):
        self._pantau_gpu = mesin.PemantauGpu()
        self._pantau_gpu.mulai()

    def pantau_gpu_selesai(self):
        pantau, self._pantau_gpu = self._pantau_gpu, None
        return pantau.selesai() if pantau else None

    def pantau_mulai(self, db):
        self._pantau = kontainer.PemantauRam(db)
        self._pantau.mulai()

    def pantau_selesai(self):
        pantau, self._pantau = self._pantau, None
        return pantau.selesai() if pantau else None

    def _hentikan_pantau(self):
        """Dipakai saat program sudah berhenti, jadi galat pencatatannya tidak penting lagi."""
        for pantau in (self._pantau, self._pantau_gpu):
            if pantau:
                pantau.batal()

    def _layani(self, pesan):
        nama = pesan["minta"]
        if nama.startswith("_") or not hasattr(self, nama):
            return {"galat": f"Permintaan tidak dikenal: {nama}"}
        try:
            return {"hasil": getattr(self, nama)(**pesan["arg"])}
        except Galat as e:
            return {"galat": str(e)}


def _jalur_config(path):
    """Path config seperti yang terlihat dari dalam kontainer."""
    try:
        return "config/" + Path(path).resolve().relative_to(AKAR / "config").as_posix()
    except ValueError:
        raise Galat(f"Config harus berada di folder {AKAR / 'config'}")


def _kunci():
    """Hanya satu pengujian boleh berjalan. Soket dilepas Windows sendiri saat proses mati, apa pun sebabnya."""
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", PORT_KUNCI))
    except OSError:
        s.close()
        raise Galat("Masih ada pengujian lain yang berjalan. Tunggu sampai selesai, atau hentikan dengan Ctrl+C.")
    return s


def jalankan(tahap, path_config, cfg):
    """Jalankan satu tahap (atau semua) di kontainer. Mengembalikan kode keluar program."""
    config = _jalur_config(path_config)
    server = None
    with _kunci():
        try:
            kontainer.bersihkan()
            image = kontainer.siapkan_program()
            if tahap in MENGUKUR or tahap == "embed":
                server = ServerOllama(cfg["dir_hasil"] / "ollama.log")
                server.mulai()
            if tahap in MENGUKUR:
                lingkungan.catat(cfg, tahap, image)
            kode = _hubungkan(kontainer.perintah_program(tahap, "--config", config), Pelayan(cfg, server))
        finally:
            if server:
                server.selesai()
    if kode == 137:
        print("\nProgram dihentikan paksa, kemungkinan karena kehabisan RAM di dalam kontainer.", flush=True)
    return kode


def _hubungkan(perintah, pelayan):
    p = subprocess.Popen(perintah, cwd=AKAR, env=kontainer.lingkungan_proses(), text=True, encoding="utf-8",
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        for baris in p.stdout:
            if not baris.startswith(host.TANDA):
                print(baris, end="", flush=True)
                continue
            balasan = pelayan._layani(json.loads(baris[len(host.TANDA):]))
            try:
                p.stdin.write(json.dumps(balasan) + "\n")
                p.stdin.flush()
            except OSError:
                break  # program sudah mati; kode keluarnya dibaca di bawah
        return p.wait()
    finally:
        if p.poll() is None:
            p.terminate()
        pelayan._hentikan_pantau()
        kontainer.bersihkan()
