"""Mencatat lingkungan pengujian ke lingkungan.json supaya bisa dilampirkan dan diulang orang lain."""
import json
import platform
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

from . import mesin, ollama, server_ollama
from .kontainer import DATABASE, compose, docker
from .util import AKAR, Galat, tulis_json


def _jalan(*perintah):
    try:
        r = subprocess.run(perintah, cwd=AKAR, capture_output=True, text=True, encoding="utf-8", timeout=30)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ""


def _nama_cpu():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        return platform.processor()


def _os_image(image):
    teks = docker("run", "--rm", "--network", "none", "--entrypoint", "cat", image, "/etc/os-release", periksa=False)
    cocok = re.search(r'^PRETTY_NAME="?([^"\n]+)', teks, re.M)
    return cocok[1] if cocok else "?"


def _layanan(isi, image=None):
    return {"image": image or isi["image"], "os": _os_image(image or isi["image"]), "cpu": isi.get("cpus"),
            "ram_gb": round(int(isi["mem_limit"]) / 2**30, 2) if "mem_limit" in isi else None}


def kumpulkan(cfg, tahap, image_program):
    layanan = json.loads(compose("config", "--format", "json"))["services"]
    d = json.loads(docker("info", "--format", "{{json .}}"))
    dipakai = [db for db in cfg["pencarian"]["database"] if db in DATABASE]
    with ThreadPoolExecutor() as ex:
        kerja = {db: ex.submit(_layanan, layanan[db]) for db in dipakai}
        kerja["program"] = ex.submit(_layanan, layanan["program"], image_program)
        kontainer = {k: v.result() for k, v in kerja.items()}
    kontainer["program"]["library"] = [
        b for b in (AKAR / "requirements.lock.txt").read_text(encoding="utf-8").splitlines() if not b.startswith("#")]
    terpasang = ollama.model_terpasang()
    model = {}
    for nama in [cfg["embedding"]["model"], *cfg["jawaban"]["model"]]:
        m = terpasang.get(nama) or terpasang.get(f"{nama}:latest")
        if m:
            model[nama] = {"digest": m["digest"], "kuantisasi": m["details"].get("quantization_level"),
                           "ukuran_mb": round(m["size"] / 2**20)}
    ubahan = _jalan("git", "status", "--porcelain")
    return {
        "laptop": {"os": platform.platform(), "cpu": _nama_cpu(), "ram_gb": mesin.ram_gb()[1],
                   "gpu": _jalan("nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader")},
        "docker": {"versi": d["ServerVersion"], "kernel": d["KernelVersion"], "cpu": d["NCPU"],
                   "ram_gb": round(d["MemTotal"] / 2**30, 1)},
        "kontainer": kontainer,
        "ollama": {"versi": ollama.versi(), "berjalan_di": "Windows",
                   "pengaturan": server_ollama.ATUR, "model": model},
        "kode": {tahap: {"commit": _jalan("git", "rev-parse", "HEAD"), "ada_perubahan_belum_commit": bool(ubahan)}},
    }


def catat(cfg, tahap, image_program):
    """Simpan lingkungan. Berhenti bila berbeda dari yang dipakai hasil sebelumnya di folder yang sama."""
    path = cfg["dir_hasil"] / "lingkungan.json"
    baru = kumpulkan(cfg, tahap, image_program)
    if path.exists():
        lama = json.loads(path.read_text(encoding="utf-8"))
        berubah = beda({**lama, "kode": {}}, baru)
        if berubah:
            raise Galat("Lingkungan berubah sejak hasil sebelumnya dibuat, jadi hasilnya tidak bisa dicampur:\n  "
                        + "\n  ".join(berubah) + "\nKembalikan seperti semula, atau ganti `nama` di config.")
        baru = gabung(lama, baru)
    tulis_json(path, baru)


def beda(lama, baru, jalur=""):
    """Daftar nilai yang berbeda. Yang hanya ada di salah satu (misalnya model tambahan) diabaikan."""
    if isinstance(lama, dict) and isinstance(baru, dict):
        return [x for k in lama if k in baru for x in beda(lama[k], baru[k], f"{jalur}.{k}" if jalur else k)]
    return [] if lama == baru else [f"{jalur}: {lama} -> {baru}"]


def gabung(lama, baru):
    if isinstance(lama, dict) and isinstance(baru, dict):
        return {**lama, **{k: gabung(lama[k], v) if k in lama else v for k, v in baru.items()}}
    return baru
