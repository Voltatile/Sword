"""Mengatur kontainer lewat docker compose. Hanya dipanggil dari Windows, oleh peluncur."""
import hashlib
import os
import re
import subprocess
import threading
import time

from .util import AKAR, Galat

DATABASE = ["qdrant", "pgvector", "milvus"]
# Folder data tiap database di dalam kontainernya.
FOLDER_DATA = {"qdrant": "/qdrant/storage", "pgvector": "/var/lib/postgresql", "milvus": "/var/lib/milvus"}
SEMUA_PROFIL = [x for p in [*DATABASE, "program"] for x in ("--profile", p)]


def tag_program():
    """Sidik berkas penentu isi image program. Berubah = image dibangun ulang."""
    h = hashlib.sha256()
    for nama in ("docker/program/Dockerfile", "requirements.lock.txt"):
        h.update((AKAR / nama).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def lingkungan_proses():
    return {**os.environ, "RAGABL_TAG": tag_program()}


def docker(*arg, periksa=True, batas=600):
    try:
        r = subprocess.run(["docker", *arg], cwd=AKAR, env=lingkungan_proses(),
                           capture_output=True, text=True, encoding="utf-8", timeout=batas)
    except FileNotFoundError:
        raise Galat("Perintah docker tidak ditemukan. Pasang Docker Desktop dulu.")
    except subprocess.TimeoutExpired:
        raise Galat(f"Docker tidak menjawab selama {batas} detik. Buka ulang Docker Desktop, lalu ulangi.")
    if periksa and r.returncode:
        raise Galat("docker gagal (Docker Desktop sudah dibuka?):\n" + r.stderr.strip()[-1500:])
    return r.stdout


def compose(*arg, **opsi):
    return docker("compose", *SEMUA_PROFIL, *arg, **opsi)


def nyalakan(nama):
    matikan_database()
    compose("up", "-d", nama)


def matikan_database():
    compose("rm", "--stop", "--force", "--volumes", *DATABASE)


def kosongkan_cache():
    """Buang cache berkas di mesin Docker (WSL). Hanya dipanggil saat semua database mati.

    Cache bekas database yang sudah mati bisa menahan beberapa GB RAM Windows. Dengan ini
    semua pengujian juga mulai dari cache yang sama-sama kosong.
    """
    perintah = ["wsl", "-d", "docker-desktop", "--exec", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"]
    pesan = ""
    for ke in range(3):
        if ke:
            time.sleep(20)  # gangguan sesaat jangan sampai menghentikan eksperimen semalaman
        try:
            r = subprocess.run(perintah, env={**os.environ, "WSL_UTF8": "1"}, stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        except FileNotFoundError:
            raise Galat("Perintah wsl tidak ditemukan. Docker Desktop harus memakai WSL 2.")
        except subprocess.TimeoutExpired:
            pesan = "tidak ada jawaban selama 120 detik"
            continue
        except OSError as e:  # misalnya Windows kehabisan memori saat membuat proses
            pesan = str(e)
            continue
        if r.returncode == 0:
            return
        pesan = (r.stderr + r.stdout).strip()[-500:]
    raise Galat(f"Cache mesin Docker gagal dikosongkan: {pesan}")


def bersihkan():
    """Hapus semua kontainer eksperimen, termasuk sisa dari proses yang terputus."""
    compose("down", "-v", "--remove-orphans")


def log(nama):
    return compose("logs", "--tail", "30", nama, periksa=False)


def siapkan_program():
    image = f"rag-ablasi-program:{tag_program()}"
    if not docker("image", "ls", "-q", image).strip():
        print(f"membangun image {image} (sekali saja)", flush=True)
        compose("build", "program", batas=None)
    return image


def perintah_program(*arg):
    return ["docker", "compose", *SEMUA_PROFIL, "run", "--rm", "-T", "program", "python", "-m", "ragabl", *arg]


def ram_mb(nama):
    idk = compose("ps", "-q", nama).strip()
    return urai_ram(docker("stats", "--no-stream", "--format", "{{.MemUsage}}", idk, periksa=False))


def urai_ram(teks):
    cocok = re.match(r"\s*([\d.]+)\s*([KMGT]?i?B)", teks)
    if not cocok:
        return None
    kali = {"B": 1 / 2**20, "KiB": 1 / 2**10, "MiB": 1, "GiB": 2**10, "TiB": 2**20}
    return round(float(cocok[1]) * kali[cocok[2]], 1)


def disk(nama):
    """Ukuran folder data sebuah database dalam MB, beserta rincian subfoldernya. None bila tidak terbaca."""
    folder = FOLDER_DATA[nama]
    # Tidak diperiksa: `du` juga gagal kalau ada berkas sementara yang terhapus saat dihitung.
    teks = compose("exec", "-T", nama, "du", "-k", "-d", "4", folder, periksa=False)
    ukuran = {}
    for b in teks.splitlines():
        kb, _, path = b.partition("\t")
        if kb.isdigit():
            ukuran[path.strip()] = round(int(kb) / 1024, 1)
    if folder not in ukuran:
        return None
    return {"mb": ukuran.pop(folder), "rincian": {k[len(folder) + 1:]: v for k, v in ukuran.items()}}


class PemantauRam:
    """Mencatat RAM tertinggi sebuah kontainer sejak mulai() sampai selesai()."""

    def __init__(self, nama):
        self.nama, self.puncak, self.galat = nama, 0.0, None
        self._selesai = threading.Event()
        self._utas = threading.Thread(target=self._jalan, daemon=True)

    def _jalan(self):
        while not self._selesai.is_set():
            try:
                self.puncak = max(self.puncak, ram_mb(self.nama) or 0)
            except Galat as e:
                self.galat = e
                return
            self._selesai.wait(0.5)

    def mulai(self):
        self._utas.start()

    def batal(self):
        self._selesai.set()

    def selesai(self):
        self._selesai.set()
        self._utas.join()
        if self.galat:
            raise Galat(f"RAM puncak {self.nama} gagal dicatat: {self.galat}")
        return self.puncak
