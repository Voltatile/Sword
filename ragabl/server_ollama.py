"""Server Ollama khusus eksperimen, berjalan di Windows di port tersendiri.

Memakai program dan model yang sama dengan aplikasi Ollama, tetapi dengan pengaturan
yang dicatat dan tidak bergantung pada setelan aplikasinya.
"""
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from . import ollama
from .util import Galat

PORT = 11435  # sama dengan OLLAMA_URL di docker-compose.yml
ATUR = {
    "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_MAX_LOADED_MODELS": "1", "OLLAMA_NOPRUNE": "1",
    # Cache prompt lama bisa memakan RAM sampai 8 GB, dan besarnya jauh berbeda antar model.
    "LLAMA_ARG_CACHE_RAM": "0",
}


class ServerOllama:
    def __init__(self, path_log):
        self.path_log = Path(path_log)
        self._p = self._log = None

    def mulai(self, batas=60):
        program = shutil.which("ollama") or os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe")
        ollama.URL = f"http://127.0.0.1:{PORT}"
        try:
            ollama.versi()
        except Galat:
            pass
        else:
            raise Galat(f"Port {PORT} masih dipakai server Ollama sisa pengujian yang terputus. "
                        "Tutup proses `ollama serve` itu dari Task Manager, lalu ulangi.")
        self.path_log.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.path_log, "ab")
        try:
            self._p = subprocess.Popen(
                [program, "serve"], env={**os.environ, **ATUR, "OLLAMA_HOST": f"127.0.0.1:{PORT}"},
                stdin=subprocess.DEVNULL, stdout=self._log, stderr=subprocess.STDOUT)
        except FileNotFoundError:
            raise Galat("Ollama tidak ditemukan. Pasang Ollama dulu.")
        akhir = time.monotonic() + batas
        while True:
            try:
                return ollama.versi()
            except Galat:
                if self._p.poll() is not None or time.monotonic() > akhir:
                    raise Galat(f"Server Ollama untuk eksperimen gagal menyala. Lihat {self.path_log}")
                time.sleep(0.5)

    def lapisan_gpu(self):
        """Jumlah lapisan model terakhir yang masuk GPU, misalnya ["25/36"]. Ditentukan Ollama dari VRAM bebas."""
        with open(self.path_log, "rb") as f:
            f.seek(max(0, self.path_log.stat().st_size - 20_000_000))
            isi = f.read().decode("utf-8", "replace")
        return re.findall(r"offloaded (\d+/\d+) layers to GPU", isi[isi.rfind("starting llama-server"):])

    def selesai(self):
        if self._p and self._p.poll() is None:
            # /T: proses llama-server miliknya ikut ditutup.
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(self._p.pid)], capture_output=True)
            self._p.wait(30)
        if self._log:
            self._log.close()
