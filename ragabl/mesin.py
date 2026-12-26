"""Keadaan laptop dilihat dari Windows. Dari dalam kontainer hanya RAM milik WSL yang terlihat."""
import ctypes
import subprocess
import threading
import time

from .util import Galat


class _StatusMemori(ctypes.Structure):
    _fields_ = [("ukuran", ctypes.c_ulong), ("beban", ctypes.c_ulong)] + [
        (n, ctypes.c_ulonglong) for n in ("total", "bebas", "total_halaman", "bebas_halaman",
                                          "total_virtual", "bebas_virtual", "bebas_tambahan")]


def ram_gb():
    """(bebas, total) RAM Windows dalam GB."""
    s = _StatusMemori(ukuran=ctypes.sizeof(_StatusMemori))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        raise Galat("Tidak bisa membaca RAM Windows.")
    return round(s.bebas / 2**30, 2), round(s.total / 2**30, 2)


def vram_terpakai_mb():
    """VRAM terpakai menurut nvidia-smi, 0 bila tidak ada GPU NVIDIA.

    Gagal membaca tidak dianggap 0, supaya pengaman tidak lolos diam-diam.

    `size_vram` dari Ollama tidak dipakai karena bisa salah: pada CPU dengan AMX
    nilainya terisi walaupun komputernya tidak punya GPU.
    """
    for _ in range(3):
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=30)
        except FileNotFoundError:
            return 0
        except subprocess.TimeoutExpired:
            continue
        if "No devices" in r.stdout + r.stderr:
            return 0
        if r.returncode == 0 and r.stdout.strip().replace("\n", "").isdigit():
            return sum(int(x) for x in r.stdout.split())
    raise Galat("nvidia-smi tidak bisa membaca VRAM.")


class PemantauGpu:
    """Mencatat daya dan suhu GPU sejak mulai() sampai selesai().

    Ini data pendukung, jadi kegagalannya tidak menghentikan pengujian: hasilnya None.
    Satu proses nvidia-smi dibiarkan menyala, karena lebih ringan daripada memanggilnya berulang kali.
    """
    PERINTAH = ["nvidia-smi", "--query-gpu=power.draw,temperature.gpu,utilization.gpu,clocks.sm,"
                "clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown",
                "--format=csv,noheader,nounits", "-lms", "500"]

    def __init__(self, perintah=None):
        self.baris = []
        self._perintah = perintah or self.PERINTAH
        self._proses = self._utas = None

    def mulai(self):
        self._awal = time.monotonic()
        try:
            self._proses = subprocess.Popen(self._perintah, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                            stderr=subprocess.DEVNULL, text=True)
        except OSError:
            return
        self._utas = threading.Thread(target=lambda: self.baris.extend(self._proses.stdout), daemon=True)
        self._utas.start()

    def batal(self):
        if self._proses:
            self._proses.terminate()

    def selesai(self):
        detik = time.monotonic() - self._awal
        self.batal()
        if self._utas:
            self._utas.join(10)
        return ringkas_gpu(self.baris, detik)


def ringkas_gpu(baris, detik):
    """Rangkum keluaran nvidia-smi. Baris yang tidak lengkap dilewati."""
    angka, panas = [], []
    for b in baris:
        kolom = [x.strip() for x in b.split(",")]
        try:
            daya, suhu, pakai, clock = (float(x) for x in kolom[:4])
        except ValueError:
            continue
        angka.append((daya, suhu, pakai, clock))
        panas.append("Active" in kolom[4:])
    if not angka:
        return None
    daya, suhu, pakai, clock = zip(*angka)
    n = len(angka)
    return {"detik": detik, "sampel": n, "daya_w": sum(daya) / n, "suhu_awal_c": suhu[0], "suhu_maks_c": max(suhu),
            "clock_mhz": sum(clock) / n, "pakai_%": sum(pakai) / n, "melambat_karena_panas_%": 100 * sum(panas) / n}


def keadaan():
    return {"ram_bebas_gb": ram_gb()[0], "vram_terpakai_mb": vram_terpakai_mb()}


def tunggu_longgar(batas, sabar=900, jeda=15):
    """Kembalikan keadaan laptop bila cukup longgar, atau berhenti bila tetap sibuk.

    Menunggu dulu karena RAM bekas database atau model sebelumnya baru
    dikembalikan WSL ke Windows setelah beberapa menit.
    """
    akhir = time.monotonic() + sabar
    vram_lalu = None
    while True:
        k = keadaan()
        if k["ram_bebas_gb"] >= batas["ram_bebas_gb"] and k["vram_terpakai_mb"] <= batas["vram_terpakai_mb"]:
            # Model yang baru dilepas bisa masih menempati VRAM sesaat, jadi tunggu sampai angkanya tetap.
            if vram_lalu is not None and abs(k["vram_terpakai_mb"] - vram_lalu) < 50:
                return k
            vram_lalu = k["vram_terpakai_mb"]
            if time.monotonic() < akhir:
                time.sleep(min(1, jeda))
                continue
            return k
        if time.monotonic() >= akhir:
            raise Galat(
                f"Laptop sedang sibuk: RAM bebas {k['ram_bebas_gb']} GB (minimal {batas['ram_bebas_gb']}), "
                f"VRAM dipakai aplikasi lain {k['vram_terpakai_mb']} MB (maksimal {batas['vram_terpakai_mb']}).\n"
                "Tutup browser dan aplikasi berat, lalu jalankan lagi perintah yang sama.")
        print(f"menunggu laptop longgar: RAM bebas {k['ram_bebas_gb']} GB, VRAM terpakai "
              f"{k['vram_terpakai_mb']} MB", flush=True)
        time.sleep(jeda)
