"""Tahap 4: ukur kecepatan tiap LLM dalam beberapa putaran dengan urutan model berbeda.

Dipisahkan dari tahap jawab karena tahap itu menjalankan tiap model sekali saja,
sehingga suhu laptop dan giliran bisa menguntungkan salah satu model.
"""
from . import host, ollama
from .data import muat
from .jawab import instruksi, muat_model, nama_berkas, opsi_model, pengaturan, tanya
from .util import Galat, baca_jsonl, baca_ukuran, sidik, tulis_json, urutan_putaran


def _soal(cfg):
    korpus, pertanyaan = muat(cfg)
    teks = {c["id"]: c["teks"] for c in korpus}
    acuan = cfg["pencarian"]["database"][0]
    path = cfg["dir_hasil"] / "pencarian" / f"{acuan}.jsonl"
    if not path.exists():
        raise Galat(f"Hasil pencarian {acuan} belum ada. Jalankan tahap cari dulu.")
    chunk = {b["qid"]: b["chunk"] for b in baca_jsonl(path)}
    # Pertanyaan sudah disampel acak di tahap data, jadi yang pertama pun acak.
    return [(q, [teks[c] for c in chunk[q["qid"]]]) for q in pertanyaan[:cfg["kecepatan"]["pertanyaan"]]]


def jalankan(cfg):
    soal = _soal(cfg)
    model = cfg["jawaban"]["model"]
    opsi = opsi_model(cfg)
    ciri = {"soal": sidik([[q["qid"], isi] for q, isi in soal]), "semua_model": model}
    for p, urut in enumerate(urutan_putaran(len(model), cfg["kecepatan"]["putaran"]), 1):
        for giliran, i in enumerate(urut, 1):
            m = model[i]
            path = cfg["dir_hasil"] / "laju" / f"{p}-{nama_berkas(m)}.json"
            atur = {**pengaturan(cfg, m), **ciri}
            if baca_ukuran(path, atur):
                print(f"[putaran {p}] {m} sudah diukur", flush=True)
                continue
            info = muat_model(cfg, m)
            host.minta("pantau_gpu_mulai")
            baris = [tanya(m, q, isi, opsi, instruksi(cfg)) for q, isi in soal]
            gpu = host.minta("pantau_gpu_selesai")
            tulis_json(path, {"pengaturan": atur, "model": m, "putaran": p, "giliran": giliran, **info,
                              "ram_bebas_akhir_gb": host.minta("ram_bebas"), "gpu": gpu, "baris": baris})
            print(f"[putaran {p}] {m} {token_per_detik(baris, 'tulis'):.1f} token/detik", flush=True)
    ollama.lepas_semua()


def token_per_detik(baris, jenis):
    """Kecepatan membaca prompt ("baca") atau menulis jawaban ("tulis")."""
    if jenis == "baca":
        token = sum(b["token_masuk"] - b["token_cache"] for b in baris)
    else:
        # Token pertama keluar dari proses membaca prompt, jadi waktunya tidak ada di detik_tulis.
        token = sum(max(0, b["token_keluar"] - 1) for b in baris)
    return token / max(1e-9, sum(b[f"detik_{jenis}"] for b in baris))
