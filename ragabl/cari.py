"""Tahap 1: jalankan pencarian di tiap database, satu per satu."""
import time

import numpy as np

from . import basisdata, kontainer
from .data import muat
from .embedding import muat_vektor
from .util import tulis_json, tulis_jsonl


def jalankan(cfg):
    korpus, pertanyaan = muat(cfg)
    vk, vp = muat_vektor(cfg)
    p = cfg["pencarian"]
    keluar = cfg["dir_hasil"] / "pencarian"

    # Acuan eksak selalu dihitung, walau faiss tidak dipilih di config.
    acuan = basisdata.Faiss(vk.shape[1], p["hnsw"])
    acuan.isi(vk)
    eksak = [{i for i, _ in acuan.cari(v, p["top_k"])} for v in vp]

    for nama in p["database"]:
        print(f"[{nama}] mulai", flush=True)
        kelas = basisdata.KELAS[nama]
        try:
            if kelas.layanan:
                kontainer.nyalakan(kelas.layanan)
            ukuran, temuan = _uji(kelas, vk, vp, p)
        finally:
            if kelas.layanan:
                kontainer.matikan_semua()

        baris = []
        for q, hasil, acu, ms in zip(pertanyaan, temuan, eksak, ukuran.pop("latensi_per_pertanyaan")):
            ids = [i for i, _ in hasil]
            emas = [r for r, i in enumerate(ids, 1) if korpus[i]["id"] in q["chunk_emas"]]
            baris.append({
                "qid": q["qid"], "chunk": [korpus[i]["id"] for i in ids],
                "skor": [round(s, 6) for _, s in hasil],
                "recall_eksak": len(acu & set(ids)) / len(acu),
                "hit": int(bool(emas)), "rr": 1 / emas[0] if emas else 0.0,
                "latensi_ms": ms,
            })
        ukuran.update(
            database=nama, jumlah_chunk=len(vk), dimensi=vk.shape[1], top_k=p["top_k"], hnsw=p["hnsw"],
            recall_eksak=float(np.mean([b["recall_eksak"] for b in baris])),
            hit=float(np.mean([b["hit"] for b in baris])),
            mrr=float(np.mean([b["rr"] for b in baris])),
        )
        tulis_jsonl(keluar / f"{nama}.jsonl", baris)
        tulis_json(keluar / f"{nama}.json", ukuran)
        print(f"[{nama}] recall terhadap eksak {ukuran['recall_eksak']:.3f}, hit {ukuran['hit']:.3f}, "
              f"p50 {ukuran['p50_ms']:.2f} ms, indeks {ukuran['detik_indeks']:.1f} s, "
              f"RAM {ukuran['ram_mb']} MB", flush=True)


def _uji(kelas, vk, vp, p):
    db = kelas(vk.shape[1], p["hnsw"])
    try:
        u = {}
        if kelas.layanan:
            u["ram_kosong_mb"] = kontainer.ram_mb(kelas.layanan)
            with kontainer.PemantauRam(kelas.layanan) as pantau:
                u["detik_isi"], u["detik_indeks"] = _isi_dan_indeks(db, vk)
            u["ram_puncak_mb"] = pantau.puncak
        else:
            u["detik_isi"], u["detik_indeks"] = _isi_dan_indeks(db, vk)
            u["ram_kosong_mb"], u["ram_puncak_mb"] = 0.0, round(vk.nbytes / 2**20, 1)
        if hasattr(db, "pakai_indeks") and not db.pakai_indeks(vp[0], p["top_k"]):
            raise RuntimeError("Database tidak memakai indeks HNSW untuk pencarian")

        for v in vp[:p["pemanasan"]]:
            db.cari(v, p["top_k"])
        waktu = np.empty((p["ulangan"], len(vp)))
        for u_ke in range(p["ulangan"]):
            temuan = []
            for j, v in enumerate(vp):
                t = time.perf_counter()
                temuan.append(db.cari(v, p["top_k"]))
                waktu[u_ke, j] = (time.perf_counter() - t) * 1000
        u["p50_ms"], u["p95_ms"] = (float(x) for x in np.percentile(waktu, [50, 95]))
        u["latensi_per_pertanyaan"] = np.median(waktu, axis=0).round(3).tolist()
        u["ram_mb"] = kontainer.ram_mb(kelas.layanan) if kelas.layanan else u["ram_puncak_mb"]
        u["ram_puncak_mb"] = max(u["ram_puncak_mb"], u["ram_mb"])
        return u, temuan
    finally:
        db.tutup()


def _isi_dan_indeks(db, vk):
    a = time.perf_counter()
    db.isi(vk)
    b = time.perf_counter()
    db.bangun_indeks()
    return b - a, time.perf_counter() - b
