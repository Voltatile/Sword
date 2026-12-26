"""Tahap 1: jalankan pencarian di tiap database, satu per satu, dalam beberapa putaran."""
import os
import time

import numpy as np

from . import basisdata, host
from .data import muat
from .embedding import kunci_vektor, muat_vektor
from .util import Galat, baca_ukuran, tulis_json, tulis_jsonl, urutan_putaran

# Angka yang dirata-ratakan antar putaran.
UKURAN_CARI = ("recall_eksak", "hit", "mrr", "p50_ms", "p95_ms")
UKURAN = (*UKURAN_CARI, "detik_isi", "detik_indeks",
          "ram_kosong_mb", "ram_mb", "ram_puncak_mb", "disk_kosong_mb", "disk_mb")


def jalankan(cfg):
    korpus, pertanyaan = muat(cfg)
    vk, vp = muat_vektor(cfg)
    p = cfg["pencarian"]
    keluar = cfg["dir_hasil"] / "pencarian"
    atur = {"vektor": kunci_vektor(cfg), "semua_database": p["database"], "program": os.environ.get("RAGABL_TAG", ""),
            **{k: p[k] for k in ("top_k", "hnsw", "pemanasan", "ulangan")}}
    if p.get("ef_search_lain"):
        if min(p["ef_search_lain"]) < p["top_k"] or p["hnsw"]["ef_search"] in p["ef_search_lain"]:
            raise Galat("ef_search_lain minimal sebesar top_k dan tidak boleh memuat ef_search utama.")
        atur["ef_search_lain"] = p["ef_search_lain"]

    # Acuan eksak selalu dihitung, walau faiss tidak dipilih di config.
    acuan = basisdata.Faiss(vk.shape[1], p["hnsw"])
    acuan.isi(vk)
    eksak = [{i for i, _ in acuan.cari(v, p["top_k"])} for v in vp]
    del acuan

    for r, urut in enumerate(urutan_putaran(len(p["database"]), p["putaran"]), 1):
        for giliran, i in enumerate(urut, 1):
            nama = p["database"][i]
            path = keluar / "putaran" / f"{r}-{nama}.json"
            if baca_ukuran(path, atur):
                print(f"[putaran {r}] {nama} sudah diuji", flush=True)
                continue
            print(f"[putaran {r}] {nama} mulai", flush=True)
            kelas = basisdata.KELAS[nama]
            keadaan = host.minta("longgar")
            if kelas.layanan:
                host.minta("nyalakan", db=kelas.layanan)
                basisdata.tunggu_siap(kelas.layanan)
            ukuran, temuan = _uji(kelas, vk, vp, p)
            if kelas.layanan:
                host.minta("matikan")

            baris = _lengkapi(ukuran, korpus, pertanyaan, temuan, eksak)
            for lain in ukuran.get("ef_lain", {}).values():
                lain["baris"] = _lengkapi(lain, korpus, pertanyaan, lain.pop("temuan"), eksak)
            tulis_json(path, {"pengaturan": atur, "database": nama, "putaran": r, "giliran": giliran,
                              "jumlah_chunk": len(vk), "dimensi": vk.shape[1], "sebelum_dinyalakan": keadaan,
                              **ukuran, "baris": baris})
            print(f"[putaran {r}] {nama} recall terhadap eksak {ukuran['recall_eksak']:.3f}, hit {ukuran['hit']:.3f}, "
                  f"p50 {ukuran['p50_ms']:.2f} ms, indeks {ukuran['detik_indeks']:.1f} s, "
                  f"RAM {ukuran['ram_mb']} MB", flush=True)

    for nama in p["database"]:
        ukur = [baca_ukuran(keluar / "putaran" / f"{r}-{nama}.json", atur) for r in range(1, p["putaran"] + 1)]
        # LLM menjawab memakai chunk dari putaran pertama.
        tulis_jsonl(keluar / f"{nama}.jsonl", ukur[0]["baris"])
        tulis_json(keluar / f"{nama}.json", _gabung(nama, ukur, UKURAN))
        for ef in ukur[0].get("ef_lain", {}):
            lain = [u["ef_lain"][ef] for u in ukur]
            tulis_jsonl(keluar / f"{nama}@{ef}.jsonl", lain[0]["baris"])
            tulis_json(keluar / f"{nama}@{ef}.json", _gabung(f"{nama}@{ef}", lain, UKURAN_CARI))


def _lengkapi(ukuran, korpus, pertanyaan, temuan, eksak):
    """Tambahkan recall, hit, dan MRR ke `ukuran`, lalu kembalikan rincian per pertanyaan."""
    baris = _nilai(korpus, pertanyaan, temuan, eksak, ukuran.pop("latensi_per_pertanyaan"))
    for nilai, kolom in (("recall_eksak", "recall_eksak"), ("hit", "hit"), ("mrr", "rr")):
        ukuran[nilai] = float(np.mean([b[kolom] for b in baris]))
    return baris


def _nilai(korpus, pertanyaan, temuan, eksak, latensi):
    baris = []
    for q, hasil, acu, ms in zip(pertanyaan, temuan, eksak, latensi):
        ids = [i for i, _ in hasil]
        emas = [r for r, i in enumerate(ids, 1) if korpus[i]["id"] in q["chunk_emas"]]
        baris.append({
            "qid": q["qid"], "chunk": [korpus[i]["id"] for i in ids],
            "skor": [round(s, 6) for _, s in hasil],
            "recall_eksak": len(acu & set(ids)) / len(acu),
            "hit": int(bool(emas)), "rr": 1 / emas[0] if emas else 0.0,
            "latensi_ms": ms,
        })
    return baris


def _gabung(nama, ukur, kolom):
    def rentang(k):
        return f"{min(u[k] for u in ukur):.2f}-{max(u[k] for u in ukur):.2f}"
    # Ukuran disk bisa kosong: hasil lama belum mencatatnya, dan kegagalan membacanya tidak menghentikan pengujian.
    kolom = [k for k in kolom if not k.startswith("disk") or all(u.get(k) is not None for u in ukur)]
    return {"database": nama, "putaran": len(ukur), **{k: float(np.mean([u[k] for u in ukur])) for k in kolom},
            "p50_min-maks": rentang("p50_ms"),
            **({"indeks_min-maks": rentang("detik_indeks")} if "detik_indeks" in kolom else {})}


def _uji(kelas, vk, vp, p):
    db = kelas(vk.shape[1], p["hnsw"])
    try:
        u = {}
        if kelas.layanan:
            u["ram_kosong_mb"] = host.minta("ram", db=kelas.layanan)
            u["disk_kosong_mb"] = (host.minta("disk", db=kelas.layanan) or {}).get("mb")
            host.minta("pantau_mulai", db=kelas.layanan)
            u["detik_isi"], u["detik_indeks"] = _isi_dan_indeks(db, vk)
            u["ram_puncak_mb"] = host.minta("pantau_selesai")
        else:
            u["detik_isi"], u["detik_indeks"] = _isi_dan_indeks(db, vk)
            u["ram_kosong_mb"], u["ram_puncak_mb"] = 0.0, round(vk.nbytes / 2**20, 1)
            u["disk_kosong_mb"] = u["disk_mb"] = 0.0
        if hasattr(db, "pakai_indeks") and not db.pakai_indeks(vp[0], p["top_k"]):
            raise RuntimeError("Database tidak memakai indeks HNSW untuk pencarian")

        latensi, temuan = _ukur_pencarian(db, vp, p)
        u |= latensi
        u["ram_mb"] = host.minta("ram", db=kelas.layanan) if kelas.layanan else u["ram_puncak_mb"]
        u["ram_puncak_mb"] = max(u["ram_puncak_mb"], u["ram_mb"])
        # Setelah semua ukuran utama selesai, supaya angkanya tidak terpengaruh.
        if p.get("ef_search_lain") and hasattr(db, "atur_ef"):
            u["ef_lain"] = {}
            for ef in p["ef_search_lain"]:
                db.atur_ef(ef)
                latensi, temuan_ef = _ukur_pencarian(db, vp, p)
                # Kunci berupa teks karena disimpan sebagai JSON.
                u["ef_lain"][str(ef)] = {**latensi, "temuan": temuan_ef}
        if kelas.layanan:
            isi = host.minta("disk", db=kelas.layanan) or {}
            u["disk_mb"], u["disk_rincian"] = isi.get("mb"), isi.get("rincian")
        return u, temuan
    finally:
        db.tutup()


def _ukur_pencarian(db, vp, p):
    for v in vp[:p["pemanasan"]]:
        db.cari(v, p["top_k"])
    waktu = np.empty((p["ulangan"], len(vp)))
    for ke in range(p["ulangan"]):
        temuan = []
        for j, v in enumerate(vp):
            t = time.perf_counter()
            temuan.append(db.cari(v, p["top_k"]))
            waktu[ke, j] = (time.perf_counter() - t) * 1000
    p50, p95 = (float(x) for x in np.percentile(waktu, [50, 95]))
    return {"p50_ms": p50, "p95_ms": p95, "latensi_per_pertanyaan": np.median(waktu, axis=0).round(3).tolist()}, temuan


def _isi_dan_indeks(db, vk):
    a = time.perf_counter()
    db.isi(vk)
    b = time.perf_counter()
    db.bangun_indeks()
    return b - a, time.perf_counter() - b
