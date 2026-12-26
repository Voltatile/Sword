"""Tahap 3: gabungkan hasil menjadi tabel CSV dan ringkasan.md."""
import csv
import io
import itertools
import json

import numpy as np

from .data import muat
from .jawab import kunci_konteks, nama_berkas
from .laju import token_per_detik
from .metrik import holm, nilai, selang_bootstrap, uji_permutasi, uji_setara
from . import penilaian
from .util import Galat, baca_jsonl, kondisi_rag, tulis_teks

TANPA = "tanpa_rag"
DISK = ("disk_kosong_mb", "disk_mb")
AMBANG_BENAR = 0.5  # F1 minimal supaya jawaban dihitung benar di tabel asal kesalahan


def _csv(path, baris):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(baris[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(baris)
    tulis_teks(path, s.getvalue())


def _tabel(baris):
    kolom = list(baris[0])

    def sel(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)
    return "\n".join(["| " + " | ".join(kolom) + " |", "|" + "---|" * len(kolom)]
                     + ["| " + " | ".join(sel(b[k]) for k in kolom) + " |" for b in baris])


def jalankan(cfg):
    _, pertanyaan = muat(cfg)
    dh = cfg["dir_hasil"]
    db_dipakai = cfg["pencarian"]["database"]
    semua_rag = kondisi_rag(cfg)
    cari = {}
    tabel_db, tabel_ef = [], []
    for db in semua_rag:
        if not (dh / "pencarian" / f"{db}.json").exists():
            raise Galat(f"Hasil pencarian {db} belum ada.")
        cari[db] = {b["qid"]: b for b in baca_jsonl(dh / "pencarian" / f"{db}.jsonl")}
        u = json.loads((dh / "pencarian" / f"{db}.json").read_text(encoding="utf-8"))
        if db not in db_dipakai:
            nama, ef = db.split("@")
            tabel_ef.append({"database": nama, "ef_search": int(ef),
                             **{k: u[k] for k in ("recall_eksak", "hit", "mrr", "p50_ms", "p50_min-maks", "p95_ms")}})
            continue
        tabel_db.append({k: u[k] for k in ("database", "recall_eksak", "hit", "mrr", "p50_ms", "p50_min-maks", "p95_ms", "detik_isi",
                                           "detik_indeks", "indeks_min-maks", "ram_mb", "ram_puncak_mb")}
                        | {k: u.get(k) for k in DISK})
    for k in DISK:  # hasil lama belum mencatat ukuran di disk
        if any(b[k] is None for b in tabel_db):
            for b in tabel_db:
                del b[k]

    utama = ([TANPA] if cfg["jawaban"]["tanpa_rag"] else []) + db_dipakai
    kondisi = utama + [k for k in semua_rag if k not in db_dipakai]
    rinci, tabel_mutu, tabel_laju, tabel_gpu, putaran, catatan, skor = [], [], [], [], [], [], {}
    for model in cfg["jawaban"]["model"]:
        path = dh / "jawaban" / f"{nama_berkas(model)}.jsonl"
        if not path.exists():
            print(f"[{model}] belum ada jawaban, dilewati")
            continue
        jawab = {b["kunci"]: b for b in baca_jsonl(path)}
        info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        dipakai = {}
        for k in kondisi:
            baris = []
            for q in pertanyaan:
                chunk = None if k == TANPA else cari[k][q["qid"]]["chunk"]
                kunci = kunci_konteks(q["qid"], chunk)
                j = jawab.get(kunci)
                if j is None:
                    raise Galat(f"Jawaban {model} untuk {k} belum lengkap. Lanjutkan tahap jawab.")
                dipakai[kunci] = j
                baris.append({"model": model, "kondisi": k, "qid": q["qid"], "pertanyaan": q["pertanyaan"],
                              "acuan": " | ".join(q["jawaban"]), "jawaban": j["jawaban"],
                              "hit": "" if chunk is None else cari[k][q["qid"]]["hit"],
                              # Urutan chunk emas pertama di konteks (1 = teratas), 0 kalau tidak ada.
                              "posisi": "" if chunk is None else next(
                                  (i for i, c in enumerate(chunk, 1) if c in q["chunk_emas"]), 0),
                              **nilai(j["jawaban"], q["jawaban"]), "detik": j["detik"]})
            rinci += baris
            skor[model, k] = [b["f1"] for b in baris]
            bawah, atas = selang_bootstrap(skor[model, k])
            tabel_mutu.append({"model": model, "kondisi": k, "f1": float(np.mean(skor[model, k])),
                               "f1_95%": f"{bawah:.3f}-{atas:.3f}",
                               **{m: float(np.mean([b[m] for b in baris])) for m in ("em", "memuat", "menolak")}})
        # Berkas bisa berisi jawaban lama, misalnya setelah sebuah database diuji ulang.
        jawab = dipakai
        rag = [b for b in jawab.values() if b["rag"]] or list(jawab.values())
        # Satu jawaban dipakai bersama oleh semua database yang mengambil chunk sama.
        per_tanya = len(rag) / len({b["qid"] for b in rag})
        detik = sum(b["detik"] for b in jawab.values()) / len({b["qid"] for b in jawab.values()})
        ukur = _baca_laju(cfg, model)
        if ukur:
            putaran += [{"putaran": u["putaran"], "giliran": u["giliran"], "model": model,
                         "token_baca/s": token_per_detik(u["baris"], "baca"),
                         "token_tulis/s": token_per_detik(u["baris"], "tulis"),
                         "lapisan_gpu": " ".join(u["lapisan_gpu"]), "vram_mb": u["vram_mb"], **u["sebelum_dimuat"],
                         "ram_bebas_akhir_gb": u["ram_bebas_akhir_gb"]} for u in ukur]
            if all(u.get("gpu") for u in ukur):
                tabel_gpu.append(_gpu(model, ukur))
            lapisan = {" ".join(u["lapisan_gpu"]) for u in ukur}
            if len(lapisan) > 1:
                catatan.append(f"> Pembagian GPU/CPU {model} berbeda antar putaran ({', '.join(sorted(lapisan))} "
                               "lapisan di GPU), jadi kecepatannya tidak setara.")
            semua = [b for u in ukur for b in u["baris"]]
            tulis = [token_per_detik(u["baris"], "tulis") for u in ukur]
            tabel_laju.append({
                "model": model, "putaran": len(ukur), "ukuran_mb": info["ukuran_mb"],
                "vram_mb": round(np.mean([u["vram_mb"] for u in ukur])),
                "lapisan_gpu": ", ".join(sorted(lapisan)), "detik_p50": float(np.median([b["detik"] for b in semua])),
                "detik_p95": float(np.percentile([b["detik"] for b in semua], 95)),
                "token_baca/s": float(np.mean([token_per_detik(u["baris"], "baca") for u in ukur])),
                "token_tulis/s": float(np.mean(tulis)),
                "tulis_min-maks": f"{min(tulis):.1f}-{max(tulis):.1f}",
                "konteks_unik/tanya": per_tanya,
                "terpotong_%": round(100 * np.mean([b["berhenti"] == "length" for b in jawab.values()])),
                f"jam_{cfg['perkiraan_pertanyaan']}_tanya": detik * cfg["perkiraan_pertanyaan"] / 3600,
            })

    bagian = [f"# Ringkasan {cfg['nama']}", f"{len(pertanyaan)} pertanyaan, top-{cfg['pencarian']['top_k']}.",
              "## Pencarian per database", _tabel(tabel_db)]
    _csv(dh / "pencarian.csv", tabel_db)
    if tabel_ef:
        _csv(dh / "pencarian_ef.csv", tabel_ef)
        bagian += ["## Pencarian dengan ef_search lain", _tabel(tabel_ef)]
    if tabel_mutu:
        _csv(dh / "jawaban.csv", rinci)
        _csv(dh / "mutu.csv", tabel_mutu)
        kelompok = _kelompok(utama, cari, pertanyaan)
        uji = _uji(skor, kelompok)
        bagian += ["## Mutu jawaban", _tabel(tabel_mutu)]
        if tabel_laju:
            _csv(dh / "kecepatan.csv", tabel_laju)
            _csv(dh / "kecepatan_putaran.csv", putaran)
            bagian += ["## Kecepatan LLM", _tabel(tabel_laju), *catatan]
        if tabel_gpu:
            _csv(dh / "gpu.csv", tabel_gpu)
            bagian += ["## Daya dan suhu GPU selama pengukuran kecepatan",
                       "Hanya GPU, bukan seluruh laptop. Model yang sebagian besar lapisannya berjalan di CPU "
                       "terlihat lebih hemat daripada sebenarnya.", _tabel(tabel_gpu)]
        if uji:
            _csv(dh / "uji_statistik.csv", uji)
            bagian += ["## Uji permutasi berpasangan (F1, koreksi Holm)", _tabel(uji)]
        interaksi = _uji_interaksi(skor, [k for k in kelompok if k != TANPA])
        if interaksi:
            _csv(dh / "uji_interaksi.csv", interaksi)
            bagian += ["## Interaksi LLM × database",
                       "Apakah selisih F1 antar database berbeda dari satu LLM ke LLM lain? "
                       "Uji permutasi berpasangan, koreksi Holm.", _tabel(interaksi)]
        perilaku, uji_perilaku = _perilaku(rinci)
        if perilaku:
            _csv(dh / "perilaku.csv", perilaku)
            bagian += ["## Perilaku LLM saat dokumen ditemukan dan tidak ditemukan",
                       "Dari semua kondisi RAG, dirata-ratakan per soal. `menolak` = menjawab TIDAK TAHU atau sejenisnya. "
                       "`f1_nol` = tetap menjawab, tetapi tidak ada kata yang cocok dengan kunci.", _tabel(perilaku)]
        if uji_perilaku:
            _csv(dh / "uji_perilaku.csv", uji_perilaku)
            bagian += ["Selisih `menolak` antar LLM pada soal yang sama. Uji permutasi berpasangan, "
                       "koreksi Holm terpisah untuk tiap keadaan dokumen.", _tabel(uji_perilaku)]
        kesalahan, posisi = _asal_kesalahan(rinci), _posisi(rinci)
        if kesalahan:
            _csv(dh / "asal_kesalahan.csv", kesalahan)
            bagian += ["## Asal kesalahan",
                       f"Bagian dari semua soal. `benar` = F1 minimal {AMBANG_BENAR}. Sisanya salah: saat chunk yang benar "
                       "`tidak_ditemukan`, atau saat sudah ditemukan tetapi LLM `menolak` atau `keliru`.", _tabel(kesalahan)]
        if posisi:
            _csv(dh / "posisi.csv", posisi)
            bagian += ["## Mutu menurut posisi chunk yang benar",
                       "Dari semua kondisi RAG, dirata-ratakan per soal. Soal di tiap posisi berbeda, jadi selisihnya "
                       "bisa juga karena soalnya lebih sulit.", _tabel(posisi)]
        batas = cfg.get("batas_setara")
        if batas:
            setara = _uji_setara(skor, kelompok, [k for k in semua_rag if k not in db_dipakai], batas)
            if setara:
                _csv(dh / "uji_setara.csv", setara)
                bagian += [f"## Uji kesetaraan F1 (TOST, batas ±{batas})",
                           "`setara` = ya berarti selisihnya terbukti lebih kecil dari batas (p Holm < 0,05). "
                           "`tidak` berarti belum terbukti, bukan terbukti berbeda.", _tabel(setara)]
        bagian += penilaian.jalankan(cfg, rinci)
        if len(pertanyaan) < 100:
            bagian.append(f"> Dengan {len(pertanyaan)} pertanyaan, angka mutu hanya untuk mengecek "
                          "bahwa alurnya berjalan, bukan untuk menyimpulkan model mana yang lebih baik.")
    bagian += _lingkungan(dh / "lingkungan.json")
    tulis_teks(dh / "ringkasan.md", "\n\n".join(bagian) + "\n")
    print("\n\n".join(bagian))


def _gpu(model, ukur):
    gpu = [u["gpu"] for u in ukur]

    def rata(k):
        return float(np.mean([g[k] for g in gpu]))
    return {"model": model, "putaran": len(ukur), "daya_w": rata("daya_w"),
            "joule/jawaban": sum(g["daya_w"] * g["detik"] for g in gpu) / sum(len(u["baris"]) for u in ukur),
            "suhu_awal_c": rata("suhu_awal_c"), "suhu_maks_c": max(g["suhu_maks_c"] for g in gpu),
            "clock_mhz": rata("clock_mhz"), "melambat_karena_panas_%": rata("melambat_karena_panas_%")}


def _baca_laju(cfg, model):
    hasil = []
    for p in range(1, cfg["kecepatan"]["putaran"] + 1):
        path = cfg["dir_hasil"] / "laju" / f"{p}-{nama_berkas(model)}.json"
        if not path.exists():
            print(f"[{model}] kecepatan putaran {p} belum diukur, tabel kecepatan dilewati")
            return []
        hasil.append(json.loads(path.read_text(encoding="utf-8")))
    return hasil


def _lingkungan(path):
    if not path.exists():
        return []
    x = json.loads(path.read_text(encoding="utf-8"))
    lap, dok = x["laptop"], x["docker"]
    return [
        "## Lingkungan",
        f"{lap['cpu']}, RAM {lap['ram_gb']} GB, GPU {lap['gpu'] or 'tidak ada'}, {lap['os']}. "
        f"Docker {dok['versi']} (kernel {dok['kernel']}, RAM {dok['ram_gb']} GB). "
        f"Ollama {x['ollama']['versi']} di {x['ollama']['berjalan_di']}.",
        _tabel([{"kontainer": k, "os": v["os"], "cpu": v["cpu"], "ram_gb": v["ram_gb"], "image": v["image"]}
                for k, v in x["kontainer"].items()]),
        "Digest model dan versi library ada di `lingkungan.json`.",
    ]


def _kelompok(kondisi, cari, pertanyaan):
    """Gabungkan database yang menemukan chunk persis sama untuk semua pertanyaan.

    Jawabannya pasti identik, jadi mengujinya berkali-kali hanya memperberat koreksi Holm.
    """
    grup = {}
    for k in kondisi:
        ciri = None if k == TANPA else tuple(tuple(cari[k][q["qid"]]["chunk"]) for q in pertanyaan)
        grup.setdefault(ciri, []).append(k)
    return {anggota[0]: "=".join(anggota) for anggota in grup.values()}


def _uji(skor, kelompok):
    """Antar model pada kondisi yang sama, dan antar kondisi pada model yang sama.

    Keduanya menjawab pertanyaan penelitian berbeda, jadi koreksi Holm dihitung terpisah.
    """
    model = list(dict.fromkeys(m for m, _ in skor))
    keluarga = {
        "antar model": [((a, k), (b, k)) for k in kelompok for a, b in itertools.combinations(model, 2)],
        "antar kondisi": [((m, a), (m, b)) for m in model for a, b in itertools.combinations(kelompok, 2)],
    }

    def nama(x):
        return f"{x[0]} / {kelompok[x[1]]}"
    hasil = []
    for jenis, pasangan in keluarga.items():
        p = [uji_permutasi(skor[a], skor[b]) for a, b in pasangan]
        hasil += [{"jenis": jenis, "A": nama(a), "B": nama(b),
                   "selisih_f1": float(np.mean(skor[a]) - np.mean(skor[b])), "p": x, "p_holm": h}
                  for (a, b), x, h in zip(pasangan, p, holm(p))]
    return hasil


def _perilaku(rinci):
    """Apakah LLM mengaku tidak tahu saat chunk yang benar tidak ditemukan, dan sebaliknya saat ditemukan.

    Satu soal bisa muncul di beberapa kondisi, jadi nilainya dirata-ratakan dulu per soal supaya
    tidak dihitung sebagai beberapa soal yang berbeda.
    """
    model = list(dict.fromkeys(b["model"] for b in rinci))
    tabel, uji = [], []
    for nama, hit in (("tidak ditemukan", 0), ("ditemukan", 1)):
        nilai_soal = {m: {} for m in model}
        for b in rinci:
            if b["hit"] == hit:
                nilai_soal[b["model"]].setdefault(b["qid"], []).append(
                    (b["menolak"], float(b["f1"] == 0 and not b["menolak"])))
        if not nilai_soal[model[0]]:
            continue
        # Konteks semua LLM sama, jadi daftar soalnya juga sama dan bisa dipasangkan.
        soal = list(nilai_soal[model[0]])
        rata = {m: np.array([np.mean(nilai_soal[m][q], axis=0) for q in soal]) for m in model}
        for m in model:
            bawah, atas = selang_bootstrap(rata[m][:, 0])
            tabel.append({"dokumen": nama, "model": m, "soal": len(soal), "menolak": float(rata[m][:, 0].mean()),
                          "menolak_95%": f"{bawah:.3f}-{atas:.3f}", "f1_nol": float(rata[m][:, 1].mean())})
        baris = [{"dokumen": nama, "A": a, "B": b, "selisih": float((rata[a] - rata[b])[:, 0].mean()),
                  "p": uji_permutasi(rata[a][:, 0], rata[b][:, 0])} for a, b in itertools.combinations(model, 2)]
        for b, x in zip(baris, holm([b["p"] for b in baris])):
            b["p_holm"] = x
        uji += baris
    return tabel, uji


def _asal_kesalahan(rinci):
    """Bagi jawaban tiap LLM dan database: benar, salah karena pencarian, atau salah karena LLM."""
    kelompok = {}
    for b in rinci:
        if b["kondisi"] == TANPA:
            continue
        if b["f1"] >= AMBANG_BENAR:
            jenis = "benar"
        elif not b["hit"]:
            jenis = "tidak_ditemukan"
        else:
            jenis = "ditemukan_menolak" if b["menolak"] else "ditemukan_keliru"
        kelompok.setdefault((b["model"], b["kondisi"]), []).append(jenis)
    return [{"model": m, "kondisi": k,
             **{j: x.count(j) / len(x) for j in ("benar", "tidak_ditemukan", "ditemukan_menolak", "ditemukan_keliru")}}
            for (m, k), x in kelompok.items()]


def _posisi(rinci):
    """F1 menurut urutan chunk emas di konteks. Soal yang muncul di beberapa kondisi dihitung sekali."""
    kelompok = {}
    for b in rinci:
        if b["kondisi"] != TANPA:
            kelompok.setdefault((b["posisi"], b["model"]), {}).setdefault(b["qid"], []).append(b["f1"])
    # Urutan model dipertahankan; posisi 0 (tidak ditemukan) di akhir.
    return [{"posisi": p or "tidak ditemukan", "model": m, "soal": len(soal),
             "f1": float(np.mean([np.mean(v) for v in soal.values()]))}
            for (p, m), soal in sorted(kelompok.items(), key=lambda x: x[0][0] or float("inf"))]


def _uji_interaksi(skor, database):
    """Selisih dari selisih: (A - B) pada satu LLM dibandingkan dengan (A - B) pada LLM lain."""
    model = list(dict.fromkeys(m for m, _ in skor))
    hasil = []
    for a, b in itertools.combinations(database, 2):
        for m, n in itertools.combinations(model, 2):
            pada_m, pada_n = (np.subtract(skor[x, a], skor[x, b]) for x in (m, n))
            hasil.append({"database": f"{a} - {b}", "LLM 1": m, "LLM 2": n, "selisih_1": float(pada_m.mean()),
                          "selisih_2": float(pada_n.mean()), "p": uji_permutasi(pada_m, pada_n)})
    for h, x in zip(hasil, holm([h["p"] for h in hasil])):
        h["p_holm"] = x
    return hasil


def _uji_setara(skor, kelompok, ef_lain, batas):
    """Antar database pada setelan utama, lalu tiap ef_search lain terhadap database yang sama di setelan utama.

    Keduanya menjawab pertanyaan berbeda, jadi koreksi Holm dihitung terpisah.
    """
    model = list(dict.fromkeys(m for m, _ in skor))
    keluarga = {
        "antar database": list(itertools.combinations([k for k in kelompok if k != TANPA], 2)),
        "ef_search": [(k, k.split("@")[0]) for k in ef_lain],
    }
    hasil = []
    for jenis, pasangan in keluarga.items():
        baris = []
        for m in model:
            for a, b in pasangan:
                p, (bawah, atas) = uji_setara(skor[m, a], skor[m, b], batas)
                baris.append({"jenis": jenis, "model": m, "A": kelompok.get(a, a), "B": kelompok.get(b, b),
                              "selisih_f1": float(np.mean(skor[m, a]) - np.mean(skor[m, b])),
                              "selang_90%": f"{bawah:+.3f} s.d. {atas:+.3f}", "p": p})
        for b, x in zip(baris, holm([b["p"] for b in baris])):
            b["p_holm"] = x
            b["setara"] = "ya" if x < 0.05 else "tidak"
        hasil += baris
    return hasil
