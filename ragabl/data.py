"""Menyiapkan korpus dan pertanyaan dari dua dataset publik.

- TyDiQA GoldP bahasa Indonesia: pertanyaan, jawaban, dan passage yang benar.
- Korpus MIRACL bahasa Indonesia (Wikipedia): passage pengecoh.
"""
import gzip
import json
import random
import re
import unicodedata

import requests

from .metrik import normal
from .util import Galat, baca_jsonl, sidik, tulis_json, tulis_jsonl

TYDIQA = "https://huggingface.co/datasets/khalidalt/tydiqa-goldp/resolve/main/{0}/indonesian-{0}.jsonl"
MIRACL = "https://huggingface.co/datasets/miracl/miracl-corpus/resolve/main/miracl-corpus-v1.0-id/docs-{0}.jsonl.gz"


def _unduh(url, tujuan):
    if tujuan.exists():
        return tujuan
    tujuan.parent.mkdir(parents=True, exist_ok=True)
    print(f"mengunduh {url}", flush=True)
    sementara = tujuan.with_name(tujuan.name + ".tmp")
    with requests.get(url, stream=True, timeout=60) as r:
        if not r.ok:
            raise Galat(f"Gagal mengunduh {url}: HTTP {r.status_code}")
        with open(sementara, "wb") as f:
            for potong in r.iter_content(1 << 20):
                f.write(potong)
    sementara.replace(tujuan)
    return tujuan


def rapikan(teks):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", teks)).strip()


def pecah(teks, maks, tumpang):
    """Pecah teks menjadi chunk berisi paling banyak `maks` kata."""
    kata = teks.split()
    if len(kata) <= maks:
        return [" ".join(kata)]
    langkah = maks - tumpang
    return [" ".join(kata[a:a + maks]) for a in range(0, len(kata) - tumpang, langkah)]


def _dir(cfg):
    return cfg["dir_data"] / "siap" / sidik([cfg["seed"], cfg["data"]])


def susun(tydi_train, tydi_dev, miracl, seed, d):
    """Gabungkan sumber menjadi (korpus, pertanyaan). Semua masukan berupa list dict."""
    rng = random.Random(seed)
    korpus, per_teks, chunk_passage = [], {}, {}

    def tambah(teks, asal):
        if teks not in per_teks:
            per_teks[teks] = f"{asal}-{len(korpus)}"
            korpus.append({"id": per_teks[teks], "teks": teks})
        return per_teks[teks]

    def chunk_dari(passage):
        if passage not in chunk_passage:
            chunk_passage[passage] = [
                (tambah(c, "tydi"), c) for c in pecah(passage, d["maks_kata_per_chunk"], d["tumpang_tindih_kata"])]
        return chunk_passage[passage]

    for b in tydi_train if d["tydiqa_train"] else []:
        chunk_dari(rapikan(b["passage_text"]))

    if d.get("pertanyaan_dari", "dev") == "train":
        # Pertanyaan yang tidak pernah dipakai di eksperimen sebelumnya, yang mengambil semuanya dari dev.
        sudah = {_kunci_tanya(b) for b in tydi_dev}
        sumber = [b for b in tydi_train if _kunci_tanya(b) not in sudah]
    else:
        sumber = tydi_dev

    layak = []
    for b in sumber:
        jawaban = list(dict.fromkeys(rapikan(a["text"]) for a in b["answers"]))
        # Chunk emas = potongan passage benar yang memang memuat jawabannya.
        emas = [i for i, c in chunk_dari(rapikan(b["passage_text"])) if any(j in c for j in jawaban)]
        if emas:
            layak.append({"qid": str(b["id"]), "pertanyaan": rapikan(b["question_text"]),
                          "jawaban": jawaban, "chunk_emas": emas})
    if d.get("pertanyaan_dari", "dev") == "train":
        layak = _satukan_kembar(layak)
    if len(layak) < d["jumlah_pertanyaan"]:
        raise Galat(f"Hanya ada {len(layak)} pertanyaan layak, diminta {d['jumlah_pertanyaan']}")
    pertanyaan = rng.sample(layak, d["jumlah_pertanyaan"])

    if d["ukuran_korpus"] < len(korpus):
        raise Galat(f"ukuran_korpus minimal {len(korpus)} supaya semua passage TyDiQA yang dipakai masuk")
    miracl = list(miracl)
    rng.shuffle(miracl)
    # Artikel yang sama dengan TyDiQA dilewati: isinya bisa memuat jawaban
    # padahal tidak tercatat sebagai chunk emas.
    judul_tydi = {_judul(b) for b in tydi_train + tydi_dev} - {""}
    for m in miracl:
        if len(korpus) >= d["ukuran_korpus"]:
            break
        if rapikan(m["title"]).lower() in judul_tydi:
            continue
        for c in pecah(rapikan(m["text"]), d["maks_kata_per_chunk"], d["tumpang_tindih_kata"]):
            if len(c.split()) >= 5 and len(korpus) < d["ukuran_korpus"]:
                tambah(c, "miracl")
    if len(korpus) < d["ukuran_korpus"]:
        raise Galat(f"Passage MIRACL kurang: korpus baru {len(korpus)} chunk. Tambah berkas_miracl.")
    return korpus, pertanyaan


def _kunci_tanya(b):
    return normal(b["question_text"])


def _satukan_kembar(layak):
    """Pertanyaan yang sama dengan passage berbeda menjadi satu, dengan semua jawaban dan chunk emasnya."""
    unik = {}
    for q in layak:
        lama = unik.setdefault(normal(q["pertanyaan"]), {**q, "jawaban": [], "chunk_emas": []})
        for k in ("jawaban", "chunk_emas"):
            lama[k] += [x for x in q[k] if x not in lama[k]]
    return list(unik.values())


def _judul(b):
    return rapikan(b.get("document_title") or b.get("title") or "").lower()


def jalankan(cfg):
    tujuan = _dir(cfg)
    if (tujuan / "info.json").exists():
        print(f"data sudah siap di {tujuan}")
        return
    mentah = cfg["dir_data"] / "mentah"
    tydi = {s: baca_jsonl(_unduh(TYDIQA.format(s), mentah / f"tydiqa-id-{s}.jsonl")) for s in ("train", "dev")}
    miracl = []
    for i in cfg["data"]["berkas_miracl"]:
        with gzip.open(_unduh(MIRACL.format(i), mentah / f"miracl-id-{i}.jsonl.gz"), "rt", encoding="utf-8") as f:
            miracl += [json.loads(b) for b in f]
    korpus, pertanyaan = susun(tydi["train"], tydi["dev"], miracl, cfg["seed"], cfg["data"])
    tulis_jsonl(tujuan / "korpus.jsonl", korpus)
    tulis_jsonl(tujuan / "pertanyaan.jsonl", pertanyaan)
    info = {"chunk": len(korpus), "chunk_tydiqa": sum(c["id"].startswith("tydi") for c in korpus),
            "pertanyaan": len(pertanyaan), "pengaturan": cfg["data"], "seed": cfg["seed"]}
    tulis_json(tujuan / "info.json", info)
    print(f"korpus {info['chunk']} chunk ({info['chunk_tydiqa']} dari TyDiQA), {len(pertanyaan)} pertanyaan")


def muat(cfg):
    d = _dir(cfg)
    if not (d / "info.json").exists():
        raise Galat("Data belum ada. Jalankan tahap data dulu.")
    return baca_jsonl(d / "korpus.jsonl"), baca_jsonl(d / "pertanyaan.jsonl")
