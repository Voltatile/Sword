"""Menyiapkan korpus dan pertanyaan dari dataset publik.

- Sumber pertanyaan, jawaban, dan passage yang benar, dipilih lewat `data.dataset`:
  TyDiQA GoldP bahasa Indonesia (bawaan, dari Wikipedia) atau `facqa` (dari berita).
- Korpus MIRACL bahasa Indonesia (Wikipedia): passage pengecoh.
"""
import ast
import csv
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
# Dikunci ke satu commit supaya isinya tidak berubah.
FACQA = ("https://raw.githubusercontent.com/IndoNLP/indonlu/5ec863db9e04beeb5430e833e0ef26c7a47762bc/"
         "dataset/facqa_qa-factoid-itb/{0}_preprocess.csv")
# Naikkan kalau aturan FacQA di berkas ini diubah, supaya data yang sudah tersimpan tidak terpakai diam-diam.
VERSI_FACQA = 1
# Berita FacQA dari sekitar 2005, jadi kunci untuk pertanyaan seperti "Siapa presiden sekarang?" sudah tidak berlaku.
WAKTU_RELATIF = re.compile(
    r"\b(sekarang|saat ini|kini|hari ini|kemarin|besok|tadi|(tahun|bulan|minggu|pekan) (ini|lalu))\b", re.I)
# Yang ini tetap jelas kalau tahunnya disebut, misalnya "Agustus 2005 lalu".
WAKTU_TANPA_TAHUN = re.compile(r"\b(lalu(?! lintas)|terakhir|mendatang|nanti|(baru-baru|dekat) ini)\b", re.I)
TAHUN = re.compile(r"\b(19|20)\d\d\b")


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


def rangkai(kata):
    """Gabungkan daftar kata FacQA, yang tanda bacanya terpisah, menjadi kalimat biasa."""
    t = " ".join(kata)
    t = re.sub(r"\s+([,.;:?!)%])", r"\1", t)
    t = re.sub(r"\(\s+", "(", t)
    t = re.sub(r'"\s+([^"]*?)\s+"', r'"\1"', t)
    t = re.sub(r"(?<=\w) / (?=\w)", "/", t)
    t = re.sub(r"(?<=\d): (?=\d)", ":", t)
    # Tanda hubung disambung di "ke-7", "1990-an", dan "lawan-lawan", tetapi tidak di "Kompas - Menteri".
    t = re.sub(r"(?<=\w) - (?=\d)|(?<=\d) - (?=an\b)", "-", t)
    t = re.sub(r"\b(\w+) - (?=\1\b)", r"\1-", t)
    return rapikan(t)


def waktu_relatif(tanya, jawaban):
    """Apakah jawabannya hanya berlaku saat beritanya terbit?"""
    return bool(WAKTU_RELATIF.search(f"{tanya} | {jawaban}")
                or WAKTU_TANPA_TAHUN.search(tanya) and not TAHUN.search(tanya))


def facqa(baris, bagian):
    """Ubah baris CSV FacQA ke bentuk TyDiQA. Pertanyaan yang tidak dipakai jawabannya dikosongkan,
    jadi tidak pernah terpilih, tetapi passage-nya tetap masuk korpus."""
    hasil = []
    for n, b in enumerate(baris):
        tanya, kata, label = (ast.literal_eval(b[k]) for k in ("question", "passage", "seq_label"))
        tanya, passage = rangkai(tanya), rangkai(kata)
        posisi = [i for i, x in enumerate(label) if x != "O"]
        satu_rentang = label.count("B") == 1 and posisi[-1] - posisi[0] + 1 == len(posisi)
        jawaban = rangkai(kata[posisi[0]:posisi[-1] + 1]) if satu_rentang else ""
        layak = jawaban and jawaban in passage and not waktu_relatif(tanya, jawaban)
        hasil.append({"id": f"{bagian}-{n}", "question_text": tanya, "document_title": "",
                      "passage_text": passage, "answers": [{"text": jawaban}] if layak else []})
    return hasil


def satukan_passage(baris):
    """Pakai satu tulisan untuk passage FacQA yang huruf dan angkanya sama persis.

    Sebagian berita tersimpan dua kali dengan spasi berbeda ("3,6 juta" dan "3, 6 juta"). Tanpa ini,
    menemukan salinan yang satunya terhitung salah.
    """
    def inti(teks):
        return re.sub(r"[\W_]", "", teks).lower()

    wakil = {}
    for b in baris:
        p = b["passage_text"]
        # Yang terpendek adalah yang angkanya tidak terpisah.
        wakil[inti(p)] = min(wakil.get(inti(p), p), p, key=lambda t: (len(t), t))
    hasil = []
    for b in baris:
        passage, jawaban = wakil[inti(b["passage_text"])], []
        for a in b["answers"]:
            sama = a["text"] if a["text"] in passage else re.search(
                r"[\W_]*".join(map(re.escape, inti(a["text"]))), passage, re.I).group()
            jawaban.append({"text": sama})
        hasil.append({**b, "passage_text": passage, "answers": jawaban})
    return hasil


def _dir(cfg):
    kunci = [cfg["seed"], cfg["data"]]
    if cfg["data"].get("dataset") == "facqa":
        kunci.append(VERSI_FACQA)
    return cfg["dir_data"] / "siap" / sidik(kunci)


def susun(tydi_train, tydi_dev, miracl, seed, d):
    """Gabungkan sumber menjadi (korpus, pertanyaan). Semua masukan berupa list dict.

    Untuk FacQA, semua barisnya masuk lewat `tydi_dev` dan `tydi_train` kosong.
    """
    dari_facqa = d.get("dataset") == "facqa"
    asal = "facqa" if dari_facqa else "tydi"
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
                (tambah(c, asal), c) for c in pecah(passage, d["maks_kata_per_chunk"], d["tumpang_tindih_kata"])]
        return chunk_passage[passage]

    for b in tydi_train if d.get("tydiqa_train") else []:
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
    if dari_facqa or d.get("pertanyaan_dari", "dev") == "train":
        layak = _satukan_kembar(layak)
    if len(layak) < d["jumlah_pertanyaan"]:
        raise Galat(f"Hanya ada {len(layak)} pertanyaan layak, diminta {d['jumlah_pertanyaan']}")
    pertanyaan = rng.sample(layak, d["jumlah_pertanyaan"])

    if d["ukuran_korpus"] < len(korpus):
        raise Galat(f"ukuran_korpus minimal {len(korpus)} supaya semua passage dataset pertanyaan masuk")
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
    dataset = cfg["data"].get("dataset", "tydiqa")
    if dataset == "facqa":
        sumber = {"train": [], "dev": []}
        for s in ("train", "valid", "test"):
            with open(_unduh(FACQA.format(s), mentah / f"facqa-{s}.csv"), encoding="utf-8", newline="") as f:
                sumber["dev"] += facqa(csv.DictReader(f), s)
        sumber["dev"] = satukan_passage(sumber["dev"])
    elif dataset == "tydiqa":
        sumber = {s: baca_jsonl(_unduh(TYDIQA.format(s), mentah / f"tydiqa-id-{s}.jsonl")) for s in ("train", "dev")}
    else:
        raise Galat(f"data.dataset '{dataset}' tidak dikenal. Pilihannya: tydiqa, facqa")
    miracl = []
    for i in cfg["data"]["berkas_miracl"]:
        with gzip.open(_unduh(MIRACL.format(i), mentah / f"miracl-id-{i}.jsonl.gz"), "rt", encoding="utf-8") as f:
            miracl += [json.loads(b) for b in f]
    korpus, pertanyaan = susun(sumber["train"], sumber["dev"], miracl, cfg["seed"], cfg["data"])
    tulis_jsonl(tujuan / "korpus.jsonl", korpus)
    tulis_jsonl(tujuan / "pertanyaan.jsonl", pertanyaan)
    dari_dataset = sum(not c["id"].startswith("miracl") for c in korpus)
    info = {"chunk": len(korpus), f"chunk_{dataset}": dari_dataset,
            "pertanyaan": len(pertanyaan), "pengaturan": cfg["data"], "seed": cfg["seed"]}
    tulis_json(tujuan / "info.json", info)
    print(f"korpus {info['chunk']} chunk ({dari_dataset} dari {dataset}), {len(pertanyaan)} pertanyaan")


def muat(cfg):
    d = _dir(cfg)
    if not (d / "info.json").exists():
        raise Galat("Data belum ada. Jalankan tahap data dulu.")
    return baca_jsonl(d / "korpus.jsonl"), baca_jsonl(d / "pertanyaan.jsonl")
