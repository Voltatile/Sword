"""Tahap 2: LLM menjawab memakai chunk yang sudah disimpan di tahap 1."""
import json
import re
import time

from . import kontainer, ollama
from .data import muat
from .metrik import TIDAK_TAHU
from .util import Galat, baca_jsonl, sidik, tulis_json

SISTEM_RAG = (
    "Kamu menjawab pertanyaan hanya berdasarkan konteks yang diberikan. "
    "Jawab sesingkat mungkin dalam bahasa Indonesia: cukup nama, angka, tanggal, atau frasa pendek, tanpa penjelasan. "
    f"Jika jawabannya tidak ada di konteks, tulis {TIDAK_TAHU}."
)
SISTEM_TANPA_RAG = (
    "Kamu menjawab pertanyaan berdasarkan pengetahuanmu. "
    "Jawab sesingkat mungkin dalam bahasa Indonesia: cukup nama, angka, tanggal, atau frasa pendek, tanpa penjelasan. "
    f"Jika kamu tidak tahu, tulis {TIDAK_TAHU}."
)


def pesan(pertanyaan, konteks):
    if konteks is None:
        return [{"role": "system", "content": SISTEM_TANPA_RAG},
                {"role": "user", "content": f"Pertanyaan: {pertanyaan}\nJawaban singkat:"}]
    isi = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(konteks, 1))
    return [{"role": "system", "content": SISTEM_RAG},
            {"role": "user", "content": f"Konteks:\n{isi}\n\nPertanyaan: {pertanyaan}\nJawaban singkat:"}]


def nama_berkas(model):
    return re.sub(r"[^\w.-]+", "_", model)


def kunci_konteks(qid, chunk):
    """Database yang mengambil chunk sama dengan urutan sama berbagi satu jawaban."""
    return sidik([qid, chunk])


def daftar_tugas(cfg, pertanyaan):
    """Pasangan (pertanyaan, konteks) yang unik dari semua database."""
    tugas = {}
    per_id = {q["qid"]: q for q in pertanyaan}
    if cfg["jawaban"]["tanpa_rag"]:
        for q in pertanyaan:
            tugas[kunci_konteks(q["qid"], None)] = (q, None)
    for db in cfg["pencarian"]["database"]:
        path = cfg["dir_hasil"] / "pencarian" / f"{db}.jsonl"
        if not path.exists():
            raise Galat(f"Hasil pencarian {db} belum ada. Jalankan tahap cari dulu.")
        for b in baca_jsonl(path):
            if b["qid"] not in per_id:
                raise Galat(f"Hasil pencarian {db} berasal dari data lama. Jalankan ulang tahap cari.")
            tugas[kunci_konteks(b["qid"], b["chunk"])] = (per_id[b["qid"]], b["chunk"])
    return tugas


def pengaturan(cfg, model):
    """Semua hal yang membuat jawaban lama tidak boleh dipakai ulang bila berubah."""
    j = cfg["jawaban"]
    return {"model": model, "cpu_saja": j["cpu_saja"], "num_ctx": j["num_ctx"], "num_predict": j["num_predict"],
            "seed": cfg["seed"], "prompt": sidik([SISTEM_RAG, SISTEM_TANPA_RAG])}


def jalankan(cfg):
    korpus, pertanyaan = muat(cfg)
    teks = {c["id"]: c["teks"] for c in korpus}
    tugas = daftar_tugas(cfg, pertanyaan)
    j = cfg["jawaban"]
    kontainer.matikan_semua()
    opsi = {"temperature": 0, "seed": cfg["seed"], "num_ctx": j["num_ctx"], "num_predict": j["num_predict"]}
    if j["cpu_saja"]:
        opsi["num_gpu"] = 0

    for model in j["model"]:
        path = cfg["dir_hasil"] / "jawaban" / f"{nama_berkas(model)}.jsonl"
        path_info = path.with_suffix(".json")
        atur = pengaturan(cfg, model)
        if path.exists() and path_info.exists():
            lama = json.loads(path_info.read_text(encoding="utf-8"))["pengaturan"]
            if lama != atur:
                raise Galat(f"Pengaturan berubah sejak {path.name} dibuat. Ganti `nama` di config atau hapus berkas itu.")
        sudah = {b["kunci"] for b in baca_jsonl(path)} if path.exists() else set()
        sisa = [(k, *t) for k, t in tugas.items() if k not in sudah]
        print(f"[{model}] {len(sisa)} jawaban perlu dibuat, {len(sudah)} sudah ada", flush=True)
        if not sisa:
            continue

        ollama.lepas_semua()
        t = time.perf_counter()
        # Panggilan pemanasan: waktu memuat model tidak tercampur ke jawaban pertama.
        ollama.chat(model, pesan("Apa ibu kota Indonesia?", None), opsi)
        detik_muat = time.perf_counter() - t
        aktif = ollama.model_aktif()[0]
        tulis_json(path_info, {
            "pengaturan": atur, "detik_muat": detik_muat, "ollama": ollama.versi(),
            "digest": aktif["digest"], "kuantisasi": aktif["details"].get("quantization_level"),
            "ukuran_mb": round(aktif["size"] / 2**20), "vram_mb": round(aktif.get("size_vram", 0) / 2**20),
        })
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            for i, (kunci, q, chunk) in enumerate(sisa, 1):
                isi = None if chunk is None else [teks[c] for c in chunk]
                t = time.perf_counter()
                r = ollama.chat(model, pesan(q["pertanyaan"], isi), opsi)
                f.write(json.dumps({
                    "kunci": kunci, "qid": q["qid"], "rag": chunk is not None,
                    "jawaban": r["message"]["content"].strip(),
                    "berhenti": r.get("done_reason"), "detik": time.perf_counter() - t,
                    "token_masuk": r.get("prompt_eval_count", 0), "token_keluar": r.get("eval_count", 0),
                    "detik_baca": r.get("prompt_eval_duration", 0) / 1e9,
                    "detik_tulis": r.get("eval_duration", 0) / 1e9,
                }, ensure_ascii=False) + "\n")
                f.flush()
                if i % 10 == 0 or i == len(sisa):
                    print(f"[{model}] {i}/{len(sisa)}", flush=True)
        ollama.lepas_semua()
