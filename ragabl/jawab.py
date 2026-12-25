"""Tahap 2: LLM menjawab memakai chunk yang sudah disimpan di tahap 1."""
import json
import os
import re
import time

from . import host, ollama
from .data import muat
from .metrik import TIDAK_TAHU
from .util import Galat, baca_jsonl, kondisi_rag, sidik, tulis_json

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
# Dipakai di semua kondisi bila `instruksi: sama`, supaya yang berbeda hanya ada atau tidaknya konteks.
SISTEM_SAMA = (
    "Kamu menjawab pertanyaan. "
    "Jawab sesingkat mungkin dalam bahasa Indonesia: cukup nama, angka, tanggal, atau frasa pendek, tanpa penjelasan. "
    f"Jika kamu tidak tahu jawabannya, tulis {TIDAK_TAHU}."
)
SISTEM = {"berbeda": (SISTEM_TANPA_RAG, SISTEM_RAG), "sama": (SISTEM_SAMA, SISTEM_SAMA)}


def instruksi(cfg):
    pilihan = cfg["jawaban"].get("instruksi", "berbeda")
    if pilihan not in SISTEM:
        raise Galat(f"jawaban.instruksi harus salah satu dari {list(SISTEM)}")
    return pilihan


def pesan(pertanyaan, konteks, jenis="berbeda"):
    tanpa_rag, rag = SISTEM[jenis]
    if konteks is None:
        return [{"role": "system", "content": tanpa_rag},
                {"role": "user", "content": f"Pertanyaan: {pertanyaan}\nJawaban singkat:"}]
    isi = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(konteks, 1))
    return [{"role": "system", "content": rag},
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
    for db in kondisi_rag(cfg):
        path = cfg["dir_hasil"] / "pencarian" / f"{db}.jsonl"
        if not path.exists():
            raise Galat(f"Hasil pencarian {db} belum ada. Jalankan tahap cari dulu.")
        for b in baca_jsonl(path):
            if b["qid"] not in per_id:
                raise Galat(f"Hasil pencarian {db} berasal dari data lama. Jalankan ulang tahap cari.")
            tugas[kunci_konteks(b["qid"], b["chunk"])] = (per_id[b["qid"]], b["chunk"])
    return tugas


def opsi_model(cfg):
    j = cfg["jawaban"]
    # Ditulis lengkap karena tiap model membawa nilai bawaan sendiri: Qwen presence_penalty 1,5,
    # dan Gemma 4 model draft untuk mempercepat tulisan (draft_num_predict).
    opsi = {"temperature": 0, "seed": cfg["seed"], "num_ctx": j["num_ctx"], "num_predict": j["num_predict"],
            "presence_penalty": 0.0, "frequency_penalty": 0.0, "repeat_penalty": 1.0, "draft_num_predict": 0}
    return opsi | ({"num_gpu": 0} if j["cpu_saja"] else {})


def pengaturan(cfg, model):
    """Semua hal yang membuat hasil lama tidak boleh dicampur dengan hasil baru bila berubah."""
    jenis = instruksi(cfg)
    return {"model": model, "opsi": opsi_model(cfg),
            "prompt": sidik([pesan("?", None, jenis), pesan("?", ["a", "b"], jenis)]),
            "ollama": ollama.versi(), "digest": ollama.model_terpasang()[model]["digest"],
            "program": os.environ.get("RAGABL_TAG", "")}


def muat_model(cfg, model):
    """Muat satu model ke memori yang bersih dan catat keadaannya."""
    ollama.lepas_semua()
    keadaan = host.minta("longgar")
    t = time.perf_counter()
    # Panggilan pemanasan: waktu memuat model tidak tercampur ke jawaban pertama.
    ollama.chat(model, pesan("Apa ibu kota Indonesia?", None, instruksi(cfg)), opsi_model(cfg))
    detik_muat = time.perf_counter() - t
    aktif = ollama.model_aktif()[0]
    return {
        "detik_muat": detik_muat, "kuantisasi": aktif["details"].get("quantization_level"),
        # Ukuran berkas model; `size` dari /api/ps tidak konsisten antar model.
        "ukuran_mb": round(ollama.model_terpasang()[aktif["name"]]["size"] / 2**20),
        "lapisan_gpu": host.minta("lapisan_gpu"),
        "vram_mb": max(0, host.minta("vram") - keadaan["vram_terpakai_mb"]),
        "sebelum_dimuat": keadaan,
    }


def tanya(model, q, isi, opsi, jenis):
    t = time.perf_counter()
    r = ollama.chat(model, pesan(q["pertanyaan"], isi, jenis), opsi)
    return {
        "qid": q["qid"], "rag": isi is not None, "jawaban": r["message"]["content"].strip(),
        "berhenti": r.get("done_reason"), "detik": time.perf_counter() - t,
        "token_masuk": r.get("prompt_eval_count", 0), "token_cache": r.get("prompt_eval_cached_count", 0),
        "token_keluar": r.get("eval_count", 0),
        "detik_baca": r.get("prompt_eval_duration", 0) / 1e9,
        "detik_tulis": r.get("eval_duration", 0) / 1e9,
    }


def jalankan(cfg):
    korpus, pertanyaan = muat(cfg)
    teks = {c["id"]: c["teks"] for c in korpus}
    tugas = daftar_tugas(cfg, pertanyaan)
    opsi = opsi_model(cfg)
    for model in cfg["jawaban"]["model"]:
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

        tulis_json(path_info, {"pengaturan": atur, **muat_model(cfg, model)})
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            for i, (kunci, q, chunk) in enumerate(sisa, 1):
                isi = None if chunk is None else [teks[c] for c in chunk]
                f.write(json.dumps({"kunci": kunci, **tanya(model, q, isi, opsi, instruksi(cfg))}, ensure_ascii=False) + "\n")
                f.flush()
                if i % 10 == 0 or i == len(sisa):
                    print(f"[{model}] {i}/{len(sisa)}", flush=True)
        ollama.lepas_semua()
