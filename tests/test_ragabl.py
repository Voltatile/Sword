import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import numpy as np
import pytest

from ragabl import data, embedding, jawab, metrik, ollama, ringkas
from ragabl.kontainer import urai_ram
from ragabl.util import Galat, tulis_json, tulis_jsonl


def test_pecah_menutup_semua_kata():
    kata = [str(i) for i in range(450)]
    chunk = data.pecah(" ".join(kata), 200, 40)
    assert all(len(c.split()) <= 200 for c in chunk)
    assert set(" ".join(chunk).split()) == set(kata)
    assert chunk[1].split()[0] == "160"
    assert data.pecah("a b c", 200, 40) == ["a b c"]
    assert len(data.pecah(" ".join(kata[:200]), 200, 40)) == 1


def test_nilai():
    assert metrik.nilai("Jakarta.", ["jakarta"]) == {"f1": 1.0, "em": 1.0, "memuat": 1.0, "menolak": 0.0}
    n = metrik.nilai("Ibu kotanya adalah Jakarta", ["Jakarta"])
    assert n["memuat"] == 1.0 and n["em"] == 0.0 and n["f1"] == pytest.approx(0.4)
    assert metrik.nilai("TIDAK TAHU.", ["1945"])["menolak"] == 1.0
    assert metrik.nilai("tahun 19450", ["1945"])["memuat"] == 0.0
    assert metrik.nilai("", ["1945"])["f1"] == 0.0


def test_statistik():
    assert metrik.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert metrik.uji_permutasi([1, 0, 1], [1, 0, 1]) == 1.0
    assert metrik.uji_permutasi([1.0] * 20, [0.0] * 20) < 0.001


def test_urai_ram():
    assert urai_ram("512MiB / 10GiB") == 512
    assert urai_ram("1.5GiB / 10GiB") == 1536
    assert urai_ram("") is None


def _sumber(n=8):
    tydi = [{"id": f"q{i}", "question_text": f"Siapa tokoh {i}?", "document_title": f"Artikel {i}",
             "passage_text": f"Tokoh nomor {i} bernama Budi{i} dan lahir di kota{i}.",
             "answers": [{"text": f"Budi{i}"}]} for i in range(n)]
    miracl = [{"title": f"Lain {i}", "text": f"Kalimat pengecoh nomor {i} tentang hal lain."} for i in range(50)]
    miracl.append({"title": "Artikel 1", "text": "Budi1 disebut lagi di artikel yang sama persis."})
    return tydi, miracl


ATUR = {"jumlah_pertanyaan": 3, "ukuran_korpus": 20, "tydiqa_train": True, "berkas_miracl": [0],
        "maks_kata_per_chunk": 200, "tumpang_tindih_kata": 40}


def test_susun_korpus():
    tydi, miracl = _sumber()
    korpus, tanya = data.susun(tydi[:4], tydi[4:], miracl, 1, ATUR)
    assert len(korpus) == 20 and len({c["id"] for c in korpus}) == 20
    teks = {c["id"]: c["teks"] for c in korpus}
    for q in tanya:
        assert all(q["jawaban"][0] in teks[i] for i in q["chunk_emas"])
    assert not any("artikel yang sama" in t for t in teks.values())
    assert data.susun(tydi[:4], tydi[4:], miracl, 1, ATUR) == (korpus, tanya)


def test_susun_menolak_korpus_kurang():
    tydi, miracl = _sumber()
    with pytest.raises(Galat, match="MIRACL kurang"):
        data.susun(tydi[:4], tydi[4:], miracl, 1, {**ATUR, "ukuran_korpus": 500})


class OllamaPalsu(BaseHTTPRequestHandler):
    chat = 0
    embed = 0

    def _balas(self, objek):
        isi = json.dumps(objek).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(isi)))
        self.end_headers()
        self.wfile.write(isi)

    def do_GET(self):
        self._balas({"version": "0", "models": [
            {"name": "m", "digest": "d", "details": {}, "size": 2**21, "size_vram": 2**20}]})

    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/embed":
            OllamaPalsu.embed += 1
            masuk = b["input"] if isinstance(b["input"], list) else [b["input"]]
            return self._balas({"embeddings": [[len(t), 1.0, 2.0] for t in masuk]})
        if self.path == "/api/chat":
            OllamaPalsu.chat += 1
            return self._balas({"message": {"content": "Budi5"}, "done_reason": "stop", "eval_count": 2,
                                "eval_duration": 10**9, "prompt_eval_count": 9, "prompt_eval_duration": 10**9})
        self._balas({})

    def log_message(self, *_):
        pass


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), OllamaPalsu)
    Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(ollama, "URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(jawab.kontainer, "matikan_semua", lambda: None)
    OllamaPalsu.chat = OllamaPalsu.embed = 0
    c = {"nama": "tes", "seed": 1, "data": ATUR, "dir_data": tmp_path / "data", "dir_hasil": tmp_path / "hasil",
         "embedding": {"model": "e", "batch": 6}, "pencarian": {"database": ["x", "y"], "top_k": 2},
         "jawaban": {"model": ["m"], "tanpa_rag": True, "cpu_saja": False, "num_ctx": 512, "num_predict": 8},
         "perkiraan_pertanyaan": 300}
    tydi, miracl = _sumber()
    korpus, tanya = data.susun(tydi[:4], tydi[4:], miracl, 1, ATUR)
    d = data._dir(c)
    tulis_jsonl(d / "korpus.jsonl", korpus)
    tulis_jsonl(d / "pertanyaan.jsonl", tanya)
    tulis_json(d / "info.json", {})
    yield c
    server.shutdown()


def test_embedding_lanjut_setelah_terputus(cfg, monkeypatch):
    asli, panggilan = ollama.embed, []

    def putus(model, teks):
        panggilan.append(len(teks))
        if len(panggilan) == 13:
            raise Galat("putus")
        return asli(model, teks)
    cfg["embedding"]["batch"] = 1
    monkeypatch.setattr(ollama, "embed", putus)
    with pytest.raises(Galat, match="putus"):
        embedding.jalankan(cfg)
    embedding.jalankan(cfg)
    vk, vp = embedding.muat_vektor(cfg)
    assert vk.shape == (20, 3) and vp.shape == (3, 3)
    assert np.allclose(np.linalg.norm(vk, axis=1), 1)
    # 1 cek dimensi + 11 chunk + 1 gagal, lalu lanjut dari chunk ke-10, lalu 3 pertanyaan.
    assert len(panggilan) == 13 + 10 + 3


def test_kelompok_menyatukan_hasil_identik():
    tanya = [{"qid": "1"}, {"qid": "2"}]
    sama = {"1": {"chunk": ["a"]}, "2": {"chunk": ["b"]}}
    beda = {"1": {"chunk": ["a"]}, "2": {"chunk": ["c"]}}
    k = ringkas._kelompok(["tanpa_rag", "x", "y", "z"], {"x": sama, "y": dict(sama), "z": beda}, tanya)
    assert k == {"tanpa_rag": "tanpa_rag", "x": "x=y", "z": "z"}


def test_jawab_dan_ringkas(cfg, capsys):
    korpus, tanya = data.muat(cfg)
    for db in ("x", "y"):
        baris = [{"qid": q["qid"], "chunk": [korpus[0]["id"], korpus[1]["id"]], "hit": 1} for q in tanya]
        if db == "y":
            baris[0]["chunk"] = baris[0]["chunk"][::-1]
        tulis_jsonl(cfg["dir_hasil"] / "pencarian" / f"{db}.jsonl", baris)
        tulis_json(cfg["dir_hasil"] / "pencarian" / f"{db}.json", dict.fromkeys(
            ("recall_eksak", "hit", "mrr", "p50_ms", "p95_ms", "detik_isi", "detik_indeks", "ram_mb",
             "ram_puncak_mb"), 1.0) | {"database": db})
    jawab.jalankan(cfg)
    # 3 tanpa RAG + 3 konteks sama + 1 konteks beda urutan + 1 pemanasan
    assert OllamaPalsu.chat == 8
    jawab.jalankan(cfg)
    assert OllamaPalsu.chat == 8
    ringkas.jalankan(cfg)
    teks = (cfg["dir_hasil"] / "ringkasan.md").read_text(encoding="utf-8")
    assert "tanpa_rag" in teks and "p_holm" in teks
    cfg["jawaban"]["num_ctx"] = 1024
    with pytest.raises(Galat, match="Pengaturan berubah"):
        jawab.jalankan(cfg)
