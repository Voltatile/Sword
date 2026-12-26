import csv
import gzip
import json
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import numpy as np
import pytest

from ragabl import basisdata, cari, data, embedding, host, jawab, kontainer, laju, lingkungan, mesin, metrik, ollama, peluncur, penilaian, ringkas
from ragabl.kontainer import urai_ram
from ragabl.util import AKAR, Galat, baca_jsonl, sidik, tulis_json, tulis_jsonl, urutan_putaran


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


def test_pertanyaan_dari_train():
    tydi, miracl = _sumber()
    kembar = {**tydi[0], "id": "q0b", "question_text": "siapa tokoh 0", "passage_text": "Budi0 juga disebut di sini.",
              "answers": [{"text": "Budi0"}, {"text": "disebut di sini"}]}
    dari_dev = {**tydi[4], "id": "q4b"}
    korpus, tanya = data.susun([*tydi[:4], kembar, dari_dev], tydi[4:], miracl, 1,
                               {**ATUR, "jumlah_pertanyaan": 4, "pertanyaan_dari": "train"})
    # Kembaran disatukan dan pertanyaan yang juga ada di dev dibuang.
    assert {q["qid"] for q in tanya} == {"q0", "q1", "q2", "q3"}
    q0 = next(q for q in tanya if q["qid"] == "q0")
    assert q0["jawaban"] == ["Budi0", "disebut di sini"] and len(q0["chunk_emas"]) == 2


def _baris_facqa(tanya, bacaan, jawaban):
    """Satu baris CSV FacQA: daftar kata dalam bentuk teks, dan label B/I di kata-kata jawabannya."""
    kata, label = bacaan.split(), []
    for i, k in enumerate(kata):
        awal = any(kata[i:i + len(j.split())] == j.split() for j in jawaban)
        lanjut = any(kata[a:a + len(j.split())] == j.split() for j in jawaban for a in range(max(0, i - len(j.split()) + 1), i))
        label.append("B" if awal else "I" if lanjut else "O")
    return {"question": str(tanya.split()), "passage": str(kata), "seq_label": str(label)}


def test_rangkai_kata_facqa():
    assert data.rangkai("Jakarta , Kompas - Menteri ( 31/8 ) berkata , \" Ya . \"".split()) == (
        'Jakarta, Kompas - Menteri (31/8) berkata, "Ya."')
    assert data.rangkai("Konferensi ke - 7 tahun 1988 - 1998 naik 16,4 persen ?".split()) == (
        "Konferensi ke-7 tahun 1988-1998 naik 16,4 persen?")


def test_facqa_membuang_soal_menurut_aturan():
    bacaan = "Rektor Budi ( 50 ) dilantik di Bogor , kata Sari ."
    b = data.facqa([
        _baris_facqa("Di mana Budi dilantik ?", bacaan, ["Bogor"]),
        _baris_facqa("Siapa rektor sekarang ?", bacaan, ["Budi"]),
        _baris_facqa("Siapa saja yang disebut ?", bacaan, ["Budi", "Sari"]),
    ], "train")
    assert b[0] == {"id": "train-0", "question_text": "Di mana Budi dilantik?", "document_title": "",
                    "passage_text": "Rektor Budi (50) dilantik di Bogor, kata Sari.", "answers": [{"text": "Bogor"}]}
    # Soal yang dibuang tidak punya jawaban, tetapi bacaannya tetap dipakai sebagai pengecoh.
    assert [x["answers"] for x in b[1:]] == [[], []] and b[1]["passage_text"] == b[0]["passage_text"]


@pytest.mark.parametrize("tanya, jawaban, relatif", [
    ("Siapa presiden Mesir sekarang?", "Hosni Mubarak", True),
    ("Di mana pertemuan G-8 terakhir?", "Gleneagles", True),
    ("Berapa korban topan Katrina Agustus lalu?", "1.200", True),
    ("Tahun berapa kasus itu terjadi?", "Tahun lalu", True),
    # Tahunnya disebut, jadi jawabannya tetap berlaku kapan pun ditanyakan.
    ("Di mana topan Katrina melanda Agustus 2005 lalu?", "New Orleans", False),
    ("Siapa Direktur Lalu Lintas Polda Metro Jaya?", "Djoko", False),
    ("Apa film yang masuk nominasi FFI 2005?", "Detik Terakhir", False),
])
def test_waktu_relatif(tanya, jawaban, relatif):
    assert data.waktu_relatif(tanya, jawaban) is relatif


def test_kunci_data_facqa_ikut_versi_aturan(tmp_path, monkeypatch):
    c = {"seed": 1, "data": ATUR, "dir_data": tmp_path}
    f = {**c, "data": {**ATUR, "dataset": "facqa"}}
    lama, lama_f = data._dir(c), data._dir(f)
    assert lama.name == sidik([1, ATUR])  # kunci config TyDiQA tidak boleh berubah
    monkeypatch.setattr(data, "VERSI_FACQA", data.VERSI_FACQA + 1)
    assert data._dir(c) == lama and data._dir(f) != lama_f


def test_passage_facqa_yang_sama_disatukan():
    b = data.satukan_passage(data.facqa([
        _baris_facqa("Berapa produksinya ?", "Produksi PT A mencapai 3 , 6 juta ton .", ["3 , 6 juta ton"]),
        _baris_facqa("Apa yang diproduksi 3,6 juta ton ?", "Produksi PT A mencapai 3,6 juta ton .", ["PT A"]),
        _baris_facqa("Berapa produksi PT B ?", "Produksi PT B mencapai 3,6 juta ton .", ["3,6 juta ton"]),
    ], "train"))
    # Bacaan yang hanya beda spasi menjadi satu, dan jawabannya mengikuti tulisan di bacaan itu.
    assert [x["passage_text"] for x in b] == ["Produksi PT A mencapai 3,6 juta ton."] * 2 + ["Produksi PT B mencapai 3,6 juta ton."]
    assert [x["answers"][0]["text"] for x in b] == ["3,6 juta ton", "PT A", "3,6 juta ton"]


def test_susun_facqa(tmp_path, monkeypatch):
    baris = [_baris_facqa(f"Siapa tokoh {i} ?", f"Tokoh nomor {i} bernama Budi{i} , kata Kompas .", [f"Budi{i}"]) for i in range(6)]
    baris.append(_baris_facqa("Siapa tokoh sekarang ?", "Tokoh baru bernama Tono .", ["Tono"]))

    def unduh(url, tujuan):
        tujuan.parent.mkdir(parents=True, exist_ok=True)
        if tujuan.name.endswith(".gz"):
            with gzip.open(tujuan, "wt", encoding="utf-8") as f:
                f.writelines(json.dumps(m) + "\n" for m in _sumber()[1])
        else:
            bagian = {"train": baris[:4], "valid": baris[4:5], "test": baris[5:]}[tujuan.stem.split("-")[-1]]
            with open(tujuan, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, ["question", "passage", "seq_label"])
                w.writeheader()
                w.writerows(bagian)
        return tujuan
    monkeypatch.setattr(data, "_unduh", unduh)
    atur = {"dataset": "facqa", "jumlah_pertanyaan": 6, "ukuran_korpus": 20, "berkas_miracl": [0],
            "maks_kata_per_chunk": 200, "tumpang_tindih_kata": 40}
    c = {"seed": 1, "data": atur, "dir_data": tmp_path}
    data.jalankan(c)
    korpus, tanya = data.muat(c)
    teks = {x["id"]: x["teks"] for x in korpus}
    assert len(korpus) == 20 and sum(i.startswith("facqa-") for i in teks) == 7
    assert {q["qid"] for q in tanya} == {"train-0", "train-1", "train-2", "train-3", "valid-0", "test-0"}
    assert all(q["jawaban"][0] in teks[q["chunk_emas"][0]] for q in tanya)
    with pytest.raises(Galat, match="dataset"):
        data.jalankan({**c, "data": {**atur, "dataset": "lain"}})


def test_instruksi_sama():
    tanpa, rag = jawab.pesan("?", None, "sama"), jawab.pesan("?", ["a"], "sama")
    assert tanpa[0] == rag[0]
    assert jawab.pesan("?", None)[0] != jawab.pesan("?", ["a"])[0]
    with pytest.raises(Galat, match="instruksi"):
        jawab.instruksi({"jawaban": {"instruksi": "lain"}})


def test_uji_setara():
    acak = np.random.default_rng(0).normal(0, 0.1, 2000)
    p, (bawah, atas) = metrik.uji_setara(acak, np.zeros(2000), 0.03)
    assert p < 0.001 and -0.03 < bawah < atas < 0.03
    assert metrik.uji_setara(acak + 0.03, np.zeros(2000), 0.03)[0] > 0.05
    assert metrik.uji_setara([1, 0], [1, 0], 0.03) == (0.0, (0.0, 0.0))


def test_kappa():
    assert metrik.kappa(["1", "0", "1"], ["1", "0", "1"]) == 1.0
    assert metrik.kappa(["1", "1", "0", "0"], ["1", "0", "1", "0"]) == 0.0
    assert metrik.kappa(["1", "1"], ["1", "1"]) is None


def test_interaksi():
    sama = {(m, k): [0.5, 1.0, 0.0] * 20 for m in ("m", "n") for k in ("x", "y")}
    assert ringkas._uji_interaksi(sama, ["x", "y"])[0]["p"] == 1.0
    beda = {**sama, ("n", "y"): [0.0] * 60}
    h = ringkas._uji_interaksi(beda, ["x", "y"])[0]
    assert h["selisih_1"] == 0.0 and h["selisih_2"] == 0.5 and h["p_holm"] < 0.01


def test_perilaku_saat_dokumen_tidak_ditemukan():
    def baris(model, kondisi, qid, hit, menolak, f1):
        return {"model": model, "kondisi": kondisi, "qid": qid, "hit": hit, "menolak": menolak, "f1": f1}
    rinci = [baris(m, "tanpa_rag", "0", "", 1.0, 0.0) for m in ("hati", "nekat")]
    for i in range(20):
        # Soal yang sama tidak ditemukan di dua kondisi: tetap dihitung satu soal.
        rinci += [baris("hati", k, str(i), 0, 1.0, 0.0) for k in ("x", "y@8")]
        rinci += [baris("nekat", k, str(i), 0, 0.0, 0.0 if i else 0.5) for k in ("x", "y@8")]
        rinci += [baris(m, "y", str(i), 1, 0.0, 1.0) for m in ("hati", "nekat")]
    tabel, uji = ringkas._perilaku(rinci)
    t = {(b["dokumen"], b["model"]): b for b in tabel}
    assert t["tidak ditemukan", "hati"]["soal"] == 20
    assert t["tidak ditemukan", "hati"]["menolak"] == 1.0 and t["tidak ditemukan", "hati"]["f1_nol"] == 0.0
    assert t["tidak ditemukan", "nekat"]["menolak"] == 0.0 and t["tidak ditemukan", "nekat"]["f1_nol"] == 0.95
    assert t["ditemukan", "hati"]["menolak"] == 0.0
    u = {b["dokumen"]: b for b in uji}
    assert u["tidak ditemukan"]["selisih"] == 1.0 and u["tidak ditemukan"]["p_holm"] < 0.01
    assert u["ditemukan"]["p"] == 1.0
    # Tanpa satu pun dokumen yang terlewat, bagian itu tidak ditampilkan.
    assert {b["dokumen"] for b in ringkas._perilaku([b for b in rinci if b["hit"] != 0])[0]} == {"ditemukan"}


@pytest.mark.parametrize("jawaban, acuan, menolak", [
    ("TIDAK TAHU", "1945", 1), ("Tidak ada informasi.", "1945", 1), ("Tidak disebutkan", "1945", 1),
    ("N/A", "1945", 1), ("Tidak diketahui", "tidak diketahui", 0),     # memang itu jawabannya
    ("Tidak", "rumput kering", 0), ("Tidak ada", "dua anak", 0), ("Nama Sari", "Budi", 0),
])
def test_menolak_dengan_kalimat_lain(jawaban, acuan, menolak):
    assert metrik.nilai(jawaban, [acuan])["menolak"] == menolak


def test_asal_kesalahan():
    def baris(kondisi, hit, menolak, f1):
        return {"model": "m", "kondisi": kondisi, "hit": hit, "menolak": menolak, "f1": f1}
    rinci = [baris("tanpa_rag", "", 0.0, 0.0),
             baris("x", 1, 0.0, 0.5), baris("x", 0, 0.0, 1.0),     # benar, walau chunk emasnya terlewat
             baris("x", 0, 1.0, 0.0), baris("x", 0, 0.0, 0.4),     # chunk emas tidak ditemukan
             baris("x", 1, 1.0, 0.0),                              # ditemukan, LLM menolak
             baris("x", 1, 0.0, 0.0), baris("x", 1, 0.0, 0.49),    # ditemukan, LLM keliru
             baris("x", 1, 0.0, 1.0),
             baris("x@8", 0, 1.0, 0.0)]
    a, b = ringkas._asal_kesalahan(rinci)
    assert (a["kondisi"], b["kondisi"]) == ("x", "x@8")
    assert [a[k] for k in ("benar", "tidak_ditemukan", "ditemukan_menolak", "ditemukan_keliru")] == [3 / 8, 2 / 8, 1 / 8, 2 / 8]
    assert b["tidak_ditemukan"] == 1.0 and b["benar"] == 0.0


def test_mutu_menurut_posisi_dokumen():
    def baris(kondisi, qid, posisi, f1):
        return {"model": "m", "kondisi": kondisi, "qid": qid, "posisi": posisi, "f1": f1}
    rinci = [baris("tanpa_rag", "1", "", 0.0),
             # Soal 1 di posisi 1 pada dua kondisi: dihitung satu soal, F1-nya dirata-ratakan.
             baris("x", "1", 1, 1.0), baris("y", "1", 1, 0.0), baris("x", "2", 1, 1.0),
             baris("y", "2", 3, 0.2), baris("x", "3", 0, 0.1)]
    assert [(b["posisi"], b["soal"], b["f1"]) for b in ringkas._posisi(rinci)] == [
        (1, 2, 0.75), (3, 1, 0.2), ("tidak ditemukan", 1, 0.1)]


def test_penilaian_manual(tmp_path):
    cfg = {"penilaian_manual": 4, "seed": 1, "dir_hasil": tmp_path}
    rinci = [{"model": m, "kondisi": k, "qid": str(i), "pertanyaan": "p", "acuan": "a", "jawaban": f"j{i}", "f1": i / 4}
             for m in ("m1", "m2") for k in ("tanpa_rag", "x", "y") for i in range(5)]
    assert "0 dari 4" in penilaian.jalankan(cfg, rinci)[1]
    for nama, pemisah in (("penilai_1", ","), ("penilai_2", ";")):
        path = tmp_path / "penilaian" / f"{nama}.csv"
        teks = path.read_text(encoding="utf-8-sig")
        assert "m1" not in teks and "m2" not in teks
        baris = list(csv.DictReader(teks.splitlines()))
        # Tanpa huruf ini, ID seperti 1234567890123456 atau 12345e10 diubah Excel menjadi angka.
        assert all(b["id"].startswith("j") for b in baris)
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, list(baris[0]), delimiter=pemisah)
            w.writeheader()
            w.writerows({**b, "benar": "1" if b["jawaban_llm"] > "j1" else "0"} for b in baris)
    assert "Sepakat 100.0%" in penilaian.jalankan(cfg, rinci)[1]
    with pytest.raises(Galat, match="tidak cocok"):
        penilaian.jalankan(cfg, [{**b, "jawaban": "baru"} for b in rinci])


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
    monkeypatch.setattr(host, "minta", lambda nama, **arg: {
        "longgar": {"ram_bebas_gb": 8.0, "vram_terpakai_mb": 500}, "vram": 1500,
        "ram_bebas": 7.5, "lapisan_gpu": ["5/9"], "pantau_gpu_mulai": None,
        "pantau_gpu_selesai": {"detik": 4.0, "sampel": 8, "daya_w": 30.0, "suhu_awal_c": 50.0, "suhu_maks_c": 61.0,
                               "clock_mhz": 1500.0, "pakai_%": 90.0, "melambat_karena_panas_%": 0.0}}[nama])
    OllamaPalsu.chat = OllamaPalsu.embed = 0
    c = {"nama": "tes", "seed": 1, "data": ATUR, "dir_data": tmp_path / "data", "dir_hasil": tmp_path / "hasil",
         "embedding": {"model": "e", "batch": 6}, "pencarian": {"database": ["x", "y"], "top_k": 2},
         "jawaban": {"model": ["m"], "tanpa_rag": True, "cpu_saja": False, "num_ctx": 512, "num_predict": 8},
         "kecepatan": {"pertanyaan": 2, "putaran": 3}, "perkiraan_pertanyaan": 300}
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
            ("recall_eksak", "hit", "mrr", "p50_ms", "p50_min-maks", "p95_ms", "detik_isi", "detik_indeks",
             "indeks_min-maks", "ram_mb", "ram_puncak_mb"), 1.0) | {"database": db})
    jawab.jalankan(cfg)
    # 3 tanpa RAG + 3 konteks sama + 1 konteks beda urutan + 1 pemanasan
    assert OllamaPalsu.chat == 8
    jawab.jalankan(cfg)
    assert OllamaPalsu.chat == 8
    ringkas.jalankan(cfg)
    teks = (cfg["dir_hasil"] / "ringkasan.md").read_text(encoding="utf-8")
    assert "tanpa_rag" in teks and "p_holm" in teks and "Kecepatan LLM" not in teks

    laju.jalankan(cfg)
    # 3 putaran, masing-masing 1 pemanasan + 2 pertanyaan
    assert OllamaPalsu.chat == 8 + 9
    laju.jalankan(cfg)
    assert OllamaPalsu.chat == 8 + 9
    # Jawaban untuk konteks yang sudah tidak dipakai tidak boleh ikut dihitung.
    for path in (cfg["dir_hasil"] / "jawaban").glob("*.jsonl"):
        isi = list(baca_jsonl(path))
        tulis_jsonl(path, [*isi, {**isi[-1], "kunci": "lama"}])
    ringkas.jalankan(cfg)
    kecepatan = (cfg["dir_hasil"] / "kecepatan.csv").read_text(encoding="utf-8").splitlines()
    baris = dict(zip(kecepatan[0].split(","), kecepatan[1].split(",")))
    assert float(baris["konteks_unik/tanya"]) == pytest.approx(4 / 3)
    assert baris["putaran"] == "3" and float(baris["token_tulis/s"]) == 1.0 and baris["vram_mb"] == "1000"
    assert len((cfg["dir_hasil"] / "kecepatan_putaran.csv").read_text(encoding="utf-8").splitlines()) == 4
    gpu = (cfg["dir_hasil"] / "gpu.csv").read_text(encoding="utf-8").splitlines()
    gpu = dict(zip(gpu[0].split(","), gpu[1].split(",")))
    # 30 watt selama 4 detik untuk 2 jawaban
    assert float(gpu["joule/jawaban"]) == 60.0 and float(gpu["suhu_maks_c"]) == 61.0
    # Hasil lama yang belum mencatat GPU tetap bisa diringkas.
    for path in (cfg["dir_hasil"] / "laju").glob("*.json"):
        isi = json.loads(path.read_text(encoding="utf-8"))
        tulis_json(path, {**isi, "gpu": None} if path.name.startswith("1-") else {k: v for k, v in isi.items() if k != "gpu"})
    (cfg["dir_hasil"] / "gpu.csv").unlink()
    ringkas.jalankan(cfg)
    assert not (cfg["dir_hasil"] / "gpu.csv").exists()
    # Konteks berubah: kecepatan lama tidak boleh dipakai diam-diam.
    path = cfg["dir_hasil"] / "pencarian" / "x.jsonl"
    tulis_jsonl(path, [{**b, "chunk": b["chunk"][:1]} for b in baca_jsonl(path)])
    with pytest.raises(Galat, match="Pengaturan berubah"):
        laju.jalankan(cfg)
    cfg["jawaban"]["num_ctx"] = 1024
    with pytest.raises(Galat, match="Pengaturan berubah"):
        jawab.jalankan(cfg)


def test_urutan_model_bergantian():
    u = urutan_putaran(4, 4)
    assert all(sorted(x) == [0, 1, 2, 3] for x in u)
    assert all(len({x[g] for x in u}) == 4 for g in range(4))
    pasangan = [(a, b) for x in u for a, b in zip(x, x[1:])]
    assert len(set(pasangan)) == len(pasangan)
    assert urutan_putaran(1, 2) == [[0], [0]]


def test_laptop_sibuk_ditunggu_lalu_dihentikan(monkeypatch):
    batas = {"ram_bebas_gb": 4, "vram_terpakai_mb": 1000}
    sibuk, longgar = {"ram_bebas_gb": 1, "vram_terpakai_mb": 500}, {"ram_bebas_gb": 6, "vram_terpakai_mb": 500}
    # VRAM masih turun dari 900 ke 500: tunggu sampai dua bacaan berturut-turut sama.
    bacaan = iter([sibuk, {**longgar, "vram_terpakai_mb": 900}, longgar, longgar])
    monkeypatch.setattr(mesin, "keadaan", lambda: next(bacaan))
    assert mesin.tunggu_longgar(batas, jeda=0) == longgar
    assert next(bacaan, None) is None
    monkeypatch.setattr(mesin, "keadaan", lambda: {**longgar, "vram_terpakai_mb": 1500})
    with pytest.raises(Galat, match="Laptop sedang sibuk"):
        mesin.tunggu_longgar(batas, sabar=0, jeda=0)


def test_cache_dikosongkan_sebelum_menunggu(monkeypatch):
    urutan = []
    monkeypatch.setattr(peluncur.kontainer, "kosongkan_cache", lambda: urutan.append("kosongkan"))
    monkeypatch.setattr(peluncur.mesin, "tunggu_longgar", lambda batas: urutan.append("tunggu") or {"ram_bebas_gb": 7})
    assert peluncur.Pelayan({"pengaman": {}}).longgar() == {"ram_bebas_gb": 7}
    assert urutan == ["kosongkan", "tunggu"]


def test_kosongkan_cache_dicoba_ulang_lalu_gagal(monkeypatch):
    kode, dipanggil, jeda = iter([1, 0, 1, 1, 1]), [], []
    monkeypatch.setattr(kontainer.time, "sleep", jeda.append)

    def tiruan(perintah, **_):
        dipanggil.append(perintah)
        return subprocess.CompletedProcess(perintah, next(kode), "", "rusak")

    monkeypatch.setattr(kontainer.subprocess, "run", tiruan)
    kontainer.kosongkan_cache()
    assert len(dipanggil) == 2 and "drop_caches" in dipanggil[0][-1]
    with pytest.raises(Galat, match="rusak"):
        kontainer.kosongkan_cache()
    assert len(dipanggil) == 5
    # Ada jeda antar percobaan, tetapi tidak setelah percobaan terakhir.
    assert len(jeda) == 3 and min(jeda) >= 10


def test_kosongkan_cache_tahan_gangguan_windows(monkeypatch):
    hasil = iter([OSError("memori habis"), subprocess.CompletedProcess([], 0, "", "")])

    def tiruan(perintah, **_):
        x = next(hasil)
        if isinstance(x, Exception):
            raise x
        return x

    monkeypatch.setattr(kontainer.time, "sleep", lambda _: None)
    monkeypatch.setattr(kontainer.subprocess, "run", tiruan)
    kontainer.kosongkan_cache()
    assert next(hasil, None) is None


def test_ringkas_gpu():
    baris = ["30.0, 50, 90, 1500, Not Active, Not Active", "50.0, 70, 100, 1000, Active, Not Active",
             "[N/A], [N/A], [N/A], [N/A], Not Active, Not Active", "40.0, 60"]
    g = mesin.ringkas_gpu(baris, 10.0)
    assert (g["sampel"], g["daya_w"], g["suhu_awal_c"], g["suhu_maks_c"], g["clock_mhz"]) == (2, 40.0, 50.0, 70.0, 1250.0)
    assert g["melambat_karena_panas_%"] == 50.0 and g["detik"] == 10.0
    assert mesin.ringkas_gpu([], 10.0) is None


def test_pemantau_gpu_mencatat_dan_tidak_menghentikan_pengujian():
    isi = "import time\nfor _ in range(3): print('30.0, 50, 90, 1500, Not Active, Not Active', flush=True)\ntime.sleep(60)"
    p = mesin.PemantauGpu([sys.executable, "-c", isi])
    p.mulai()
    akhir = time.monotonic() + 20
    while len(p.baris) < 3 and time.monotonic() < akhir:
        time.sleep(0.05)
    g = p.selesai()
    assert g["sampel"] == 3 and g["daya_w"] == 30.0 and 0 < g["detik"] < 25
    # Tanpa GPU NVIDIA, atau sensornya gagal: data ini kosong, pengujian jalan terus.
    for perintah in (["perintah-yang-tidak-ada"], [sys.executable, "-c", "raise SystemExit(1)"]):
        p = mesin.PemantauGpu(perintah)
        p.mulai()
        assert p.selesai() is None


def test_urai_disk(monkeypatch):
    teks = "4\t/qdrant/storage/aliases\n2048\t/qdrant/storage/collections\n3072\t/qdrant/storage\n"
    monkeypatch.setattr(kontainer, "compose", lambda *_, **__: teks)
    assert kontainer.disk("qdrant") == {"mb": 3.0, "rincian": {"aliases": 0.0, "collections": 2.0}}
    monkeypatch.setattr(kontainer, "compose", lambda *_, **__: "")
    assert kontainer.disk("qdrant") is None


def test_gabung_tanpa_catatan_disk():
    lama = {"p50_ms": 1.0, "disk_mb": None}
    assert "disk_mb" not in cari._gabung("x", [lama, {**lama, "disk_mb": 5.0}], ("p50_ms", "disk_mb"))
    assert cari._gabung("x", [{**lama, "disk_mb": 3.0}, {**lama, "disk_mb": 5.0}], ("p50_ms", "disk_mb"))["disk_mb"] == 4.0


def _peluncur(monkeypatch, capfd, isi_program):
    """Jalankan program kecil di proses lain, dilayani peluncur yang asli tanpa Docker."""
    dibersihkan = []
    monkeypatch.setattr(peluncur.kontainer, "bersihkan", lambda: dibersihkan.append(1))
    monkeypatch.setattr(peluncur.kontainer, "lingkungan_proses", lambda: None)
    monkeypatch.setattr(peluncur.kontainer, "ram_mb", lambda db: 12.5)
    monkeypatch.setattr(peluncur.mesin, "vram_terpakai_mb", lambda: 700)
    program = "from ragabl import host\nfrom ragabl.util import Galat\n" + isi_program
    kode = peluncur._hubungkan([sys.executable, "-X", "utf8", "-c", program], peluncur.Pelayan({"pengaman": {}}))
    assert dibersihkan
    return kode, capfd.readouterr()


def test_program_dan_peluncur_saling_menjawab(monkeypatch, capfd):
    kode, keluar = _peluncur(monkeypatch, capfd, """
print("mulai é")
print(host.minta("vram"), host.minta("ram", db="qdrant"))
for nama in ("tidak_ada", "_layani"):
    try:
        host.minta(nama)
    except Galat as e:
        print("ditolak:", e)
raise SystemExit(3)
""")
    assert kode == 3
    assert keluar.out.splitlines() == ["mulai é", "700 12.5", "ditolak: Permintaan tidak dikenal: tidak_ada",
                                       "ditolak: Permintaan tidak dikenal: _layani"]


def test_program_mati_di_tengah_jalan(monkeypatch, capfd):
    kode, _ = _peluncur(monkeypatch, capfd, """
import json, os
print(host.TANDA + json.dumps({"minta": "vram", "arg": {}}), flush=True)
os._exit(7)
""")
    assert kode == 7


def test_config_harus_di_folder_config():
    assert peluncur._jalur_config(AKAR / "config" / "utama.yaml") == "config/utama.yaml"
    with pytest.raises(Galat, match="folder"):
        peluncur._jalur_config(AKAR / "README.md")


def test_cari_beberapa_putaran(cfg, monkeypatch):
    urutan = []

    class Tiruan(basisdata.Faiss):
        def isi(self, vektor):
            urutan.append(self.nama)
            super().isi(vektor)

    monkeypatch.setattr(basisdata, "KELAS", {n: type(n, (Tiruan,), {"nama": n}) for n in ("x", "y")})
    cfg["pencarian"] |= {"hnsw": {}, "pemanasan": 1, "ulangan": 2, "putaran": 2}
    embedding.jalankan(cfg)
    cari.jalankan(cfg)
    assert urutan == ["x", "y", "y", "x"]
    u = json.loads((cfg["dir_hasil"] / "pencarian" / "y.json").read_text(encoding="utf-8"))
    assert u["putaran"] == 2 and u["recall_eksak"] == 1.0 and "-" in u["p50_min-maks"]
    # Terputus sebelum putaran kedua y selesai: hanya bagian itu yang diulang.
    (cfg["dir_hasil"] / "pencarian" / "putaran" / "2-y.json").unlink()
    cari.jalankan(cfg)
    assert urutan == ["x", "y", "y", "x", "y"]
    cfg["pencarian"]["top_k"] = 1
    with pytest.raises(Galat, match="Pengaturan berubah"):
        cari.jalankan(cfg)


def test_ef_search_lain_sampai_ringkasan(cfg, monkeypatch):
    class Tiruan(basisdata.Faiss):
        ef = 64

        def atur_ef(self, ef):
            self.ef = ef

        def cari(self, v, k):
            hasil = super().cari(v, k)
            return hasil if self.ef == 64 else hasil[::-1][:1]

    monkeypatch.setattr(basisdata, "KELAS", {"faiss": basisdata.Faiss, "x": Tiruan})
    cfg["pencarian"] |= {"database": ["faiss", "x"], "hnsw": {"ef_search": 64}, "ef_search_lain": [8],
                         "pemanasan": 1, "ulangan": 2, "putaran": 2}
    cfg |= {"batas_setara": 0.03, "penilaian_manual": 2}
    cfg["jawaban"]["instruksi"] = "sama"
    embedding.jalankan(cfg)
    cari.jalankan(cfg)
    u = json.loads((cfg["dir_hasil"] / "pencarian" / "x@8.json").read_text(encoding="utf-8"))
    assert u["recall_eksak"] == 0.5
    assert json.loads((cfg["dir_hasil"] / "pencarian" / "x.json").read_text(encoding="utf-8"))["recall_eksak"] == 1.0
    jawab.jalankan(cfg)
    # 3 tanpa RAG + 3 dipakai bersama faiss dan x + 3 dari x@8 + 1 pemanasan
    assert OllamaPalsu.chat == 10
    ringkas.jalankan(cfg)
    teks = (cfg["dir_hasil"] / "ringkasan.md").read_text(encoding="utf-8")
    assert "ef_search lain" in teks and "| ef_search | m | x@8 | x |" in teks
    assert "Penilaian manual" in teks
    cfg["pencarian"]["ef_search_lain"] = [1]
    with pytest.raises(Galat, match="minimal sebesar top_k"):
        cari.jalankan(cfg)


def test_lingkungan_berbeda_ditolak(tmp_path, monkeypatch):
    cfg = {"dir_hasil": tmp_path}
    isi = {"docker": {"versi": "1"}, "ollama": {"model": {"a": "d1"}}, "kode": {"cari": 1}}
    monkeypatch.setattr(lingkungan, "kumpulkan", lambda *_: isi)
    lingkungan.catat(cfg, "cari", "i")
    isi = {"docker": {"versi": "1"}, "ollama": {"model": {"b": "d2"}}, "kode": {"jawab": 2}}
    lingkungan.catat(cfg, "jawab", "i")
    x = json.loads((tmp_path / "lingkungan.json").read_text(encoding="utf-8"))
    assert x["ollama"]["model"] == {"a": "d1", "b": "d2"} and x["kode"] == {"cari": 1, "jawab": 2}
    isi = {**isi, "docker": {"versi": "2"}}
    with pytest.raises(Galat, match="docker.versi: 1 -> 2"):
        lingkungan.catat(cfg, "jawab", "i")


def test_hanya_satu_pengujian(monkeypatch):
    monkeypatch.setattr(peluncur, "PORT_KUNCI", 0)
    with peluncur._kunci() as s:
        monkeypatch.setattr(peluncur, "PORT_KUNCI", s.getsockname()[1])
        with pytest.raises(Galat, match="pengujian lain"):
            peluncur._kunci()
    peluncur._kunci().close()


def test_milvus_menggabung_sampai_satu_segmen(monkeypatch):
    class Klien:
        segmen, perintah = [28, 30, 42], 0

        def list_persistent_segments(self, _):
            return [type("Segmen", (), {"num_rows": n}) for n in self.segmen]

        def compact(self, _):
            self.perintah += 1
            self.segmen = [self.segmen[0], sum(self.segmen[1:])] if len(self.segmen) > 2 else [sum(self.segmen)]
            return self.perintah

        def get_compaction_state(self, _):
            return "Completed"

    monkeypatch.setattr(basisdata.time, "sleep", lambda _: None)
    db = object.__new__(basisdata.Milvus)
    db.k, db.n = Klien(), 100
    db._gabung_segmen()
    assert db.k.segmen == [100] and db.k.perintah == 2
    db._gabung_segmen()  # sudah satu segmen: tidak perlu digabung lagi
    assert db.k.perintah == 2


def test_embed_menunggu_saat_port_windows_habis(monkeypatch):
    penuh = 'Ollama menjawab 400: {"error":"bind: the system lacked sufficient buffer space or because a queue was full."}'
    jawaban, jeda = [Galat(penuh), Galat(penuh), {"embeddings": [[1.0]]}], []

    def panggil(*_):
        j = jawaban.pop(0)
        if isinstance(j, Galat):
            raise j
        return j
    monkeypatch.setattr(ollama, "_panggil", panggil)
    monkeypatch.setattr(ollama.time, "sleep", jeda.append)
    assert ollama.embed("e", ["a"]) == [[1.0]] and jeda == [30, 30]

    jawaban[:] = [Galat("Ollama menjawab 400: input terlalu panjang")]
    with pytest.raises(Galat, match="terlalu panjang"):
        ollama.embed("e", ["a"])
    jawaban[:] = [Galat(penuh)] * 50
    with pytest.raises(Galat, match="buffer space"):
        ollama.embed("e", ["a"])
    assert len(jeda) == 12
