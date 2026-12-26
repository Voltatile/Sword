"""Metrik jawaban dan uji statistik."""
import re
import string
import unicodedata
from collections import Counter
from statistics import NormalDist

import numpy as np

TIDAK_TAHU = "TIDAK TAHU"
# LLM kadang menolak dengan kalimat lain. Dicocokkan ke awal teks yang sudah dinormalkan ("N/A" jadi "n a").
MENOLAK_LAIN = re.compile(r"(tidak (ada (informasi|data|keterangan|jawaban)|diketahui|disebutkan|dijelaskan|"
                          r"ditemukan|tersedia)|n a)\b")


def normal(teks):
    teks = unicodedata.normalize("NFKC", teks).lower()
    teks = "".join(" " if c in string.punctuation or unicodedata.category(c).startswith("P") else c for c in teks)
    return " ".join(teks.split())


def f1(prediksi, acuan):
    p, a = normal(prediksi).split(), normal(acuan).split()
    sama = sum((Counter(p) & Counter(a)).values())
    if not sama:
        return 0.0
    presisi, recall = sama / len(p), sama / len(a)
    return 2 * presisi * recall / (presisi + recall)


def nilai(prediksi, daftar_acuan):
    n = normal(prediksi)
    skor = max(f1(prediksi, a) for a in daftar_acuan)
    return {
        "f1": skor,
        "em": float(any(n == normal(a) for a in daftar_acuan)),
        # Jawaban acuan muncul utuh di dalam jawaban model (batas kata dijaga).
        "memuat": float(any(re.search(rf"\b{re.escape(normal(a))}\b", n) for a in daftar_acuan if normal(a))),
        # Kalimat lain hanya dihitung kalau skornya 0, karena bisa jadi memang itu jawaban acuannya.
        "menolak": float(normal(TIDAK_TAHU) in n or (skor == 0 and bool(MENOLAK_LAIN.match(n)))),
    }


def uji_permutasi(a, b, ulangan=10000, seed=0):
    """Uji permutasi berpasangan dua sisi untuk selisih rata-rata."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if not d.any():
        return 1.0
    tanda = np.random.default_rng(seed).choice([-1, 1], size=(ulangan, len(d)))
    acak = np.abs((tanda * d).mean(axis=1))
    return float((np.sum(acak >= abs(d.mean()) - 1e-12) + 1) / (ulangan + 1))


def uji_setara(a, b, batas):
    """TOST berpasangan: p kecil berarti selisih rata-rata terbukti di dalam ±batas. Juga selang 90%."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rata, galat = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    if not galat:
        return (0.0 if abs(rata) < batas else 1.0), (rata, rata)
    # Pendekatan normal; memadai untuk ratusan pertanyaan ke atas.
    z = NormalDist()
    p = 1 - z.cdf((batas - abs(rata)) / galat)
    lebar = z.inv_cdf(0.95) * galat
    return p, (rata - lebar, rata + lebar)


def kappa(a, b):
    """Kappa Cohen untuk dua penilai. None bila keduanya memberi satu nilai yang sama untuk semua jawaban."""
    n = len(a)
    sepakat = sum(x == y for x, y in zip(a, b)) / n
    kebetulan = sum(a.count(k) * b.count(k) for k in set(a) | set(b)) / n**2
    return None if kebetulan == 1 else (sepakat - kebetulan) / (1 - kebetulan)


def holm(daftar_p):
    """Koreksi Holm untuk banyak perbandingan."""
    urut = np.argsort(daftar_p)
    hasil, tertinggi = [0.0] * len(daftar_p), 0.0
    for pangkat, i in enumerate(urut):
        tertinggi = max(tertinggi, min(1.0, (len(daftar_p) - pangkat) * daftar_p[i]))
        hasil[i] = tertinggi
    return hasil


def selang_bootstrap(x, ulangan=10000, seed=0):
    x = np.asarray(x, float)
    i = np.random.default_rng(seed).integers(0, len(x), (ulangan, len(x)))
    return tuple(float(v) for v in np.percentile(x[i].mean(axis=1), [2.5, 97.5]))
