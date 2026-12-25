"""Jalur permintaan dari program di dalam kontainer ke peluncur di Windows.

Program menulis satu baris berawalan TANDA ke stdout, lalu menunggu satu baris
jawaban di stdin. Dipakai untuk hal yang tidak bisa dilakukan dari dalam kontainer:
menyalakan database, serta membaca RAM dan VRAM laptop.
"""
import json
import sys

from .util import Galat

TANDA = "@@HOST "


def minta(nama, **arg):
    print(TANDA + json.dumps({"minta": nama, "arg": arg}), flush=True)
    baris = sys.stdin.readline()
    if not baris:
        raise Galat("Peluncur di Windows tidak menjawab. Jalankan lewat `python -m ragabl` di Windows.")
    balasan = json.loads(baris)
    if "galat" in balasan:
        raise Galat(balasan["galat"])
    return balasan["hasil"]
