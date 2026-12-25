import argparse
import os
import sys

from .util import Galat, baca_config

DI_KONTAINER = ["data", "embed", "cari", "jawab", "laju", "ringkas"]


def _di_kontainer(tahap, cfg):
    from . import cari, data, embedding, jawab, laju, ringkas
    modul = {"data": data, "embed": embedding, "cari": cari, "jawab": jawab, "laju": laju, "ringkas": ringkas}
    for nama in DI_KONTAINER if tahap == "semua" else [tahap]:
        print(f"== {nama} ==", flush=True)
        modul[nama].jalankan(cfg)


def _di_windows(tahap, path_config, cfg):
    from . import cek, peluncur
    if tahap in ("cek", "semua"):
        print("== cek ==", flush=True)
        cek.jalankan(cfg)
    if tahap != "cek":
        sys.exit(peluncur.jalankan(tahap, path_config, cfg))


def main():
    p = argparse.ArgumentParser(prog="python -m ragabl", description="Eksperimen ablasi RAG")
    p.add_argument("tahap", choices=["cek", *DI_KONTAINER, "semua"])
    p.add_argument("--config", default="config/uji_coba.yaml")
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        cfg = baca_config(a.config)
        if os.environ.get("RAGABL_DALAM"):  # diisi oleh docker-compose.yml
            _di_kontainer(a.tahap, cfg)
        else:
            _di_windows(a.tahap, a.config, cfg)
    except Galat as e:
        sys.exit(f"\nBerhenti: {e}")


if __name__ == "__main__":
    main()
