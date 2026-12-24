import argparse
import sys

from . import cari, cek, data, embedding, jawab, ringkas
from .util import Galat, baca_config

TAHAP = {"cek": cek, "data": data, "embed": embedding, "cari": cari, "jawab": jawab, "ringkas": ringkas}


def main():
    p = argparse.ArgumentParser(prog="python -m ragabl", description="Eksperimen ablasi RAG")
    p.add_argument("tahap", choices=[*TAHAP, "semua"])
    p.add_argument("--config", default="config/uji_coba.yaml")
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        cfg = baca_config(a.config)
        for nama in TAHAP if a.tahap == "semua" else [a.tahap]:
            print(f"== {nama} ==", flush=True)
            TAHAP[nama].jalankan(cfg)
    except Galat as e:
        sys.exit(f"\nBerhenti: {e}")


if __name__ == "__main__":
    main()
