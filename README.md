# Ablasi RAG: LLM lokal × vector database

Kode eksperimen untuk membandingkan beberapa LLM lokal dan beberapa vector database pada RAG berbahasa Indonesia. Semuanya berjalan di komputer sendiri: tidak ada data yang dikirim ke API luar.

| Bagian | Pilihan |
|---|---|
| Vector database | Qdrant, pgvector, Milvus, dan FAISS Flat (pencarian eksak, sebagai acuan) |
| LLM (lewat Ollama) | Qwen3.5 4B, Gemma 4 E2B, Gemma 4 E4B, SEA-LION v4.5 E2B |
| Kondisi ablasi | Tanpa RAG, lalu RAG dengan tiap database |
| Embedding | bge-m3 (1.024 dimensi) |
| Pertanyaan | TyDiQA GoldP bahasa Indonesia |
| Korpus | Passage TyDiQA ditambah passage pengecoh dari MIRACL bahasa Indonesia |

## Persiapan di Windows

1. Pasang [Docker Desktop](https://www.docker.com/products/docker-desktop/), [Ollama](https://ollama.com/download), dan Python 3.12.
2. Beri Docker RAM yang cukup untuk Milvus. Buat berkas `%UserProfile%\.wslconfig` berisi:

   ```ini
   [wsl2]
   memory=10GB
   ```

   Lalu jalankan `wsl --shutdown` dan buka lagi Docker Desktop.
3. Buka PowerShell di folder ini:

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt

   ollama pull bge-m3
   ollama pull qwen3.5:4b
   ollama pull gemma4:e2b
   ollama pull gemma4:e4b
   ollama pull aisingapore/Gemma-SEA-LION-v4.5-E2B-IT:q4_k_m
   ```

Tutup aplikasi berat sebelum mulai, terutama perekam layar dan browser.

## Menjalankan

```powershell
.venv\Scripts\python -m ragabl cek                                    # apakah laptop siap
.venv\Scripts\python -m ragabl semua --config config/cek_cepat.yaml   # semua tahap tersambung?
.venv\Scripts\python -m ragabl semua --config config/uji_coba.yaml    # 30 pertanyaan
.venv\Scripts\python -m ragabl semua --config config/utama.yaml       # 300 pertanyaan
```

Lihat perkiraan waktu di hasil uji coba sebelum menjalankan `utama.yaml`.

Setiap tahap juga bisa dijalankan sendiri, dengan urutan `data`, `embed`, `cari`, `jawab`, `ringkas`. Tahap `embed` dan `jawab` melanjutkan dari posisi terakhir kalau terputus: jalankan lagi perintah yang sama.

## Cara kerjanya

1. **`data`** mengunduh dataset, memecah passage panjang, lalu mengambil sampel pertanyaan dengan seed tetap.
2. **`embed`** membuat vektor korpus dan pertanyaan.
3. **`cari`** menyalakan satu database, mengisi data, membangun indeks HNSW, menjalankan semua pertanyaan, menyimpan chunk yang ditemukan, lalu mematikan database itu sebelum lanjut ke berikutnya.
4. **`jawab`** berjalan saat semua database mati. Tiap LLM menjawab memakai chunk yang sudah disimpan. Kalau dua database menemukan chunk yang sama dengan urutan yang sama, jawabannya dibuat sekali dan dipakai bersama.
5. **`ringkas`** membuat tabel di `hasil/<nama>/`.

## Isi hasil

| Berkas | Isi |
|---|---|
| `ringkasan.md` | Semua tabel dalam satu berkas |
| `pencarian.csv` | Recall terhadap pencarian eksak, hit, MRR, latensi, waktu indeks, RAM |
| `mutu.csv` | F1 dengan selang 95%, exact match, jawaban termuat, tingkat menolak |
| `kecepatan.csv` | Detik per jawaban, token per detik, VRAM yang dipakai, perkiraan jam |
| `uji_statistik.csv` | Uji permutasi berpasangan dengan koreksi Holm |
| `jawaban.csv` | Setiap jawaban, untuk dibaca dan diperiksa manual |

## Yang perlu diingat saat membaca hasil

- **FAISS berjalan di dalam proses Python**, tanpa jaringan. Latensi dan RAM-nya tidak sebanding langsung dengan database lain. Pakai FAISS sebagai acuan recall.
- **Parameter HNSW disamakan** (`m`, `ef_construction`, `ef_search`), tetapi pengaturan lain memakai bawaan tiap database.
- **`hit` cenderung lebih rendah dari kenyataan**, karena chunk lain yang kebetulan memuat jawaban tidak dihitung benar.
- **Kecepatan LLM bergantung pada seberapa banyak model muat di GPU.** Kalau `vram_mb` jauh di bawah `ukuran_mb`, sebagian model berjalan di CPU. Untuk perbandingan tanpa GPU, isi `cpu_saja: true` dan ganti `nama` di config.
- **F1 dan exact match menghukum jawaban panjang.** Kolom `memuat` membantu melihat jawaban yang benar tetapi bertele-tele.
- **Sebagian label TyDiQA keliru.** Baca `jawaban.csv` sebelum menarik kesimpulan.

## Tes kode

```powershell
.venv\Scripts\python -m pytest
```

Tes ini memakai Ollama tiruan, jadi tidak butuh Docker atau model.

## Sumber data

- [TyDiQA GoldP](https://huggingface.co/datasets/khalidalt/tydiqa-goldp)
- [Korpus MIRACL](https://huggingface.co/datasets/miracl/miracl-corpus)
