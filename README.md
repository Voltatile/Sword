# Ablasi RAG: LLM lokal × vector database

Kode eksperimen untuk membandingkan beberapa LLM lokal dan beberapa vector database pada RAG berbahasa Indonesia. Semuanya berjalan di komputer sendiri: tidak ada data yang dikirim ke API luar.

**Hasil eksperimennya ada di [HASIL.md](HASIL.md).**

| Bagian | Pilihan |
|---|---|
| Vector database | Qdrant, pgvector, Milvus, dan FAISS Flat (pencarian eksak, sebagai acuan) |
| LLM (lewat Ollama) | Qwen3.5 4B, Gemma 4 E2B, Gemma 4 E4B, SEA-LION v4.5 E2B |
| Kondisi ablasi | Tanpa RAG, lalu RAG dengan tiap database |
| Embedding | bge-m3 (1.024 dimensi) |
| Pertanyaan | TyDiQA GoldP bahasa Indonesia (Wikipedia). Uji kedua memakai FacQA (berita) |
| Korpus | Passage dari dataset pertanyaan ditambah passage pengecoh dari MIRACL bahasa Indonesia |

## Persiapan di Windows

1. Pasang [Docker Desktop](https://www.docker.com/products/docker-desktop/), [Ollama](https://ollama.com/download), dan Python 3.12.
2. Beri Docker RAM yang cukup untuk database (6 GB) dan program (3 GB). Buat berkas `%UserProfile%\.wslconfig` berisi:

   ```ini
   [wsl2]
   memory=10GB
   ```

   Lalu jalankan `wsl --shutdown` dan buka lagi Docker Desktop.
3. Buka PowerShell di folder ini:

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.lock.txt

   ollama pull bge-m3
   ollama pull qwen3.5:4b
   ollama pull gemma4:e2b
   ollama pull gemma4:e4b
   ollama pull aisingapore/Gemma-SEA-LION-v4.5-E2B-IT:q4_k_m
   ```

Tutup aplikasi berat sebelum mulai, terutama perekam layar dan browser. Jangan perbarui Ollama sampai eksperimen selesai: versinya dicatat, dan hasil dari versi berbeda tidak bisa dicampur.

Saat pertama dijalankan, program membangun satu image kecil berisi Python dan library-nya. Model, dataset, dan image database tidak diunduh ulang saat kode diubah, karena semuanya disimpan di luar image itu. Jangan jalankan `docker system prune -a`: image database ikut terhapus dan harus diunduh lagi.

## Menjalankan

```powershell
.venv\Scripts\python -m ragabl cek                                    # apakah laptop siap
.venv\Scripts\python -m ragabl semua --config config/cek_cepat.yaml   # semua tahap tersambung?
.venv\Scripts\python -m ragabl semua --config config/uji_coba.yaml    # 30 pertanyaan
.venv\Scripts\python -m ragabl semua --config config/utama.yaml       # 300 pertanyaan
```

Lihat perkiraan waktu di hasil uji coba sebelum menjalankan `utama.yaml`.

Untuk eksperimen artikel, ganti config-nya. Baca dulu bagian [Eksperimen untuk artikel](#eksperimen-untuk-artikel).

```powershell
.venv\Scripts\python -m ragabl semua --config config/artikel_coba.yaml   # 30 pertanyaan
.venv\Scripts\python -m ragabl semua --config config/artikel.yaml        # 2.000 pertanyaan
.venv\Scripts\python -m ragabl semua --config config/facqa_coba.yaml     # 30 pertanyaan dari berita
.venv\Scripts\python -m ragabl semua --config config/facqa.yaml          # 1.000 pertanyaan dari berita
```

Setiap tahap juga bisa dijalankan sendiri, dengan urutan `data`, `embed`, `cari`, `jawab`, `laju`, `ringkas`. Tahap `embed`, `cari`, `jawab`, dan `laju` melanjutkan dari posisi terakhir kalau terputus: jalankan lagi perintah yang sama.

## Cara kerjanya

1. **`data`** mengunduh dataset, memecah passage panjang, lalu mengambil sampel pertanyaan dengan seed tetap.
2. **`embed`** membuat vektor korpus dan pertanyaan.
3. **`cari`** menyalakan satu database, mengisi data, membangun indeks HNSW, menjalankan semua pertanyaan, menyimpan chunk yang ditemukan, lalu mematikan database itu sebelum lanjut ke berikutnya. Semuanya diulang empat putaran dari keadaan kosong, dengan urutan database berbeda. LLM menjawab memakai chunk dari putaran pertama.
4. **`jawab`** berjalan saat semua database mati. Tiap LLM menjawab memakai chunk yang sudah disimpan. Kalau dua database menemukan chunk yang sama dengan urutan yang sama, jawabannya dibuat sekali dan dipakai bersama.
5. **`laju`** mengukur kecepatan LLM dalam empat putaran. Tiap model mendapat setiap giliran tepat sekali, supaya suhu laptop dan giliran tidak menguntungkan salah satu model.
6. **`ringkas`** membuat tabel di `hasil/<nama>/`.

## Eksperimen untuk artikel

`config/artikel.yaml` memakai rancangan yang sama dengan `utama.yaml`, dengan perbedaan berikut. Config lama tetap memberi data dan instruksi yang sama seperti sebelumnya.

| Setelan | Arti |
|---|---|
| `pertanyaan_dari: train` | Pertanyaan diambil dari TyDiQA *train*, jadi tidak ada yang sama dengan `utama.yaml`. Tidak ada model yang dilatih di sini |
| `instruksi: sama` | Kalimat instruksi sama persis dengan dan tanpa konteks, jadi yang berbeda hanya konteksnya |
| `ef_search_lain: [8, 16]` | Tiap database dicari lagi pada indeks yang sama dengan recall lebih rendah. LLM juga menjawab memakai hasilnya |
| `batas_setara: 0.03` | Batas selisih F1 untuk uji kesetaraan. Tetapkan sebelum menjalankan, jangan diubah setelah melihat hasil |
| `penilaian_manual: 200` | Jumlah jawaban untuk dinilai dua orang |

Setelah tahap `ringkas`, folder `penilaian/` berisi `penilai_1.csv` dan `penilai_2.csv`. Tiap penilai mengisi kolom `benar` di berkasnya sendiri dengan 1 atau 0, tanpa berdiskusi dan tanpa membuka `kunci.json`, yang berisi nama modelnya. Jalankan lagi `ringkas` untuk menghitung kesepakatan dan kappa.

**Keterbatasan TyDiQA:** bge-m3 dilatih antara lain dengan Mr. TyDi, yang asalnya sama dengan TyDiQA, dan MIRACL ([makalahnya](https://arxiv.org/abs/2402.03216)). Sebagian pertanyaan mungkin pernah dilihat model embedding ini, jadi angka pencariannya bisa terlalu bagus. Perbandingan antar database tetap adil karena semuanya memakai vektor yang sama. FacQA, yang dipakai di uji kedua, tidak disebut di makalah itu.

### Uji kedua dengan FacQA

`config/facqa.yaml` mengulang `artikel.yaml` dengan pertanyaan dari berita, untuk melihat apakah kesimpulannya juga berlaku di luar Wikipedia. LLM, database, dan semua pengaturannya sama. Yang berbeda hanya datanya (`dataset: facqa`, 1.000 pertanyaan) dan jumlah penilaian manual (100). Hasil kedua dataset dilaporkan terpisah, tidak digabung.

FacQA punya 3.117 pertanyaan. Aturan berikut ditetapkan sebelum ada hasil eksperimen artikel, dan dijalankan otomatis tanpa memilih pertanyaan satu per satu:

- 153 pertanyaan dengan waktu relatif di pertanyaan atau jawabannya ("sekarang", "tahun lalu", "Agustus lalu" tanpa tahun, "pemilu terakhir") tidak dipakai, karena kuncinya hanya berlaku saat beritanya terbit.
- 42 pertanyaan yang jawabannya terpisah di beberapa tempat dan 1 yang jawabannya tidak utuh setelah teks dirapikan juga tidak dipakai.
- Pertanyaan kembar disatukan. Sisanya 2.829, lalu 1.000 diambil dengan seed tetap.
- Berita yang tersimpan dua kali dengan spasi berbeda ("3,6 juta" dan "3, 6 juta") disatukan, dari 1.360 menjadi 1.313 passage. Tanpa ini, menemukan salinan yang satunya terhitung salah.
- Semua passage FacQA masuk korpus, termasuk dari pertanyaan yang tidak dipakai. Sisanya pengecoh MIRACL sampai 100.000 chunk.

Keterbatasannya:

- Beritanya dari sekitar 2005. Jawaban pertanyaan seperti "Siapakah Dekan FKH UGM?" bisa sudah berubah, jadi LLM tanpa RAG lebih dirugikan daripada di TyDiQA.
- Sebagian pertanyaan kurang jelas tanpa membaca beritanya, dan ada label jawaban yang keliru.
- Hampir semua pengecohnya dari Wikipedia, jadi passage berita mungkin lebih mudah ditemukan.
- Passage FacQA lebih pendek: median 40 kata, sedangkan TyDiQA 67 kata.
- Sekitar 2% pertanyaan punya passage lain yang tampaknya juga memuat jawabannya, tetapi tidak tercatat sebagai passage yang benar. Akibatnya `hit` bisa sedikit terlalu rendah, tetapi semua database dinilai dengan catatan yang sama.
- 1.000 pertanyaan itu berasal dari 693 passage, jadi sebagian tidak saling bebas. Uji statistik dan selang kepercayaan saat ini menganggap semuanya bebas, sehingga selangnya bisa terlalu sempit. Hal yang sama berlaku untuk TyDiQA, dengan kadar lebih kecil.

## Lingkungan pengujian

| Bagian | Berjalan di |
|---|---|
| Program eksperimen dan FAISS | Kontainer `program` (4 CPU, 3 GB) |
| Qdrant, pgvector, Milvus | Kontainer masing-masing, bergantian, dengan batas yang sama (8 CPU, 6 GB, tanpa swap) |
| Embedding dan LLM | Ollama di Windows (port 11435), supaya bisa memakai GPU tanpa mengunduh ulang model |
| Peluncur (`python -m ragabl`) | Windows: menyalakan kontainer, membaca RAM dan VRAM laptop |

- **Versi dikunci.** Image memakai digest, dan library memakai versi persis dari `requirements.lock.txt`. Mengubah `Dockerfile` atau berkas itu otomatis membangun image baru.
- **Cache berkas dikosongkan** di mesin Docker sebelum tiap database dan tiap model, saat semua database mati. Tanpa ini, cache bekas database sebelumnya bisa menahan beberapa GB RAM Windows, dan database berikutnya mulai dari keadaan yang berbeda.
- **Laptop diperiksa** sebelum tiap database dan tiap model. Kalau RAM bebas kurang atau VRAM dipakai aplikasi lain (batasnya di bagian `pengaman` pada config), program menunggu paling lama 15 menit lalu berhenti. Angkanya ikut disimpan di hasil.
- **Lingkungan dicatat** di `lingkungan.json`: digest image dan model, OS tiap image, versi library, kernel, serta spesifikasi laptop. Kalau salah satunya berubah, program menolak menambah hasil ke folder yang sama.
- **Server Ollama terpisah.** Program menyalakan server Ollama sendiri dan mematikannya setelah selesai, jadi setelan aplikasi Ollama tidak berpengaruh. Cache prompt dimatikan, karena bisa memakan RAM sampai 8 GB dan besarnya berbeda jauh antar model.
- **Opsi LLM disamakan.** Temperature 0 dan semua penalti dimatikan (bawaan Qwen: `presence_penalty` 1,5). Model draft bawaan Gemma 4 juga dimatikan, karena model lain tidak punya.
- **Hanya satu pengujian** bisa berjalan pada satu waktu.

## Isi hasil

| Berkas | Isi |
|---|---|
| `ringkasan.md` | Semua tabel dalam satu berkas |
| `pencarian.csv` | Recall terhadap pencarian eksak, hit, MRR, latensi, waktu indeks, RAM, ukuran di disk sebelum dan sesudah diisi (rata-rata semua putaran) |
| `pencarian/putaran/` | Angka tiap database di tiap putaran |
| `mutu.csv` | F1 dengan selang 95%, exact match, jawaban termuat, tingkat menolak (`TIDAK TAHU` atau kalimat sejenis) |
| `kecepatan.csv` | Detik per jawaban, token per detik, VRAM yang dipakai, perkiraan jam |
| `kecepatan_putaran.csv` | Kecepatan di tiap putaran, jumlah lapisan di GPU, serta RAM dan VRAM sebelum model dimuat |
| `gpu.csv` | Daya, energi per jawaban, dan suhu GPU selama kecepatan diukur, serta seberapa sering GPU melambat karena panas |
| `lingkungan.json` | Versi dan spesifikasi semua yang dipakai |
| `ollama.log` | Catatan server Ollama selama pengujian |
| `uji_statistik.csv` | Uji permutasi berpasangan dengan koreksi Holm |
| `pencarian_ef.csv` | Recall dan latensi pada `ef_search_lain` |
| `uji_interaksi.csv` | Apakah pengaruh database berbeda antar LLM |
| `asal_kesalahan.csv` | Bagian jawaban yang benar, salah saat dokumen tidak ditemukan, dan salah walau dokumen ditemukan |
| `posisi.csv` | F1 menurut urutan dokumen yang benar di konteks |
| `perilaku.csv` | Seberapa sering LLM mengaku tidak tahu saat dokumennya ditemukan dan tidak |
| `uji_perilaku.csv` | Uji selisihnya antar LLM, dengan koreksi Holm |
| `uji_setara.csv` | Uji kesetaraan F1 (TOST) dengan koreksi Holm |
| `penilaian/` | Lembar penilaian manual |
| `jawaban.csv` | Setiap jawaban, untuk dibaca dan diperiksa manual |

## Yang perlu diingat saat membaca hasil

- **OS di dalam image database tidak sama.** Milvus memakai Ubuntu 22.04, sedangkan Qdrant dan pgvector memakai Debian 13. Yang dibandingkan adalah image resmi tiap database; yang disamakan adalah mesin, kernel, batas CPU dan RAM, data, dan parameter HNSW.
- **Kecepatan LLM diukur di Windows dan database di Docker**, jadi keduanya tidak untuk dibandingkan satu sama lain.
- **Ukuran di disk termasuk berkas pendukung**, seperti log transaksi (WAL) dan segmen lama yang belum dibersihkan. Rinciannya per folder ada di `pencarian/putaran/`.
- **Daya yang diukur hanya GPU**, bukan seluruh laptop. Model yang sebagian besar berjalan di CPU terlihat lebih hemat daripada sebenarnya.
- **FAISS berjalan di dalam proses Python**, tanpa jaringan. Latensi dan RAM-nya tidak sebanding langsung dengan database lain. Pakai FAISS sebagai acuan recall.
- **Parameter HNSW disamakan** (`m`, `ef_construction`, `ef_search`), tetapi pengaturan lain memakai bawaan tiap database. Pengecualiannya pgvector: memori bawaannya terlalu kecil untuk membangun indeks (`shared_buffers` dan `maintenance_work_mem` diisi 1 GB), dan jumlah prosesnya diatur 8 supaya memakai semua CPU yang diizinkan. Memori 1 GB itu dipesan di muka, jadi ikut terhitung di `ram_puncak_mb`.
- **Data Milvus digabung menjadi satu segmen sebelum indeks dibangun**, dan waktunya ikut terhitung di `detik_indeks`. Kalau tidak, Milvus menggabungnya sendiri di latar belakang dan membangun ulang indeksnya saat latensi sedang diukur. Qdrant juga memakai satu segmen.
- **`hit` cenderung lebih rendah dari kenyataan**, karena chunk lain yang kebetulan memuat jawaban tidak dihitung benar.
- **Kecepatan LLM bergantung pada seberapa banyak model muat di GPU.** Kolom `lapisan_gpu` menunjukkan pembagiannya, misalnya 15/33 berarti 18 lapisan berjalan di CPU. Untuk perbandingan tanpa GPU, isi `cpu_saja: true` dan ganti `nama` di config.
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
- [FacQA](https://github.com/IndoNLP/indonlu/tree/master/dataset/facqa_qa-factoid-itb), dari Purwarianti, Tsuchiya, dan Nakagawa (2007), *A Machine Learning Approach for Indonesian Question Answering System*, disebarkan lewat IndoNLU. Lisensi repo IndoNLU adalah Apache 2.0, sedangkan [SEACrowd](https://github.com/SEACrowd/seacrowd-datahub/blob/master/seacrowd/sea_datasets/facqa/facqa.py) mencatat FacQA sebagai CC BY-SA 4.0. Datanya diunduh saat program berjalan dan tidak disimpan di repo ini
