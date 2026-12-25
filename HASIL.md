# Hasil eksperimen ablasi RAG

Semua pengukuran dilakukan pada 25 Desember 2026. Angka utama ada di bagian [Eksperimen utama](#eksperimen-utama): 300 pertanyaan dan 100.000 chunk. Cara kerja dan cara menjalankannya ada di [README.md](README.md).

Data mentah eksperimen utama ada di folder [data_hasil](data_hasil):

| Berkas | Isi |
|---|---|
| [`jawaban_utama.csv`](data_hasil/jawaban_utama.csv) | Setiap jawaban LLM: 6.000 baris (300 pertanyaan × 4 model × 5 kondisi) berisi pertanyaan, jawaban acuan, jawaban model, dan skornya. Kolom `hit` bernilai 1 bila chunk yang memuat jawaban ikut ditemukan, dan kosong untuk kondisi tanpa RAG |
| [`pencarian/`](data_hasil/pencarian) | ID chunk yang diambil tiap database per pertanyaan, skor, dan latensinya. `putaran/` berisi angka tiap putaran; `*.jsonl` adalah putaran pertama, yang dipakai LLM untuk menjawab |
| [`laju/`](data_hasil/laju) | Waktu dan jumlah token tiap jawaban di pengukuran kecepatan LLM, per putaran dan model |
| [`lingkungan.json`](data_hasil/lingkungan.json) | Digest image dan model, versi library, dan spesifikasi laptop |

Teks chunk tidak disertakan karena korpusnya sekitar 40 MB. Korpus yang sama bisa dibuat ulang dengan `python -m ragabl data --config config/utama.yaml`. Semua angka di bawah disalin otomatis dari berkas hasil.

## Ringkasan

| Model | F1 tanpa RAG | F1 dengan RAG (rentang 4 database) | Token tulis/dtk | Detik per jawaban (median) |
|---|---|---|---|---|
| Gemma 4 E4B | 0,215 | 0,760–0,777 | 12,1 | 1,44 |
| SEA-LION v4.5 E2B | 0,200 | 0,734–0,756 | 52,5 | 0,34 |
| Gemma 4 E2B | 0,198 | 0,728–0,739 | 44,4 | 0,40 |
| Qwen3.5 4B | 0,227 | 0,707–0,725 | 16,9 | 1,32 |

- **RAG jelas membantu.** F1 naik 0,48–0,56 di semua model dan database, dan semuanya signifikan (p Holm < 0,05).
- **Pilihan database tidak terbukti memengaruhi mutu jawaban.** Selisih F1 terbesar antar database 0,021 dan tidak signifikan. Yang berbeda adalah waktu cari, waktu bangun indeks, dan RAM.
- **Gemma 4 E4B skornya tertinggi, tetapi belum terbukti lebih baik.** Tidak ada selisih antar model yang signifikan setelah koreksi Holm (p Holm terkecil 0,105).
- **SEA-LION v4.5 E2B paling cepat**, sekitar 4,3 kali Gemma 4 E4B dalam token per detik.
- **Tidak signifikan bukan berarti terbukti sama.** Dengan 300 pertanyaan, selisih kecil memang sulit dibuktikan.

## Eksperimen utama

Config: `config/utama.yaml`. Korpus 100.000 chunk (4.878 dari TyDiQA, sisanya pengecoh dari MIRACL), 300 pertanyaan, top-5, HNSW `m=16`, `ef_construction=200`, `ef_search=64`, seed 42.

### Pencarian per database

Rata-rata 4 putaran. Tiap putaran dimulai dari database kosong.

| Database | Recall terhadap eksak | Hit@5 | MRR | p50 (ms) | p50 min–maks | p95 (ms) | Isi data (dtk) | Bangun indeks (dtk) | Indeks min–maks | RAM (MB) | RAM puncak (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FAISS (eksak) | 1,000 | 0,950 | 0,875 | 96,31 | 94,84–97,29 | 103,00 | 0,2 | 0,0 | 0,00–0,00 | 391 | 391 |
| Qdrant | 0,945 | 0,930 | 0,858 | 1,26 | 1,23–1,27 | 1,52 | 12,9 | 5,1 | 4,89–5,29 | 583 | 646 |
| pgvector | 0,973 | 0,944 | 0,867 | 2,08 | 2,02–2,19 | 2,62 | 3,0 | 83,2 | 81,32–85,57 | 1.375 | 2.082 |
| Milvus | 0,967 | 0,942 | 0,865 | 4,45 | 4,12–4,75 | 5,82 | 8,9 | 82,2 | 79,37–85,03 | 805 | 2.255 |

### Mutu jawaban

LLM menjawab memakai chunk dari putaran pertama. Selang 95% dihitung dengan bootstrap.

| Model | Kondisi | F1 | F1 selang 95% | Exact match | Memuat jawaban | Menolak menjawab |
|---|---|---|---|---|---|---|
| Qwen3.5 4B | tanpa RAG | 0,227 | 0,190–0,265 | 0,093 | 0,117 | 0,077 |
| Qwen3.5 4B | FAISS (eksak) | 0,725 | 0,680–0,769 | 0,580 | 0,677 | 0,123 |
| Qwen3.5 4B | Qdrant | 0,707 | 0,662–0,752 | 0,560 | 0,653 | 0,140 |
| Qwen3.5 4B | pgvector | 0,713 | 0,668–0,758 | 0,570 | 0,667 | 0,133 |
| Qwen3.5 4B | Milvus | 0,714 | 0,668–0,759 | 0,570 | 0,670 | 0,133 |
| Gemma 4 E2B | tanpa RAG | 0,198 | 0,164–0,234 | 0,073 | 0,093 | 0,053 |
| Gemma 4 E2B | FAISS (eksak) | 0,739 | 0,696–0,782 | 0,573 | 0,640 | 0,010 |
| Gemma 4 E2B | Qdrant | 0,728 | 0,684–0,770 | 0,550 | 0,627 | 0,020 |
| Gemma 4 E2B | pgvector | 0,730 | 0,685–0,773 | 0,563 | 0,630 | 0,013 |
| Gemma 4 E2B | Milvus | 0,733 | 0,689–0,776 | 0,567 | 0,630 | 0,017 |
| Gemma 4 E4B | tanpa RAG | 0,215 | 0,179–0,253 | 0,090 | 0,113 | 0,277 |
| Gemma 4 E4B | FAISS (eksak) | 0,777 | 0,734–0,819 | 0,657 | 0,723 | 0,107 |
| Gemma 4 E4B | Qdrant | 0,760 | 0,716–0,803 | 0,643 | 0,707 | 0,123 |
| Gemma 4 E4B | pgvector | 0,770 | 0,728–0,812 | 0,650 | 0,717 | 0,117 |
| Gemma 4 E4B | Milvus | 0,771 | 0,727–0,813 | 0,653 | 0,717 | 0,113 |
| SEA-LION v4.5 E2B | tanpa RAG | 0,200 | 0,165–0,238 | 0,093 | 0,110 | 0,130 |
| SEA-LION v4.5 E2B | FAISS (eksak) | 0,756 | 0,712–0,799 | 0,620 | 0,683 | 0,037 |
| SEA-LION v4.5 E2B | Qdrant | 0,734 | 0,690–0,778 | 0,597 | 0,660 | 0,047 |
| SEA-LION v4.5 E2B | pgvector | 0,741 | 0,696–0,785 | 0,607 | 0,673 | 0,047 |
| SEA-LION v4.5 E2B | Milvus | 0,743 | 0,698–0,787 | 0,610 | 0,673 | 0,040 |

### Kecepatan LLM

Rata-rata 4 putaran × 100 pertanyaan, memakai chunk dari FAISS.

| Model | Token tulis/dtk | Min–maks | Token baca/dtk | Detik per jawaban p50 | p95 | Lapisan di GPU | VRAM (MB) | Ukuran model (MB) |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5 4B | 16,9 | 16,7–17,0 | 897 | 1,32 | 2,33 | 15/33 | 2.508 | 3.170 |
| Gemma 4 E2B | 44,4 | 43,5–45,1 | 3.435 | 0,40 | 0,72 | 25/36 | 2.496 | 4.375 |
| Gemma 4 E4B | 12,1 | 12,0–12,2 | 917 | 1,44 | 2,52 | 12/43 | 2.498 | 6.279 |
| SEA-LION v4.5 E2B | 52,5 | 52,3–52,7 | 4.033 | 0,34 | 0,56 | 28/36 | 2.509 | 4.209 |

### Uji statistik antar kondisi

Uji permutasi berpasangan pada F1. Koreksi Holm dihitung untuk semua 70 perbandingan sekaligus, termasuk antar model di bawah.

| A | B | Selisih F1 (A−B) | p | p Holm | Signifikan |
|---|---|---|---|---|---|
| Qwen3.5 4B, tanpa RAG | Qwen3.5 4B, FAISS (eksak) | −0,498 | <0,001 | 0,004 | ya |
| Qwen3.5 4B, tanpa RAG | Qwen3.5 4B, Qdrant | −0,480 | <0,001 | 0,004 | ya |
| Qwen3.5 4B, tanpa RAG | Qwen3.5 4B, pgvector | −0,486 | <0,001 | 0,004 | ya |
| Qwen3.5 4B, tanpa RAG | Qwen3.5 4B, Milvus | −0,487 | <0,001 | 0,004 | ya |
| Qwen3.5 4B, FAISS (eksak) | Qwen3.5 4B, Qdrant | 0,018 | 0,014 | 0,326 | tidak |
| Qwen3.5 4B, FAISS (eksak) | Qwen3.5 4B, pgvector | 0,012 | 0,063 | 1,000 | tidak |
| Qwen3.5 4B, FAISS (eksak) | Qwen3.5 4B, Milvus | 0,012 | 0,064 | 1,000 | tidak |
| Qwen3.5 4B, Qdrant | Qwen3.5 4B, pgvector | −0,006 | 0,397 | 1,000 | tidak |
| Qwen3.5 4B, Qdrant | Qwen3.5 4B, Milvus | −0,006 | 0,426 | 1,000 | tidak |
| Qwen3.5 4B, pgvector | Qwen3.5 4B, Milvus | −0,000 | 1,000 | 1,000 | tidak |
| Gemma 4 E2B, tanpa RAG | Gemma 4 E2B, FAISS (eksak) | −0,541 | <0,001 | 0,004 | ya |
| Gemma 4 E2B, tanpa RAG | Gemma 4 E2B, Qdrant | −0,529 | <0,001 | 0,004 | ya |
| Gemma 4 E2B, tanpa RAG | Gemma 4 E2B, pgvector | −0,531 | <0,001 | 0,004 | ya |
| Gemma 4 E2B, tanpa RAG | Gemma 4 E2B, Milvus | −0,535 | <0,001 | 0,004 | ya |
| Gemma 4 E2B, FAISS (eksak) | Gemma 4 E2B, Qdrant | 0,012 | 0,185 | 1,000 | tidak |
| Gemma 4 E2B, FAISS (eksak) | Gemma 4 E2B, pgvector | 0,010 | 0,130 | 1,000 | tidak |
| Gemma 4 E2B, FAISS (eksak) | Gemma 4 E2B, Milvus | 0,006 | 0,341 | 1,000 | tidak |
| Gemma 4 E2B, Qdrant | Gemma 4 E2B, pgvector | −0,002 | 0,808 | 1,000 | tidak |
| Gemma 4 E2B, Qdrant | Gemma 4 E2B, Milvus | −0,006 | 0,484 | 1,000 | tidak |
| Gemma 4 E2B, pgvector | Gemma 4 E2B, Milvus | −0,003 | 0,683 | 1,000 | tidak |
| Gemma 4 E4B, tanpa RAG | Gemma 4 E4B, FAISS (eksak) | −0,562 | <0,001 | 0,004 | ya |
| Gemma 4 E4B, tanpa RAG | Gemma 4 E4B, Qdrant | −0,545 | <0,001 | 0,004 | ya |
| Gemma 4 E4B, tanpa RAG | Gemma 4 E4B, pgvector | −0,555 | <0,001 | 0,004 | ya |
| Gemma 4 E4B, tanpa RAG | Gemma 4 E4B, Milvus | −0,555 | <0,001 | 0,004 | ya |
| Gemma 4 E4B, FAISS (eksak) | Gemma 4 E4B, Qdrant | 0,017 | 0,122 | 1,000 | tidak |
| Gemma 4 E4B, FAISS (eksak) | Gemma 4 E4B, pgvector | 0,007 | 0,627 | 1,000 | tidak |
| Gemma 4 E4B, FAISS (eksak) | Gemma 4 E4B, Milvus | 0,006 | 0,442 | 1,000 | tidak |
| Gemma 4 E4B, Qdrant | Gemma 4 E4B, pgvector | −0,010 | 0,307 | 1,000 | tidak |
| Gemma 4 E4B, Qdrant | Gemma 4 E4B, Milvus | −0,010 | 0,249 | 1,000 | tidak |
| Gemma 4 E4B, pgvector | Gemma 4 E4B, Milvus | −0,000 | 1,000 | 1,000 | tidak |
| SEA-LION v4.5 E2B, tanpa RAG | SEA-LION v4.5 E2B, FAISS (eksak) | −0,555 | <0,001 | 0,004 | ya |
| SEA-LION v4.5 E2B, tanpa RAG | SEA-LION v4.5 E2B, Qdrant | −0,534 | <0,001 | 0,004 | ya |
| SEA-LION v4.5 E2B, tanpa RAG | SEA-LION v4.5 E2B, pgvector | −0,541 | <0,001 | 0,004 | ya |
| SEA-LION v4.5 E2B, tanpa RAG | SEA-LION v4.5 E2B, Milvus | −0,543 | <0,001 | 0,004 | ya |
| SEA-LION v4.5 E2B, FAISS (eksak) | SEA-LION v4.5 E2B, Qdrant | 0,021 | 0,021 | 0,485 | tidak |
| SEA-LION v4.5 E2B, FAISS (eksak) | SEA-LION v4.5 E2B, pgvector | 0,015 | 0,045 | 0,997 | tidak |
| SEA-LION v4.5 E2B, FAISS (eksak) | SEA-LION v4.5 E2B, Milvus | 0,013 | 0,062 | 1,000 | tidak |
| SEA-LION v4.5 E2B, Qdrant | SEA-LION v4.5 E2B, pgvector | −0,006 | 0,514 | 1,000 | tidak |
| SEA-LION v4.5 E2B, Qdrant | SEA-LION v4.5 E2B, Milvus | −0,008 | 0,367 | 1,000 | tidak |
| SEA-LION v4.5 E2B, pgvector | SEA-LION v4.5 E2B, Milvus | −0,002 | 0,844 | 1,000 | tidak |

### Uji statistik antar model

| A | B | Selisih F1 (A−B) | p | p Holm | Signifikan |
|---|---|---|---|---|---|
| Qwen3.5 4B, tanpa RAG | Gemma 4 E2B, tanpa RAG | 0,029 | 0,119 | 1,000 | tidak |
| Qwen3.5 4B, tanpa RAG | Gemma 4 E4B, tanpa RAG | 0,012 | 0,537 | 1,000 | tidak |
| Qwen3.5 4B, tanpa RAG | SEA-LION v4.5 E2B, tanpa RAG | 0,027 | 0,153 | 1,000 | tidak |
| Gemma 4 E2B, tanpa RAG | Gemma 4 E4B, tanpa RAG | −0,017 | 0,277 | 1,000 | tidak |
| Gemma 4 E2B, tanpa RAG | SEA-LION v4.5 E2B, tanpa RAG | −0,002 | 0,876 | 1,000 | tidak |
| Gemma 4 E4B, tanpa RAG | SEA-LION v4.5 E2B, tanpa RAG | 0,015 | 0,333 | 1,000 | tidak |
| Qwen3.5 4B, FAISS (eksak) | Gemma 4 E2B, FAISS (eksak) | −0,014 | 0,514 | 1,000 | tidak |
| Qwen3.5 4B, FAISS (eksak) | Gemma 4 E4B, FAISS (eksak) | −0,052 | 0,009 | 0,240 | tidak |
| Qwen3.5 4B, FAISS (eksak) | SEA-LION v4.5 E2B, FAISS (eksak) | −0,030 | 0,167 | 1,000 | tidak |
| Gemma 4 E2B, FAISS (eksak) | Gemma 4 E4B, FAISS (eksak) | −0,038 | 0,043 | 1,000 | tidak |
| Gemma 4 E2B, FAISS (eksak) | SEA-LION v4.5 E2B, FAISS (eksak) | −0,016 | 0,181 | 1,000 | tidak |
| Gemma 4 E4B, FAISS (eksak) | SEA-LION v4.5 E2B, FAISS (eksak) | 0,021 | 0,253 | 1,000 | tidak |
| Qwen3.5 4B, Qdrant | Gemma 4 E2B, Qdrant | −0,020 | 0,333 | 1,000 | tidak |
| Qwen3.5 4B, Qdrant | Gemma 4 E4B, Qdrant | −0,053 | 0,008 | 0,221 | tidak |
| Qwen3.5 4B, Qdrant | SEA-LION v4.5 E2B, Qdrant | −0,027 | 0,223 | 1,000 | tidak |
| Gemma 4 E2B, Qdrant | Gemma 4 E4B, Qdrant | −0,033 | 0,066 | 1,000 | tidak |
| Gemma 4 E2B, Qdrant | SEA-LION v4.5 E2B, Qdrant | −0,007 | 0,587 | 1,000 | tidak |
| Gemma 4 E4B, Qdrant | SEA-LION v4.5 E2B, Qdrant | 0,026 | 0,172 | 1,000 | tidak |
| Qwen3.5 4B, pgvector | Gemma 4 E2B, pgvector | −0,016 | 0,444 | 1,000 | tidak |
| Qwen3.5 4B, pgvector | Gemma 4 E4B, pgvector | −0,057 | 0,004 | 0,107 | tidak |
| Qwen3.5 4B, pgvector | SEA-LION v4.5 E2B, pgvector | −0,027 | 0,208 | 1,000 | tidak |
| Gemma 4 E2B, pgvector | Gemma 4 E4B, pgvector | −0,041 | 0,029 | 0,744 | tidak |
| Gemma 4 E2B, pgvector | SEA-LION v4.5 E2B, pgvector | −0,011 | 0,382 | 1,000 | tidak |
| Gemma 4 E4B, pgvector | SEA-LION v4.5 E2B, pgvector | 0,029 | 0,121 | 1,000 | tidak |
| Qwen3.5 4B, Milvus | Gemma 4 E2B, Milvus | −0,019 | 0,360 | 1,000 | tidak |
| Qwen3.5 4B, Milvus | Gemma 4 E4B, Milvus | −0,057 | 0,003 | 0,105 | tidak |
| Qwen3.5 4B, Milvus | SEA-LION v4.5 E2B, Milvus | −0,029 | 0,178 | 1,000 | tidak |
| Gemma 4 E2B, Milvus | Gemma 4 E4B, Milvus | −0,037 | 0,042 | 1,000 | tidak |
| Gemma 4 E2B, Milvus | SEA-LION v4.5 E2B, Milvus | −0,010 | 0,421 | 1,000 | tidak |
| Gemma 4 E4B, Milvus | SEA-LION v4.5 E2B, Milvus | 0,028 | 0,144 | 1,000 | tidak |

### Rincian tiap putaran: database

| Database | Putaran | Giliran | Recall terhadap eksak | Hit@5 | p50 (ms) | p95 (ms) | Bangun indeks (dtk) | RAM (MB) |
|---|---|---|---|---|---|---|---|---|
| FAISS (eksak) | 1 | 1 | 1,000 | 0,950 | 94,84 | 102,62 | 0,0 | 391 |
| FAISS (eksak) | 2 | 3 | 1,000 | 0,950 | 96,11 | 101,60 | 0,0 | 391 |
| FAISS (eksak) | 3 | 4 | 1,000 | 0,950 | 96,99 | 102,78 | 0,0 | 391 |
| FAISS (eksak) | 4 | 2 | 1,000 | 0,950 | 97,29 | 105,01 | 0,0 | 391 |
| Qdrant | 1 | 2 | 0,945 | 0,930 | 1,27 | 1,63 | 5,3 | 579 |
| Qdrant | 2 | 1 | 0,945 | 0,930 | 1,27 | 1,58 | 5,1 | 580 |
| Qdrant | 3 | 3 | 0,945 | 0,930 | 1,25 | 1,46 | 4,9 | 577 |
| Qdrant | 4 | 4 | 0,945 | 0,930 | 1,23 | 1,43 | 5,1 | 598 |
| pgvector | 1 | 4 | 0,973 | 0,943 | 2,19 | 2,99 | 85,6 | 1.394 |
| pgvector | 2 | 2 | 0,975 | 0,947 | 2,02 | 2,45 | 81,3 | 1.370 |
| pgvector | 3 | 1 | 0,973 | 0,943 | 2,06 | 2,45 | 83,3 | 1.369 |
| pgvector | 4 | 3 | 0,973 | 0,943 | 2,07 | 2,58 | 82,7 | 1.368 |
| Milvus | 1 | 3 | 0,967 | 0,943 | 4,50 | 6,13 | 85,0 | 795 |
| Milvus | 2 | 4 | 0,964 | 0,943 | 4,44 | 5,87 | 84,2 | 813 |
| Milvus | 3 | 2 | 0,965 | 0,943 | 4,75 | 6,08 | 79,4 | 806 |
| Milvus | 4 | 1 | 0,973 | 0,937 | 4,12 | 5,22 | 80,0 | 806 |

### Rincian tiap putaran: LLM

| Model | Putaran | Giliran | Token tulis/dtk | Token baca/dtk | Lapisan di GPU |
|---|---|---|---|---|---|
| Qwen3.5 4B | 1 | 1 | 16,9 | 902 | 15/33 |
| Qwen3.5 4B | 2 | 3 | 17,0 | 921 | 15/33 |
| Qwen3.5 4B | 3 | 4 | 16,7 | 872 | 15/33 |
| Qwen3.5 4B | 4 | 2 | 16,8 | 893 | 15/33 |
| Gemma 4 E2B | 1 | 2 | 45,1 | 3.502 | 25/36 |
| Gemma 4 E2B | 2 | 1 | 44,3 | 3.274 | 25/36 |
| Gemma 4 E2B | 3 | 3 | 43,5 | 3.447 | 25/36 |
| Gemma 4 E2B | 4 | 4 | 45,0 | 3.516 | 25/36 |
| Gemma 4 E4B | 1 | 4 | 12,1 | 915 | 12/43 |
| Gemma 4 E4B | 2 | 2 | 12,0 | 920 | 12/43 |
| Gemma 4 E4B | 3 | 1 | 12,2 | 943 | 12/43 |
| Gemma 4 E4B | 4 | 3 | 12,1 | 891 | 12/43 |
| SEA-LION v4.5 E2B | 1 | 3 | 52,3 | 4.038 | 28/36 |
| SEA-LION v4.5 E2B | 2 | 4 | 52,7 | 3.977 | 28/36 |
| SEA-LION v4.5 E2B | 3 | 2 | 52,7 | 4.100 | 28/36 |
| SEA-LION v4.5 E2B | 4 | 1 | 52,3 | 4.016 | 28/36 |

## Catatan dan keterbatasan

- **Kecepatan LLM hanya berlaku untuk laptop ini.** GPU 4 GB tidak muat menampung satu model penuh, sehingga sebagian lapisan berjalan di CPU dan porsinya berbeda antar model.
- **Milvus diukur ulang setelah programnya diperbaiki.** Sebelumnya Milvus menggabungkan segmennya di latar belakang dan membangun ulang indeks saat latensi sedang diukur, sehingga angkanya tidak konsisten. Sekarang segmen digabung menjadi satu sebelum indeks dibangun, dan waktunya ikut dihitung. Karena itu keempat putaran Milvus dijalankan berurutan, terpisah dari database lain. Jawaban LLM yang konteksnya berubah (17 per model) juga dibuat ulang. Angka lama di bawah ini **jangan dipakai**:

| Putaran | p50 (ms) | Bangun indeks (dtk) | RAM (MB) | Recall terhadap eksak |
|---|---|---|---|---|
| 1 | 4,17 | 104,8 | 1.030 | 0,979 |
| 2 | 12,90 | 50,5 | 2.385 | 0,982 |
| 3 | 12,88 | 50,3 | 2.603 | 0,987 |
| 4 | 12,29 | 51,3 | 2.607 | 0,987 |

- **Indeks Qdrant memang selesai dalam sekitar 5 detik.** Ini diperiksa terpisah: saat waktu dihentikan, 100.000 vektor sudah terindeks dalam satu segmen, dan tidak berubah selama 26 detik berikutnya.
- **RAM pgvector** termasuk `shared_buffers` 1 GB, dan RAM puncaknya termasuk `maintenance_work_mem` 1 GB yang dipesan di muka.
- **Tahap kecepatan LLM sempat terputus** setelah 7 dari 16 pengukuran karena RAM laptop menipis, lalu dilanjutkan beberapa menit kemudian di lingkungan yang sama.
- Keterbatasan lain, seperti perbedaan OS di image database, ada di [README.md](README.md).

## Lingkungan

- Laptop: 11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz, RAM 15,77 GB, NVIDIA GeForce RTX 3050 Laptop GPU 4 GB (driver 610.62), Windows-11-10.0.26300-SP0
- Docker 29.8.0, RAM 9,7 GB, kernel 6.18.33.1-microsoft-standard-WSL2
- Ollama 0.40.25 di Windows, dengan `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_NOPRUNE=1`, `LLAMA_ARG_CACHE_RAM=0`
- Versi library: `requirements.lock.txt`. Kode: versi di commit yang menambahkan berkas ini.

| Kontainer | OS | CPU | RAM (GB) | Image |
|---|---|---|---|---|
| qdrant | Debian GNU/Linux 13 (trixie) | 8 | 6 | `qdrant/qdrant:v1.21.0@sha256:2cbc4543e574deb7df55e41eea0acfe577765ed5c3eebd850e9b6000466aeb23` |
| pgvector | Debian GNU/Linux 13 (trixie) | 8 | 6 | `pgvector/pgvector:1.0.0-pg18@sha256:63e9cea029fb69c2afb405eadc3e39e40d0619028d7745d203c04fd3352d3f2d` |
| milvus | Ubuntu 22.04.5 LTS | 8 | 6 | `milvusdb/milvus:v3.0.8@sha256:39abb1ad0b8672e97c2ed9befad7cae08bbc02e78c5e78bbd20f2d192dbad470` |
| program | Debian GNU/Linux 13 (trixie) | 4 | 3 | `rag-ablasi-program:7b81fee2595a` |

| Model | Kuantisasi | Digest |
|---|---|---|
| `bge-m3` | F16 | `7907646426070047…` |
| `qwen3.5:4b` | Q4_K_M | `d8b0f5e9760cd168…` |
| `gemma4:e2b` | Q4_K_M | `b37049369adfe3d2…` |
| `gemma4:e4b` | Q4_K_M | `dc35e8d9c6061baa…` |
| `aisingapore/Gemma-SEA-LION-v4.5-E2B-IT:q4_k_m` | Q4_K_M | `bd709144d1412502…` |

## Uji pendahuluan

Dua uji ini hanya untuk memastikan alurnya berjalan. Pertanyaannya terlalu sedikit untuk membandingkan model, dan angka Milvus-nya memakai cara ukur sebelum diperbaiki. **Jangan dikutip sebagai hasil.**

### `uji_coba`: 30 pertanyaan, 10.000 chunk

| Database | Recall terhadap eksak | Hit@5 | MRR | p50 (ms) | p50 min–maks | p95 (ms) | Isi data (dtk) | Bangun indeks (dtk) | Indeks min–maks | RAM (MB) | RAM puncak (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FAISS (eksak) | 1,000 | 1,000 | 0,958 | 2,20 | 1,96–2,33 | 2,42 | 0,0 | 0,0 | 0,00–0,00 | 39 | 39 |
| Qdrant | 0,997 | 1,000 | 0,958 | 1,22 | 1,21–1,23 | 1,41 | 1,2 | 2,7 | 2,69–2,91 | 119 | 138 |
| pgvector | 0,988 | 1,000 | 0,958 | 1,29 | 1,26–1,33 | 1,61 | 0,3 | 4,0 | 3,96–4,14 | 221 | 1.182 |
| Milvus | 0,988 | 1,000 | 0,958 | 3,38 | 3,37–3,39 | 3,81 | 2,3 | 5,9 | 5,40–6,32 | 384 | 410 |

| Model | Kondisi | F1 | F1 selang 95% | Exact match | Memuat jawaban | Menolak menjawab |
|---|---|---|---|---|---|---|
| Qwen3.5 4B | tanpa RAG | 0,264 | 0,139–0,399 | 0,133 | 0,133 | 0,067 |
| Qwen3.5 4B | FAISS (eksak) | 0,653 | 0,494–0,798 | 0,467 | 0,567 | 0,167 |
| Qwen3.5 4B | Qdrant | 0,653 | 0,494–0,798 | 0,467 | 0,567 | 0,167 |
| Qwen3.5 4B | pgvector | 0,619 | 0,460–0,772 | 0,433 | 0,533 | 0,167 |
| Qwen3.5 4B | Milvus | 0,619 | 0,460–0,772 | 0,433 | 0,533 | 0,167 |
| Gemma 4 E2B | tanpa RAG | 0,127 | 0,044–0,226 | 0,033 | 0,033 | 0,067 |
| Gemma 4 E2B | FAISS (eksak) | 0,742 | 0,614–0,855 | 0,467 | 0,567 | 0,000 |
| Gemma 4 E2B | Qdrant | 0,756 | 0,629–0,870 | 0,500 | 0,600 | 0,000 |
| Gemma 4 E2B | pgvector | 0,756 | 0,629–0,870 | 0,500 | 0,600 | 0,000 |
| Gemma 4 E2B | Milvus | 0,756 | 0,629–0,870 | 0,500 | 0,600 | 0,000 |
| Gemma 4 E4B | tanpa RAG | 0,120 | 0,039–0,216 | 0,033 | 0,033 | 0,233 |
| Gemma 4 E4B | FAISS (eksak) | 0,748 | 0,599–0,882 | 0,633 | 0,667 | 0,133 |
| Gemma 4 E4B | Qdrant | 0,748 | 0,599–0,882 | 0,633 | 0,667 | 0,133 |
| Gemma 4 E4B | pgvector | 0,715 | 0,562–0,855 | 0,600 | 0,633 | 0,133 |
| Gemma 4 E4B | Milvus | 0,715 | 0,562–0,855 | 0,600 | 0,633 | 0,133 |
| SEA-LION v4.5 E2B | tanpa RAG | 0,094 | 0,025–0,183 | 0,033 | 0,033 | 0,167 |
| SEA-LION v4.5 E2B | FAISS (eksak) | 0,709 | 0,570–0,839 | 0,433 | 0,533 | 0,033 |
| SEA-LION v4.5 E2B | Qdrant | 0,709 | 0,570–0,839 | 0,433 | 0,533 | 0,033 |
| SEA-LION v4.5 E2B | pgvector | 0,709 | 0,570–0,839 | 0,433 | 0,533 | 0,033 |
| SEA-LION v4.5 E2B | Milvus | 0,709 | 0,570–0,839 | 0,433 | 0,533 | 0,033 |

| Model | Token tulis/dtk | Min–maks | Token baca/dtk | Detik per jawaban p50 | p95 | Lapisan di GPU | VRAM (MB) | Ukuran model (MB) |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5 4B | 17,1 | 16,9–17,2 | 936 | 1,20 | 2,24 | 15/33 | 2.508 | 3.170 |
| Gemma 4 E2B | 45,5 | 45,1–45,7 | 3.630 | 0,35 | 0,51 | 25/36 | 2.496 | 4.375 |
| Gemma 4 E4B | 11,9 | 11,1–12,2 | 950 | 1,27 | 1,99 | 12/43 | 2.498 | 6.279 |
| SEA-LION v4.5 E2B | 51,1 | 45,9–53,1 | 3.997 | 0,30 | 0,45 | 28/36 | 2.508 | 4.209 |

### `cek_cepat`: 10 pertanyaan, 1.000 chunk

| Database | Recall terhadap eksak | Hit@5 | MRR | p50 (ms) | p50 min–maks | p95 (ms) | Isi data (dtk) | Bangun indeks (dtk) | Indeks min–maks | RAM (MB) | RAM puncak (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FAISS (eksak) | 1,000 | 1,000 | 1,000 | 0,10 | 0,09–0,11 | 0,14 | 0,0 | 0,0 | 0,00–0,00 | 4 | 4 |
| Qdrant | 1,000 | 1,000 | 1,000 | 1,05 | 0,96–1,28 | 1,46 | 0,2 | 0,4 | 0,21–0,42 | 79 | 81 |
| pgvector | 1,000 | 1,000 | 1,000 | 0,67 | 0,60–0,75 | 0,93 | 0,1 | 0,8 | 0,71–0,83 | 117 | 117 |
| Milvus | 1,000 | 1,000 | 1,000 | 3,37 | 3,25–3,54 | 3,83 | 1,7 | 2,4 | 2,15–2,57 | 150 | 150 |

| Model | Kondisi | F1 | F1 selang 95% | Exact match | Memuat jawaban | Menolak menjawab |
|---|---|---|---|---|---|---|
| Qwen3.5 4B | tanpa RAG | 0,197 | 0,000–0,420 | 0,100 | 0,100 | 0,100 |
| Qwen3.5 4B | FAISS (eksak) | 0,907 | 0,788–1,000 | 0,700 | 0,900 | 0,000 |
| Qwen3.5 4B | Qdrant | 0,907 | 0,788–1,000 | 0,700 | 0,900 | 0,000 |
| Qwen3.5 4B | pgvector | 0,907 | 0,788–1,000 | 0,700 | 0,900 | 0,000 |
| Qwen3.5 4B | Milvus | 0,907 | 0,788–1,000 | 0,700 | 0,900 | 0,000 |
| Gemma 4 E2B | tanpa RAG | 0,100 | 0,000–0,233 | 0,000 | 0,000 | 0,100 |
| Gemma 4 E2B | FAISS (eksak) | 0,928 | 0,821–1,000 | 0,700 | 0,800 | 0,000 |
| Gemma 4 E2B | Qdrant | 0,928 | 0,821–1,000 | 0,700 | 0,800 | 0,000 |
| Gemma 4 E2B | pgvector | 0,928 | 0,821–1,000 | 0,700 | 0,800 | 0,000 |
| Gemma 4 E2B | Milvus | 0,928 | 0,821–1,000 | 0,700 | 0,800 | 0,000 |
| Gemma 4 E4B | tanpa RAG | 0,000 | 0,000–0,000 | 0,000 | 0,000 | 0,100 |
| Gemma 4 E4B | FAISS (eksak) | 0,907 | 0,787–1,000 | 0,700 | 0,800 | 0,000 |
| Gemma 4 E4B | Qdrant | 0,907 | 0,787–1,000 | 0,700 | 0,800 | 0,000 |
| Gemma 4 E4B | pgvector | 0,907 | 0,787–1,000 | 0,700 | 0,800 | 0,000 |
| Gemma 4 E4B | Milvus | 0,907 | 0,787–1,000 | 0,700 | 0,800 | 0,000 |
| SEA-LION v4.5 E2B | tanpa RAG | 0,050 | 0,000–0,150 | 0,000 | 0,000 | 0,100 |
| SEA-LION v4.5 E2B | FAISS (eksak) | 0,869 | 0,766–0,959 | 0,500 | 0,600 | 0,000 |
| SEA-LION v4.5 E2B | Qdrant | 0,869 | 0,766–0,959 | 0,500 | 0,600 | 0,000 |
| SEA-LION v4.5 E2B | pgvector | 0,869 | 0,766–0,959 | 0,500 | 0,600 | 0,000 |
| SEA-LION v4.5 E2B | Milvus | 0,869 | 0,766–0,959 | 0,500 | 0,600 | 0,000 |

| Model | Token tulis/dtk | Min–maks | Token baca/dtk | Detik per jawaban p50 | p95 | Lapisan di GPU | VRAM (MB) | Ukuran model (MB) |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5 4B | 16,8 | 16,6–17,0 | 884 | 1,13 | 1,61 | 15/33 | 2.500 | 3.170 |
| Gemma 4 E2B | 45,0 | 44,6–45,2 | 3.227 | 0,32 | 0,41 | 25/36 | 2.497 | 4.375 |
| Gemma 4 E4B | 11,9 | 11,8–12,1 | 895 | 1,16 | 1,28 | 12/43 | 2.499 | 6.279 |
| SEA-LION v4.5 E2B | 50,8 | 50,4–51,2 | 3.571 | 0,28 | 0,37 | 28/36 | 2.509 | 4.209 |

Versi lebih lama dari kedua uji ini, yang dijalankan sebelum programnya masuk kontainer, tidak disertakan. Pengaturan bawaan tiap model waktu itu belum disamakan (misalnya penalti pengulangan Qwen), jadi hasilnya tidak bisa dibandingkan.
