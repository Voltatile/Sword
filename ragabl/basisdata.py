"""Satu kelas per vector database, semuanya dengan antarmuka yang sama:

    isi(vektor)           masukkan semua vektor (id = nomor baris)
    bangun_indeks()       bangun HNSW sampai benar-benar selesai
    atur_ef(ef)           ganti ef_search tanpa membangun ulang indeks (tidak ada di FAISS)
    cari(vektor, k)       daftar (id, skor) dari yang paling mirip

Vektor sudah dinormalkan, jadi semua database memakai inner product
(hasilnya sama dengan cosine similarity) dengan parameter HNSW yang sama.

Nama host di bawah adalah nama layanan di docker-compose.yml: program berjalan di
kontainer pada jaringan yang sama dengan database.
"""
import time

from . import host
from .util import Galat

NAMA = "chunk"


class Faiss:
    """Pencarian eksak di dalam proses Python. Acuan untuk menghitung recall."""
    layanan = None

    def __init__(self, dim, hnsw):
        import faiss
        self.indeks = faiss.IndexFlatIP(dim)

    def isi(self, vektor):
        self.indeks.add(vektor)

    def bangun_indeks(self):
        pass

    def cari(self, v, k):
        skor, ids = self.indeks.search(v[None, :], k)
        return [(int(i), float(s)) for i, s in zip(ids[0], skor[0])]

    def tutup(self):
        pass


class Qdrant:
    layanan = "qdrant"

    def __init__(self, dim, hnsw):
        from qdrant_client import QdrantClient, models
        self.m = models
        self.ef = hnsw["ef_search"]
        self.k = QdrantClient(host="qdrant", port=6333, grpc_port=6334, prefer_grpc=True, timeout=600)
        self.k.create_collection(
            NAMA,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.DOT),
            hnsw_config=models.HnswConfigDiff(
                m=hnsw["m"], ef_construct=hnsw["ef_construction"], full_scan_threshold=10),
            # 0 = indeks belum dibangun selama pengisian, supaya waktunya terpisah.
            optimizers_config=models.OptimizersConfigDiff(default_segment_number=1, indexing_threshold=0),
        )

    def isi(self, vektor):
        self.n = len(vektor)
        for a in range(0, self.n, 500):
            b = min(a + 500, self.n)
            self.k.upsert(NAMA, wait=True, points=self.m.Batch(
                ids=list(range(a, b)), vectors=vektor[a:b].tolist()))

    def bangun_indeks(self):
        self.k.update_collection(NAMA, optimizers_config=self.m.OptimizersConfigDiff(indexing_threshold=1))
        batas = time.monotonic() + 3600
        while True:
            info = self.k.get_collection(NAMA)
            if info.status == self.m.CollectionStatus.GREEN and (info.indexed_vectors_count or 0) >= self.n:
                return
            if time.monotonic() > batas:
                raise TimeoutError(f"Indeks Qdrant belum selesai: {info.indexed_vectors_count}/{self.n}")
            time.sleep(0.2)

    def atur_ef(self, ef):
        self.ef = ef

    def cari(self, v, k):
        r = self.k.query_points(NAMA, query=v.tolist(), limit=k, with_payload=False,
                                search_params=self.m.SearchParams(hnsw_ef=self.ef))
        return [(int(p.id), float(p.score)) for p in r.points]

    def tutup(self):
        self.k.close()


class PgVector:
    layanan = "pgvector"

    def __init__(self, dim, hnsw):
        import psycopg
        from pgvector.psycopg import register_vector
        self.hnsw = hnsw
        self.k = psycopg.connect("host=pgvector port=5432 user=rag password=rag dbname=rag", autocommit=True)
        self.k.execute("CREATE EXTENSION vector")
        register_vector(self.k)
        self.k.execute(f"CREATE TABLE {NAMA} (id integer PRIMARY KEY, v vector({int(dim)}))")

    def isi(self, vektor):
        with self.k.cursor() as c, c.copy(f"COPY {NAMA} (id, v) FROM STDIN WITH (FORMAT BINARY)") as salin:
            salin.set_types(["int4", "vector"])
            for i, v in enumerate(vektor):
                salin.write_row((i, v))

    def bangun_indeks(self):
        h = self.hnsw
        # Vektor disimpan di luar tabel utama (TOAST), sehingga Postgres mengira tabelnya kecil dan
        # membangun indeks dengan satu proses. 7 pekerja + 1 proses utama = 8 CPU, batas semua database.
        self.k.execute(f"ALTER TABLE {NAMA} SET (parallel_workers = 7)")
        self.k.execute("SET max_parallel_maintenance_workers = 7")
        self.k.execute(f"CREATE INDEX ON {NAMA} USING hnsw (v vector_ip_ops) "
                       f"WITH (m = {int(h['m'])}, ef_construction = {int(h['ef_construction'])})")
        self.k.execute(f"ANALYZE {NAMA}")
        self.atur_ef(h["ef_search"])
        # Pada korpus kecil, Postgres bisa memilih membaca seluruh tabel (pencarian eksak).
        self.k.execute("SET enable_seqscan = off")

    def atur_ef(self, ef):
        self.k.execute(f"SET hnsw.ef_search = {int(ef)}")

    def cari(self, v, k):
        r = self.k.execute(f"SELECT id, -(v <#> %s) FROM {NAMA} ORDER BY v <#> %s LIMIT %s", (v, v, k)).fetchall()
        return [(i, float(s)) for i, s in r]

    def pakai_indeks(self, v, k):
        r = self.k.execute(f"EXPLAIN SELECT id FROM {NAMA} ORDER BY v <#> %s LIMIT %s", (v, k)).fetchall()
        return any("Index Scan" in b[0] for b in r)

    def tutup(self):
        self.k.close()


class Milvus:
    layanan = "milvus"

    def __init__(self, dim, hnsw):
        from pymilvus import DataType, MilvusClient
        self.hnsw = hnsw
        self.ef = hnsw["ef_search"]
        self.k = MilvusClient("http://milvus:19530", timeout=600)
        skema = MilvusClient.create_schema(auto_id=False)
        skema.add_field("id", DataType.INT64, is_primary=True)
        skema.add_field("v", DataType.FLOAT_VECTOR, dim=dim)
        # Strong: semua data yang sudah masuk pasti ikut dicari.
        self.k.create_collection(NAMA, schema=skema, consistency_level="Strong")

    def isi(self, vektor):
        self.n = len(vektor)
        for a in range(0, self.n, 1000):
            self.k.insert(NAMA, [{"id": a + j, "v": v} for j, v in enumerate(vektor[a:a + 1000])])
        self.k.flush(NAMA)

    def bangun_indeks(self):
        self._gabung_segmen()
        p = self.k.prepare_index_params()
        p.add_index("v", index_type="HNSW", metric_type="IP",
                    params={"M": self.hnsw["m"], "efConstruction": self.hnsw["ef_construction"]})
        self.k.create_index(NAMA, p)
        self._tunggu(lambda: self.k.describe_index(NAMA, "v")["pending_index_rows"] == 0, "Indeks")
        self.k.load_collection(NAMA)

    def _gabung_segmen(self):
        """Satukan data menjadi satu segmen, seperti Qdrant.

        Tanpa ini Milvus menggabungnya sendiri di latar belakang sekitar semenit kemudian dan membangun
        ulang indeksnya, tepat saat latensi sedang diukur. Satu perintah belum tentu menghasilkan satu segmen.
        """
        def tergabung():
            if self._baris_segmen() == [self.n]:
                return True
            kerja = self.k.compact(NAMA)
            self._tunggu(lambda: self.k.get_compaction_state(kerja) == "Completed", "Penggabungan segmen")
            return self._baris_segmen() == [self.n]
        self._tunggu(tergabung, "Penggabungan segmen", 300)

    def _baris_segmen(self):
        return [s.num_rows for s in self.k.list_persistent_segments(NAMA)]

    @staticmethod
    def _tunggu(selesai, apa, batas=3600):
        akhir = time.monotonic() + batas
        while not selesai():
            if time.monotonic() > akhir:
                raise TimeoutError(f"{apa} Milvus belum selesai setelah {batas} detik")
            time.sleep(0.2)

    def atur_ef(self, ef):
        self.ef = ef

    def cari(self, v, k):
        r = self.k.search(NAMA, [v], anns_field="v", limit=k,
                          search_params={"metric_type": "IP", "params": {"ef": self.ef}})
        return [(int(h["id"]), float(h["distance"])) for h in r[0]]

    def tutup(self):
        self.k.close()


KELAS = {"faiss": Faiss, "qdrant": Qdrant, "pgvector": PgVector, "milvus": Milvus}


def siap(nama):
    """True bila database di dalam kontainer sudah bisa menerima perintah."""
    import requests
    try:
        if nama == "qdrant":
            return requests.get("http://qdrant:6333/readyz", timeout=3).ok
        if nama == "milvus":
            if not requests.get("http://milvus:9091/healthz", timeout=3).ok:
                return False
            from pymilvus import MilvusClient
            k = MilvusClient("http://milvus:19530", timeout=5)
            k.list_collections()
            k.close()
            return True
        if nama == "pgvector":
            import psycopg
            psycopg.connect("host=pgvector port=5432 user=rag password=rag dbname=rag", connect_timeout=3).close()
            return True
    except Exception:
        return False
    raise ValueError(nama)


def tunggu_siap(nama, batas=300):
    akhir = time.monotonic() + batas
    while not siap(nama):
        if time.monotonic() > akhir:
            raise Galat(f"{nama} tidak siap setelah {batas} detik. Log terakhir:\n{host.minta('log', db=nama)}")
        time.sleep(1)
