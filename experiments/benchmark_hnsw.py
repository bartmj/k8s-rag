import time
from xmlrpc import client

from qdrant_client import models
from sentence_transformers import SentenceTransformer

from app.ingest import RAW_DOCS_DIR
from app.vector_store import VectorStore
from app.loaders import load_markdown_files
from app.cleaner import clean_markdown
from app.chunker import chunk_markdown
from experiments.configs import HNSW_CONFIGS, COLLECTIONS
import numpy as np
from datasets import load_dataset


# przygotowuje dane z katalogu RAW_DOCS_DIR, ładując pliki markdown, 
# czyszcząc je i dzieląc na chunki zgodnie z logiką w app.chunker
def prepare_k8_dataset() -> list[dict]:
    docs = load_markdown_files(RAW_DOCS_DIR)

    all_chunks = []

    for doc in docs:
        cleaned = clean_markdown(doc["text"])

        chunks = chunk_markdown(
            cleaned,
            doc["path"],
        )

        all_chunks.extend(chunks)

    return all_chunks


# pobiera fragment datasetu DBpedia z Hugging Face
# i zamienia go na format zgodny z chunkami używanymi w projekcie
def prepare_dbpedia_dataset(limit: int = 10_000) -> list[dict]:

    # pobiera pierwsze 'limit' rekordów ze splitu train
    ds = load_dataset(
        "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-100K",
        split=f"train[:{limit}]",
    )

    # tworzy listę słowników w formacie zgodnym z resztą pipeline'u
    return [
        {
            # główna treść dokumentu, z której później powstanie embedding
            "text": row["text"],

            # informacja o źródle danych
            "source": "dbpedia",

            # tytuł encji z DBpedii
            # jeśli pole nie istnieje, zwróć pusty string
            "title": row.get("title", ""),

            # sztuczna ścieżka podobna do tej używanej w dokumentacji Kubernetes
            # ułatwia identyfikację rekordów podczas debugowania
            "path": f"dbpedia/{i}",
        }

        # enumerate dodaje numer rekordu:
        # i = 0, 1, 2, ...
        # row = pojedynczy rekord datasetu
        for i, row in enumerate(ds)

        # pomiń rekordy bez pola text lub z pustym textem
        if row.get("text")
    ]


class HNSWBenchmark:
    def __init__(self, store, encoder, configs, collections):
        self.store = store
        self.client = store.client
        self.encoder = encoder
        self.configs = configs
        self.collections = collections

    def get_collection_name(self, dataset_name: str, config_name: str) -> str:
        return f"{self.collections[dataset_name]}_{config_name}"

    def create_collections(self, dataset_name: str) -> None:
        for config in HNSW_CONFIGS:
            collection_name = self.get_collection_name(dataset_name, config["name"])

            if self.client.collection_exists(collection_name=collection_name):
                self.client.delete_collection(collection_name=collection_name)

            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=384,
                    distance=models.Distance.COSINE,
                ),
                hnsw_config=models.HnswConfigDiff(
                    m=config["m"],
                    ef_construct=config["ef_construct"],
                    full_scan_threshold=10,
                ),
                optimizers_config=models.OptimizersConfigDiff(
                    indexing_threshold=10,
                ),
            )

            print(f"Created collection: {collection_name}")

    def get_collection_names(self) -> list[str]:
        names = []

        for collection in self.client.get_collections().collections:
            names.append(collection.name)

        return names

    # funkcja generuje embeddingi dla tekstów, tworzy punkty Qdrant z metadanymi, 
    # uploaduje je do kolekcji i mierzy czas całego uploadu dla różnych konfiguracji HNSW
    def upload_with_timing(
        self,
        collection_name: str,
        data: list[dict],
        config_name: str,
    ) -> float:
        embeddings = self.encoder.encode([item["text"] for item in data], show_progress_bar=True).tolist()
    
        points = []
        for i, item in enumerate(data):
            embedding = embeddings[i]

            points.append(
                models.PointStruct(
                    id=i,
                    vector=embedding,
                    payload={
                        **item,
                        "length": len(item["text"]),
                        "word_count": len(item["text"].split()),
                        "has_keywords": any(
                            keyword in item["text"].lower() for keyword in ["pod", "deployment"]
                        ),
                    },
                )
            )

        # Warmup
        # store.client.query_points(collection_name=collection_name, query=points[0].vector, limit=1)

        # zapisuje punkty do Qdrant i mierzy czas całego uploadu dla danej konfiguracji HNSW
        start_time = time.time()
        self.client.upload_points(collection_name=collection_name, points=points)
        upload_time = time.time() - start_time

        print(f"{config_name}: Uploaded {len(points)} points to {collection_name} in {upload_time:.2f} seconds")
        return upload_time

    # czeka na zakończenie indeksowania kolekcji po uploadzie, 
    # sprawdzając status i liczbę zindeksowanych wektorów co sekundę
    def wait_for_indexing(
        self,
        collection_name: str,
        timeout: int = 60,
        poll_interval: int = 1,
    ) -> float:
        print(f"Waiting for collection '{collection_name}' to be indexed...")

        start_time = time.time()

        while time.time() - start_time < timeout:
            info = self.client.get_collection(
                collection_name=collection_name
            )

            if (
                info.indexed_vectors_count > 0
                and info.status == models.CollectionStatus.GREEN
            ):
                indexing_time = time.time() - start_time
                print(f"Collection indexed in {indexing_time:.2f}s")
                return indexing_time

            time.sleep(poll_interval)

        info = self.client.get_collection(collection_name=collection_name)

        # jeżeli czas oczekiwania został przekroczony, a kolekcja nadal nie jest gotowa, 
        # wyrzuca wyjątek z informacją o statusie i liczbie zindeksowanych wektorów
        raise Exception(
            f"Timeout reached after {timeout} seconds. Collection '{collection_name}' is not ready. "
            f"Final status: {info.status.value}, Indexed vectors: {info.indexed_vectors_count}"
        )


    def benchmark_search(self, collection_name, query_embedding, ef_values=[64, 128, 256]):
        # Warmup
        self.client.query_points(collection_name=collection_name, query=query_embedding, limit=1)

        # hnsw_ef: higher = better recall, but slower. Tune per your latency goal.
        results = {}
        for hnsw_ef in ef_values:
            times = []

            # wysyła 25 zapytań do kolekcji z tym samym embeddingiem, 
            # mierząc czas odpowiedzi dla każdego zapytania
            for _ in range(25):
                start_time = time.time()

                _ = self.client.query_points(
                    collection_name=collection_name,
                    query=query_embedding,
                    limit=10,
                    search_params=models.SearchParams(hnsw_ef=hnsw_ef),
                    with_payload=False,
                )

                times.append((time.time() - start_time) * 1000)

            results[hnsw_ef] = {
                "avg_time": np.mean(times),
                "min_time": np.min(times),
                "max_time": np.max(times),
            }

        return results


    def show_search_results(
        self,
        collection_name: str,
        query_text: str,
        limit: int = 3,
    ) -> None:

        query_embedding = self.encoder.encode(query_text).tolist()

        response = self.client.query_points(
            collection_name=collection_name,
            query=query_embedding,
            limit=limit,
        )

        print(f"\nQuery: {query_text}")
        print(f"Found {len(response.points)} results\n")

        for i, point in enumerate(response.points, start=1):
            title = point.payload.get("title", "N/A")
            score = point.score
            text = point.payload.get("text", "")

            print(f"{i}. {title}")
            print(f"   Score: {score:.4f}")
            print(f"   Text: {text[:500]}")
            print()

    
    def test_filtering_performance(self, collection_name):
        query_embedding = self.encoder.encode("test query").tolist()
        
        # Test filter without index
        filter_condition = models.Filter(
            must=[models.FieldCondition(key="length", range=models.Range(gte=10, lte=1000))]
        )

        # Demo only: unindexed_filtering_retrieve=True forces a scan; turn it off right after measuring.
        self.client.update_collection(
            collection_name=collection_name,
            strict_mode_config=models.StrictModeConfig(unindexed_filtering_retrieve=True),
        )

        # Warmup
        self.client.query_points(
            collection_name=collection_name,
            query=query_embedding,
            limit=1
        )

        # Timing without payload index
        times = []

        for _ in range(25):
            start_time = time.time()

            _ = self.client.query_points(
                collection_name=collection_name,
                query=query_embedding,
                query_filter=filter_condition,
                limit=10,
                with_payload=False,
            )

            times.append((time.time() - start_time) * 1000)

        time_without_index = np.mean(times)

        # tworzy indeks na polu "length"
        self.client.create_payload_index(
            collection_name=collection_name,
            field_name="length",
            field_schema=models.PayloadSchemaType.INTEGER,
            wait=True,
        )

        # HNSW was already built; adding the payload index doesn’t rebuild it.
        # Bump ef_construct (+1) once to trigger a safe rebuild.
        base_ef = self.client.get_collection(
            collection_name=collection_name
        ).config.hnsw_config.ef_construct
        new_ef_construct = base_ef + 1 

        self.client.update_collection(
            collection_name=collection_name,
            hnsw_config=models.HnswConfigDiff(ef_construct=new_ef_construct),
            strict_mode_config=models.StrictModeConfig(
                unindexed_filtering_retrieve=False
            ),  # Turn off scanning and use payload index instead.
        )

        self.wait_for_indexing(collection_name)

        # Warmup
        self.client.query_points(collection_name=collection_name, query=query_embedding, limit=1)

        # Timing with index
        times = []
        for _ in range(25):
            start_time = time.time()
            _ = self.client.query_points(
                collection_name=collection_name,
                query=query_embedding,
                query_filter=filter_condition,
                limit=10,
                with_payload=False,
            )
            times.append((time.time() - start_time) * 1000)
        time_with_index = np.mean(times)

        speedup = time_without_index / time_with_index

        return {
            "without_index": time_without_index,
            "with_index": time_with_index,
            "speedup": speedup,
        }

    
    def save_summary(
        self,
        path: str,
        dataset_name: str,
        point_count: int,
        upload_times: dict,
        indexing_times: dict,
        performance_results: dict,
        filtering_results: dict,
    ) -> None:
        with open(path, "w", encoding="utf-8") as file:
            file.write(f"Dataset: {dataset_name}\n")
            file.write(f"Points: {point_count}\n\n")

            file.write("Collections:\n")

            for config in self.configs:
                collection_name = self.get_collection_name(
                    dataset_name,
                    config["name"],
                )

                file.write(f"- {collection_name}\n")

            file.write("\n")
            file.write("PERFORMANCE OPTIMIZATION RESULTS\n")
            file.write("=" * 60 + "\n\n")

            file.write("1) Upload Performance:\n")
            for config_name, time_taken in upload_times.items():
                file.write(f"   {config_name}: {time_taken:.2f}s\n")

            file.write("\n2) Indexing Performance:\n")
            for config_name, time_taken in indexing_times.items():
                file.write(f"   {config_name}: {time_taken:.2f}s\n")

            file.write("\n3) Search Performance:\n")

            for config_name, results in performance_results.items():
                file.write(f"   {config_name}:\n")

                for hnsw_ef in sorted(results.keys()):
                    metrics = results[hnsw_ef]

                    file.write(
                        f"      hnsw_ef={hnsw_ef}: "
                        f"{metrics['avg_time']:.2f}ms\n"
                    )

            file.write("\n4) Filtering Impact:\n")
            file.write(f"   Without index: {filtering_results['without_index']:.2f}ms\n")
            file.write(f"   With index: {filtering_results['with_index']:.2f}ms\n")
            file.write(f"   Speedup: {filtering_results['speedup']:.1f}x\n")
            

def run():
    store = VectorStore()
    encoder = SentenceTransformer("all-MiniLM-L6-v2")

    benchmark = HNSWBenchmark(
        store=store,
        encoder=encoder,
        configs=HNSW_CONFIGS,
        collections=COLLECTIONS,
    )

    # dataset = prepare_dbpedia_dataset()
    dataset = prepare_k8_dataset()

    dataset_name = "k8s"
    benchmark.create_collections(dataset_name)

    upload_times = {}

    for config in HNSW_CONFIGS:
        collection_name = benchmark.get_collection_name(dataset_name, config["name"])

        upload_times[config["name"]] = benchmark.upload_with_timing(
            collection_name,
            dataset,
            config["name"],
        )

    indexing_times = {}

    for config in HNSW_CONFIGS:
        if config["m"] > 0:
            collection_name = benchmark.get_collection_name(dataset_name, config["name"])
            indexing_times[config["name"]] = benchmark.wait_for_indexing(collection_name, timeout=180)

    test_query = "What is a pod?"
    query_embedding = encoder.encode(test_query).tolist()

    performance_results = {}

    for config in HNSW_CONFIGS:
        if config["m"] > 0:
            collection_name = benchmark.get_collection_name(dataset_name, config["name"])

            performance_results[config["name"]] = benchmark.benchmark_search(
                collection_name,
                query_embedding,
            )

    filtering_collection_name = benchmark.get_collection_name(
        dataset_name,
        "balanced",
    )

    filtering_results = benchmark.test_filtering_performance(
        filtering_collection_name
    )

    print("=" * 60)
    print("PERFORMANCE OPTIMIZATION RESULTS")
    print("=" * 60)

    print("\n1) Upload Performance:")
    for config_name, time_taken in upload_times.items():
        print(f"   {config_name}: {time_taken:.2f}s")

    print("\n2) Indexing Performance:")
    for config_name, time_taken in indexing_times.items():
        print(f"   {config_name}: {time_taken:.2f}s")

    print("\n3) Search Performance (hnsw_ef=128):")
    for config_name, results in performance_results.items():
        if 128 in results:
            print(f"   {config_name}: {results[128]['avg_time']:.2f}ms")

    print("\n4) Filtering Impact:")
    print(f"   Without index: {filtering_results['without_index']:.2f}ms")
    print(f"   With index: {filtering_results['with_index']:.2f}ms")
    print(f"   Speedup: {filtering_results['speedup']:.1f}x")

    benchmark.save_summary(
        path=f"experiments/results/{dataset_name}_10k.txt",
        dataset_name=dataset_name,
        point_count=len(dataset),
        upload_times=upload_times,
        indexing_times=indexing_times,
        performance_results=performance_results,
        filtering_results=filtering_results,
    )
    

if __name__ == "__main__":
    run()


    