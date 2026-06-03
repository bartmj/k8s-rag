import time

from qdrant_client import models
from sentence_transformers import SentenceTransformer

from app.ingest import RAW_DOCS_DIR
from app.vector_store import VectorStore
from app.loaders import load_markdown_files
from app.cleaner import clean_markdown
from app.chunker import chunk_markdown
from experiments.configs import HNSW_CONFIGS, COLLECTIONS
import numpy as np

def prepare_dataset():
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


def get_encoder() -> SentenceTransformer:
    return SentenceTransformer("all-MiniLM-L6-v2")


def create_collections(store: VectorStore) -> None:

    for config in HNSW_CONFIGS:
        collection_name = f"{COLLECTIONS['baseline']}_{config['name']}"
        if store.client.collection_exists(collection_name=collection_name):
            store.client.delete_collection(collection_name=collection_name)

        store.client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
            hnsw_config=models.HnswConfigDiff(
                m=config["m"],
                ef_construct=config["ef_construct"],
                full_scan_threshold=10,  # force HNSW instead of full scan
            ),
            optimizers_config=models.OptimizersConfigDiff(
                indexing_threshold=10
            ),  # Force indexing even on small sets for demo
        )
        print(f"Created collection: {collection_name}")


def get_collection_names(store: VectorStore) -> list[str]:
    names = []

    for c in store.client.get_collections().collections:
        names.append(c.name)

    return names


# funkcja generuje embeddingi dla tekstów, tworzy punkty Qdrant z metadanymi, 
# uploaduje je do kolekcji i mierzy czas całego uploadu dla różnych konfiguracji HNSW
def upload_with_timing(
    store: VectorStore,
    encoder: SentenceTransformer,
    collection_name: str,
    data: list[dict],
    config_name: str,
) -> float:
    embeddings = encoder.encode([item["text"] for item in data], show_progress_bar=True).tolist()
 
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
    store.client.query_points(collection_name=collection_name, query=points[0].vector, limit=1)

    # zapisuje punkty do Qdrant i mierzy czas całego uploadu dla danej konfiguracji HNSW
    start_time = time.time()
    store.client.upload_points(collection_name=collection_name, points=points)
    upload_time = time.time() - start_time

    print(f"{config_name}: Uploaded {len(points)} points to {collection_name} in {upload_time:.2f} seconds")
    return upload_time

def wait_for_indexing(collection_name: str, timeout: int = 60, poll_interval: int = 1, store: VectorStore = None) -> None:
    print(f"Waiting for collection '{collection_name}' to be indexed...")
    start_time = time.time()

    while time.time() - start_time < timeout:
        info = store.client.get_collection(collection_name=collection_name)

        if info.indexed_vectors_count > 0 and info.status == models.CollectionStatus.GREEN:
            print(f"Success! Collection '{collection_name}' is indexed and ready.")
            print(f" - Status: {info.status.value}")
            print(f" - Indexed vectors: {info.indexed_vectors_count}")
            return

        print(f" - Status: {info.status.value}, Indexed vectors: {info.indexed_vectors_count}. Waiting...")
        time.sleep(poll_interval)

    info = store.client.get_collection(collection_name=collection_name)
    raise Exception(
        f"Timeout reached after {timeout} seconds. Collection '{collection_name}' is not ready. "
        f"Final status: {info.status.value}, Indexed vectors: {info.indexed_vectors_count}"
    )

def benchmark_search(collection_name, query_embedding, ef_values=[64, 128, 256],  store: VectorStore = None):
    # Warmup
    store.client.query_points(collection_name=collection_name, query=query_embedding, limit=1)

    # hnsw_ef: higher = better recall, but slower. Tune per your latency goal.
    results = {}
    for hnsw_ef in ef_values:
        times = []

        # Run multiple queries for more reliable timing
        for _ in range(25):
            start_time = time.time()

            _ = store.client.query_points(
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



def run():
    store = VectorStore()
    encoder = get_encoder()
    dataset = prepare_dataset()

    create_collections(store)

    # Upload to each collection
    upload_times = {}

    for config in HNSW_CONFIGS:
        collection_name = f"{COLLECTIONS['baseline']}_{config['name']}"

        upload_times[config["name"]] = upload_with_timing(
            store,
            encoder,
            collection_name,
            dataset,
            config["name"],
        )

    for config in HNSW_CONFIGS:
        if config["m"] > 0:  # m=0 has no HNSW to wait for
            collection_name = f"my_domain_{config['name']}"
            wait_for_indexing(collection_name)

    test_query = "your test query"
    query_embedding = encoder.encode(test_query).tolist()

    performance_results = {}
    for config in HNSW_CONFIGS:
        if config["m"] > 0:  # Skip m=0 collections for search
            collection_name = f"my_domain_{config['name']}"
            performance_results[config["name"]] = benchmark_search(
                collection_name, query_embedding
            )

    print("\n1) Upload Performance:")
    for config_name, time_taken in upload_times.items():
        print(f"   {config_name}: {time_taken:.2f}s")
    

    




if __name__ == "__main__":
    run()


    