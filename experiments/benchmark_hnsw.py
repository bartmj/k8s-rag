from app.vector_store import VectorStore
from experiments.configs import HNSW_CONFIGS, COLLECTIONS
from sentence_transformers import SentenceTransformer
import numpy as np
from qdrant_client import models
import time

def get_encoder():
    return SentenceTransformer("all-MiniLM-L6-v2")

def create_collections():

    # Test configurations
    configs = [
        {"name": "fast_initial_upload", "m": 0, "ef_construct": 100},  # m=0 = ingest-only
        {"name": "memory_optimized", "m": 8, "ef_construct": 100},  # m=8 = lower RAM
        {"name": "balanced", "m": 16, "ef_construct": 200},  # m=16 = balanced
        {"name": "high_quality", "m": 32, "ef_construct": 400},  # m=32 = higher recall, slower build
    ]

    for config in configs:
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


def get_collection_names():
    names=[]
    for c in store.client.get_collections().collections:
        info = store.client.get_collection(c.name)
        names.append(info)
    return names


# funkcja generuje embeddingi dla tekstów, tworzy punkty Qdrant z metadanymi, 
# uploaduje je do kolekcji i mierzy czas całego uploadu dla różnych konfiguracji HNSW
def upload_with_time(collection_name, data, config_name):
    embeddings = encoder.encode([data["text"] for data in data], show_progress_bar=True).tolist()
 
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
    store.client.query_points(collection_name=collection_name, query_vector=points[0].vector, limit=1)

    start_time = time.time()
    store.client.upload_points(collection_name=collection_name, points=points)
    upload_time = time.time() - start_time

    print(f"{config_name}: Uploaded {len(points)} points to {collection_name} in {upload_time:.2f} seconds")
    return upload_time



if __name__ == "__main__":
    store = VectorStore()
    encoder = get_encoder()
    # create_collections()
    