from app.vector_store import VectorStore
from experiments.configs import HNSW_CONFIGS, COLLECTIONS
from sentence_transformers import SentenceTransformer
import numpy as np
from qdrant_client import models

def run():
    store = VectorStore()

    # for c in store.client.get_collections().collections:
    #     info = store.client.get_collection(c.name)
    #     print(c.name, info.points_count, info.indexed_vectors_count)

    encoder = SentenceTransformer("all-MiniLM-L6-v2")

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



if __name__ == "__main__":
    run()