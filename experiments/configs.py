# Test configurations
HNSW_CONFIGS = [
    # {"name": "fast_initial_upload", "m": 0, "ef_construct": 100},  # m=0 = ingest-only
    # {"name": "memory_optimized", "m": 8, "ef_construct": 100},  # m=8 = lower RAM
    {"name": "balanced", "m": 16, "ef_construct": 200}  # m=16 = balanced
    # {"name": "high_quality", "m": 32, "ef_construct": 400},  # m=32 = higher recall, slower build
]

COLLECTIONS = {
    "k8s": "k8s_docs_baseline_v0",
    "dbpedia": "dbpedia_baseline_v0",
}

# COLLECTIONS = {
#     "baseline": "k8s_docs_baseline_v0",
# }