import os
from dotenv import load_dotenv


load_dotenv()


QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "k8s_docs")

HNSW_M = 16
HNSW_EF_CONSTRUCT = 200
DEFAULT_HNSW_EF = 128