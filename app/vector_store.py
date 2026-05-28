from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from uuid import uuid4

class VectorStore:
    def __init__(self, host: str = "qdrant", port: int = 6333, collection: str = "k8s_docs"):
        self.client = QdrantClient(host=host, port=port)
        self.collection = collection
