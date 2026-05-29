from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from uuid import uuid4
from app.config import QDRANT_API_KEY, QDRANT_URL, QDRANT_COLLECTION

# klasa służąca do zarządzania kolekcją Qdrant
class VectorStore:
    def __init__(self, host: str = "qdrant", port: int = 6333, collection: str = "k8s_docs"):
        self.client = QdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
        )
        self.collection = QDRANT_COLLECTION
    # funkcja tworząca na nowo kolekcję
    def recreate_collection(self, vector_size: int):
        self.client.recreate_collection(
        collection_name=self.collection,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE
        ),
    )
    # zapisuje chunki dokumentów i ich embeddingi do kolekcji Qdrant
    def upsert_chunks(self, chunks: list[dict], vectors: list[list[float]]):
        points = []

        for chunk, vector in zip(chunks, vectors):
            points.append(
                PointStruct(
                    id=str(uuid4()),
                    vector=vector,
                    payload={
                        "text": chunk["text"],
                        **chunk["metadata"],
                    },
                )
            )
    
        self.client.upsert(
            collection_name=self.collection,
            points=points,
        )
            
        
            
        
