from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from uuid import uuid4

# klasa służąca do zarządzania kolekcją Qdrant
class VectorStore:
    def __init__(self, host: str = "qdrant", port: int = 6333, collection: str = "k8s_docs"):
        self.client = QdrantClient(host=host, port=port)
        self.collection = collection
        # funkcja tworząca na nowo kolekcję
        def recreate_collection(self, vectors_size: int):
            self.client.recreate_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(
                size=vectors_size,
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
            
        
            
        
