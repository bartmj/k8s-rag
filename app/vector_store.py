from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    HnswConfigDiff,
    PointStruct,
    VectorParams,
)

from app.config import (
    HNSW_EF_CONSTRUCT,
    HNSW_M,
    QDRANT_API_KEY,
    QDRANT_COLLECTION,
    QDRANT_URL,
)


class VectorStore:
    def __init__(self):
        self.client = QdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            timeout=60.0,
        )
        self.collection = QDRANT_COLLECTION

    def recreate_collection(self, vector_size: int) -> None:
        self.client.recreate_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
                hnsw_config=HnswConfigDiff(
                    m=HNSW_M,
                    ef_construct=HNSW_EF_CONSTRUCT,
                ),
            ),
        )

    def upsert_chunks(
        self,
        chunks: list[dict],
        vectors: list[list[float]],
    ) -> None:
        points = []

        for chunk, vector in zip(chunks, vectors):
            payload = {
                key: value
                for key, value in chunk.items()
                if key != "embedding"
            }

            points.append(
                PointStruct(
                    id=str(uuid4()),
                    vector=vector,
                    payload=payload,
                )
            )

        self.client.upsert(
            collection_name=self.collection,
            points=points,
        )