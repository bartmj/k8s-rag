from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
)

from app.config import settings


class VectorStore:
    """Wrapper around Qdrant for indexing and searching document chunks."""

    def __init__(self):
        self.client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            timeout=60.0,
        )
        self.collection = settings.qdrant_collection

    def recreate_collection(self, vector_size: int) -> None:
        """Recreate the collection with the configured vector settings."""

        self.client.recreate_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
        )

    def upsert_chunks(
        self,
        chunks: list[dict],
        vectors: list[list[float]],
        batch_size: int = 100,
    ) -> None:
        """Insert chunk embeddings into Qdrant in batches."""

        if len(chunks) != len(vectors):
            raise ValueError(
                "The number of chunks must match the number of vectors."
            )

        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start:start + batch_size]
            batch_vectors = vectors[start:start + batch_size]

            points = []

            for chunk, vector in zip(batch_chunks, batch_vectors):
                if "chunk_id" not in chunk:
                    raise KeyError(
                        f"Missing 'chunk_id' in chunk: {chunk}"
                    )

                payload = {
                    key: value
                    for key, value in chunk.items()
                    if key != "embedding"
                }

                points.append(
                    PointStruct(
                        id=chunk["chunk_id"],
                        vector=vector,
                        payload=payload,
                    )
                )

            self.client.upsert(
                collection_name=self.collection,
                points=points,
                wait=True,
            )

            print(
                f"Upserted "
                f"{start + len(points)} / {len(chunks)} chunks"
            )

    def search(
        self,
        query_vector: list[float],
        limit: int = 5,
    ):
        """Search the collection for the most similar vectors."""

        response = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )

        return response.pointss