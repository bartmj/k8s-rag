from qdrant_client import QdrantClient, models
from qdrant_client.models import PointStruct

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

        # Create our collection with both sparse (bm25) and dense vectors
        self.client.recreate_collection(
            collection_name=self.collection,
            vectors_config={
                "dense": models.VectorParams(
                    distance=models.Distance.COSINE,
                    size=vector_size,
                ),
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF
                )
            }
        )

    def upsert_chunks(
        self,
        chunks: list[dict],
        dense_vectors: list[list[float]],
        sparse_vectors: list[models.SparseVector],
        batch_size: int = 100,
    ) -> None:
        """Insert dense and sparse embeddings into Qdrant in batches."""

        if len(chunks) != len(dense_vectors):
            raise ValueError(
                "The number of chunks must match the number of dense vectors."
            )

        if len(chunks) != len(sparse_vectors):
            raise ValueError(
                "The number of chunks must match the number of sparse vectors."
            )

        # Process chunks in batches to avoid sending a large request.
        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start:start + batch_size]
            batch_dense_vectors = dense_vectors[start:start + batch_size]
            batch_sparse_vectors = sparse_vectors[start:start + batch_size]

            points = []

            # Pair each chunk with its corresponding dense and sparse embeddings.
            for chunk, dense_vector, sparse_vector in zip(
                batch_chunks,
                batch_dense_vectors,
                batch_sparse_vectors,
            ):
                payload = dict(chunk)

                points.append(
                    PointStruct(
                        id=chunk["chunk_id"],
                        vector={
                            "dense": dense_vector,
                            "sparse": sparse_vector,
                        },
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
        query_sparse_vector: models.SparseVector,
        limit: int = 5,
    ):
        """Search the collection for the most similar vectors."""

        response = self.client.query_points(
            collection_name=self.collection,
            prefetch=[
                models.Prefetch(
                    query=query_vector,
                    using="dense",
                    limit=limit * 4,
                ),
                models.Prefetch(
                    query=query_sparse_vector,
                    using="sparse",
                    limit=limit * 4,
                )
            ],
            query=models.FusionQuery(
                fusion=models.Fusion.RRF,
            ),
            limit=limit,
            with_payload=True,
        )

        return response.points

