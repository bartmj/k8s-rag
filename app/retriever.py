from app.embeddings import EmbeddingService
from app.reranker import Reranker
from app.vector_store import VectorStore
from app.sparse_embeddings import SparseEmbeddingService


class Retriever:
    """Retrieves relevant document chunks for a user query."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        sparse_embedding_service: SparseEmbeddingService,
        vector_store: VectorStore,
        reranker: Reranker | None = None,
    ) -> None:
        """Initialize retrieval components."""

        self.embedding_service = embedding_service
        self.sparse_embedding_service = sparse_embedding_service
        self.vector_store = vector_store
        self.reranker = reranker


    def search(
        self,
        question: str,
        limit: int = 5,
    ) -> list[dict]:
        """Retrieve and rerank the most relevant document chunks."""
        
        
        query_vector = self.embedding_service.embed_query(question)
        query_sparse_vector = (
            self.sparse_embedding_service.embed_query(question)
        )
        

        candidate_limit = max(limit * 5, 20)

        points = self.vector_store.search(
            query_vector=query_vector,
            query_sparse_vector=query_sparse_vector,
            limit=candidate_limit,
        )

        if self.reranker is not None:
            points = self.reranker.rerank(
                question=question,
                candidates=points,
            )

        points = points[:limit]

        return [
            {
                "chunk_id": point.payload.get("chunk_id"),
                "score": point.score,
                "text": point.payload.get("text", ""),
                "metadata": {
                    "source_file": point.payload.get("source_file"),
                    "title": point.payload.get("title"),
                    "title_path": point.payload.get("title_path"),
                    "url": point.payload.get("url"),
                },
            }
            for point in points
        ]