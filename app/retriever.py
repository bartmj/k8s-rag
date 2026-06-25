from app.embeddings import EmbeddingModel
from app.vector_store import VectorStore


class Retriever:
    def __init__(self):
        self.embedding_model = EmbeddingModel()
        self.store = VectorStore()

    def search(self, query: str, limit: int = 5) -> list[dict]:
        vector = self.embedding_model.embed([query])[0]

        results = self.store.client.search(
            collection_name=self.store.collection,
            query_vector=vector,
            limit=limit,
        )

        return [
            {
                "score": item.score,
                "text": item.payload["text"],
                "source_path": item.payload.get("source_path"),
                "metadata": item.payload,
            }
            for item in results
        ]