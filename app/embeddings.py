from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    def __init__(
        self,
        model_name: str = (
            "sentence-transformers/all-MiniLM-L6-v2"
        ),
    ):
        # ładuje model embeddingów semantycznych
        self.model = SentenceTransformer(model_name)

    # konwertuje teksty na embeddingi wektorowe
    def embed(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        return self.model.encode(
            texts,
            normalize_embeddings=True,
        ).tolist()