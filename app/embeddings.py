from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ):
        # ładuje model odpowiedzialny za podobieństwo semantyczne
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        # konwertuje teksty w gęste osadzenia (dense vector embeddings)
        return self.model.encode(
            texts,
            normalize_embeddings=True,
        ).tolist()