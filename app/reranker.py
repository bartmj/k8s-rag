from sentence_transformers import CrossEncoder
from qdrant_client.models import ScoredPoint


class Reranker:
    """Reorders retrieved chunks using a cross-encoder model."""

    def __init__(
        self,
        model_name: str = (
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ),
    ) -> None:
        """Load the cross-encoder model used for reranking."""

        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        question: str,
        candidates: list[ScoredPoint],
    ) -> list[ScoredPoint]:
        """Return candidates sorted by decreasing relevance."""

        if not candidates:
            return []

        # Build (question, chunk) pairs expected by the cross-encoder.
        pairs = [
            (
                question,
                candidate.payload.get("text", ""),
            )
            for candidate in candidates
        ]

        # Predict a relevance score for each question-chunk pair.
        scores = self.model.predict(pairs)

        # Sort candidates by the predicted relevance score.
        reranked = sorted(
            zip(candidates, scores),
            key=lambda item: item[1],
            reverse=True,
        )

        return [
            candidate
            for candidate, _ in reranked
        ]