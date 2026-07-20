from dataclasses import dataclass

from qdrant_client.models import ScoredPoint
from sentence_transformers import CrossEncoder


@dataclass
class RerankedCandidate:
    candidate: ScoredPoint
    reranker_score: float

    @property
    def retrieval_score(self) -> float:
        return float(self.candidate.score)


class Reranker:
    """Reorder retrieved chunks using a cross-encoder."""

    def __init__(
        self,
        model_name: str = (
            "cross-encoder/ms-marco-MiniLM-L6-v2"
        ),
    ) -> None:
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        question: str,
        candidates: list[ScoredPoint],
    ) -> list[RerankedCandidate]:
        if not candidates:
            return []

        pairs = []

        for candidate in candidates:
            text = candidate.payload.get("text")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Candidate {candidate.id} "
                    "does not contain valid text."
                )

            pairs.append(
                (
                    question,
                    text,
                )
            )

        scores = self.model.predict(
            pairs,
            batch_size=32,
            show_progress_bar=False,
        )

        reranked = [
            RerankedCandidate(
                candidate=candidate,
                reranker_score=float(score),
            )
            for candidate, score in zip(
                candidates,
                scores,
                strict=True,
            )
        ]

        return sorted(
            reranked,
            key=lambda item: item.reranker_score,
            reverse=True,
        )