from typing import Any

from app.config import settings
from app.retriever import Retriever


class QAService:
    def __init__(
        self,
        retriever: Retriever,
        client: Any,
    ) -> None:
        self.retriever = retriever
        self.client = client

    def answer(self, question: str, limit: int = 5) -> dict:
        results = self.retriever.search(question, limit)

        if not results:
            return {
                "question": question,
                "answer": "No relevant documents found.",
                "sources": [],
            }

        context = "\n\n---\n\n".join(
            result["text"] for result in results
        )

        response = self.client.responses.create(
            model=settings.llm_model,
            input=[
                {
                    "role": "system",
                    "content": (
                        "Answer the question using only the provided context. "
                        "If the context does not contain the answer, say: "
                        '"I don\'t know based on the provided context."'
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Context:\n{context}\n\n"
                        f"Question:\n{question}"
                    ),
                },
            ],
        )

        return {
            "question": question,
            "answer": response.output_text,
            "sources": results,
        }