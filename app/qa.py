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
                        "Answer the question using only the provided context.\n\n"
                        "Rules:\n"
                        "- Use only information explicitly supported by the context.\n"
                        "- Do not add assumptions, interpretations, background knowledge, "
                        "or inferred details that are not stated in the context.\n"
                        "- If the context contains multiple possible cases or behaviors, "
                        "preserve those distinctions and do not generalize one case to all cases.\n"
                        "- Answer directly and concisely.\n"
                        "- If the context does not contain enough information to answer the question, "
                        'say exactly: "I don\'t know based on the provided context."'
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
            temperature=0,
        )

        return {
            "question": question,
            "answer": response.output_text,
            "sources": results,
        }