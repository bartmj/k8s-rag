from app.retriever import Retriever


def answer_question(question: str) -> str:
    retriever = Retriever()
    results = retriever.search(question, limit=5)

    context = "\n\n---\n\n".join(
        f"Source: {r['source_path']}\n{r['text']}"
        for r in results
    )

    return f"""
Pytanie:
{question}

Kontekst:
{context}

Na tym etapie MVP zwracamy tylko znaleziony kontekst.
W następnym kroku podłącz LLM, który odpowie wyłącznie na podstawie tego kontekstu.
"""