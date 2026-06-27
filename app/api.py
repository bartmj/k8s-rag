from fastapi import FastAPI
from openai import OpenAI
from pydantic import BaseModel

from app.config import settings
from app.embeddings import EmbeddingService
from app.qa import QAService
from app.retriever import Retriever
from app.vector_store import VectorStore


app = FastAPI()

embedding_service = EmbeddingService()
vector_store = VectorStore()

retriever = Retriever(
    embedding_service=embedding_service,
    vector_store=vector_store,
)

client = OpenAI(
    api_key=settings.llm_api_key,
    base_url=settings.llm_base_url,
)

print("base_url =", client.base_url)

qa_service = QAService(
    retriever=retriever,
    client=client,
)


class QueryRequest(BaseModel):
    question: str
    limit: int = 5


@app.post("/search")
def search(request: QueryRequest):
    return {
        "question": request.question,
        "results": retriever.search(request.question, request.limit),
    }


@app.post("/ask")
def ask(request: QueryRequest):
    return qa_service.answer(
        question=request.question,
        limit=request.limit,
    )