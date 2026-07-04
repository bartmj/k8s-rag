from fastapi import FastAPI
from openai import OpenAI
from pydantic import BaseModel

from app.config import settings
from app.embeddings import EmbeddingService
from app.qa import QAService
from app.retriever import Retriever
from app.sparse_embeddings import SparseEmbeddingService
from app.vector_store import VectorStore


app = FastAPI()

# Initialize embedding services.
embedding_service = EmbeddingService()
sparse_embedding_service = SparseEmbeddingService()

# Initialize vector store.
vector_store = VectorStore()

# Initialize retriever.
retriever = Retriever(
    embedding_service=embedding_service,
    sparse_embedding_service=sparse_embedding_service,
    vector_store=vector_store,
)

# Initialize LLM client.
client = OpenAI(
    api_key=settings.llm_api_key,
    base_url=settings.llm_base_url,
)

# Initialize QA service.
qa_service = QAService(
    retriever=retriever,
    client=client,
)


class QueryRequest(BaseModel):
    """Request body for search and question-answering endpoints."""

    question: str
    limit: int = 5


@app.post("/search")
def search(request: QueryRequest):
    """Return the top matching document chunks for a query."""
    return {
        "question": request.question,
        "results": retriever.search(request.question, request.limit),
    }


@app.post("/ask")
def ask(request: QueryRequest):
    """Generate an answer using retrieval-augmented generation (RAG)."""
    return qa_service.answer(
        question=request.question,
        limit=request.limit,
    )