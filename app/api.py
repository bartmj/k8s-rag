from fastapi import FastAPI
from pydantic import BaseModel
from app.retriever import Retriever

app = FastAPI()
retriever = Retriever()


class QueryRequest(BaseModel):
    question: str
    limit: int = 10


@app.post("/search")
def search(request: QueryRequest):
    return {
        "question": request.question,
        "results": retriever.search(request.question, request.limit),
    }