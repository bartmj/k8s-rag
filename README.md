# Kubernetes RAG

A Retrieval-Augmented Generation (RAG) application for answering Kubernetes-related questions using the official Kubernetes documentation. The application preprocesses documentation, stores vector embeddings in Qdrant, retrieves the most relevant chunks with semantic search, and generates answers using a locally hosted LLM through Ollama.

## References

- https://qdrant.tech/course/essentials/day-3/hybrid-search-demo/
- https://www.pinecone.io/learn/chunking-strategies/

## TODO

04_generate_retriever_eval_dataset -> generate 100 questions 

## Setup

### Python environment

```bash
conda create -n k8s-rag python=3.11
conda activate k8s-rag
pip install -r requirements.txt
```

### Ollama

```bash
ollama pull qwen3:8b
ollama serve
```

## Development

### Start dependencies

```bash
docker compose up -d qdrant ollama
```

### Open development shell

```bash
docker compose run --rm app bash
```

### Run the ingestion pipeline

```bash
python -m app.ingest
```

### Build document chunks

```bash
python -m app.build_chunks
```

### Start the API

```bash
docker compose run --service-ports app \
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

API documentation:

```
http://localhost:8000/docs
```

## Example request

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"question":"What is a Pod?","limit":5}'
```

```bash
curl -X POST "http://localhost:8000/ask" -H "Content-Type: application/json" -d '{"question":"What factors does the Kubernetes scheduler consider when choosing a node for a Pod?","limit":5}'
```

## Kubernetes documentation

Serve the local Kubernetes documentation:

```bash
cd data/kubernetes-website
make container-serve segments=en
```

## Test RAG
```bash
python -m eval.run_rag_evaluation \
  --max-items 1 \
  --seed 42 \
  --overwrite
```