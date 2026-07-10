# Kubernetes RAG

A Retrieval-Augmented Generation (RAG) application for answering Kubernetes-related questions using the official Kubernetes documentation. The application preprocesses documentation, stores vector embeddings in Qdrant, retrieves the most relevant chunks with semantic search, and generates answers using a locally hosted LLM through Ollama.

## References

* https://qdrant.tech/course/essentials/day-3/hybrid-search-demo/
* https://www.pinecone.io/learn/chunking-strategies/

## TODO

* dodać nowe sekcje:
git sparse-checkout add \
  content/en/docs/concepts/overview \
  content/en/docs/concepts/containers
* `reranker` – przejrzeć jeszcze raz linijka po linjce
* poczytać https://qdrant.tech/course/essentials/day-3/hybrid-search-demo/
* `upsert_chunks` – reduce cognitive complexity
* `chunker` – reduce cognitive complexity

## Installation

### Local environment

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

## Running the project

### Docker Compose

```bash
docker compose build
```

```bash
docker compose up --build app qdrant ollama
```

### API only

```bash
docker compose run --service-ports app \
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

### Ingest pipeline

```bash
python -m app.ingest
```

### API documentation

```
http://localhost:8000/docs
```

## Example request

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"question":"What is a Pod?","limit":5}'
```


## Development

### Open a development shell

```bash
docker compose run --rm app bash
```

### Run a specific script

```bash
docker compose run --rm app python app/ingest.py
```

### Start only Qdrant

```bash
docker compose up -d qdrant
```

### Build image

```bash
docker build -t k8s-rag .
docker run -it --rm k8s-rag bash
```

### Rebuild services

```bash
docker compose up --build
```

### Rebuild without cache

```bash
docker compose build --no-cache app
```

## Experiments

### Benchmark

```bash
python -m experiments.benchmark_hnsw
```

### Build chunks

```bash
python -m app.build_chunks
```

### Local development workflow

```bash
docker compose up -d qdrant

conda activate k8s-rag

python -m experiments.benchmark_hnsw
```

## Reset Docker environment

```bash
docker compose down --remove-orphans
docker network rm k8s-rag_default
docker compose up --build app qdrant ollama
```

## Ollama API examples

```bash
curl http://localhost:11434/api/generate \
  -d '{
    "model": "qwen3:8b",
    "prompt": "Say hello",
    "stream": false,
    "think": false
  }'
```

```bash
curl http://localhost:11434/api/generate \
  -d '{
    "model": "qwen3:8b",
    "prompt": "What should you do if the default StorageClass does not fit well with your expected workload?",
    "stream": false,
    "think": false
  }'
```

```bash
curl -s http://localhost:11434/api/generate \
  -d '{
    "model": "qwen3:8b",
    "prompt": "What is a ConfigMap?",
    "stream": false,
    "think": false
  }' | jq -r '.response'
```

## generowanie benchmarku
Etap 1 – prototyp

Wygeneruj pytania dla 20 chunków.

Sprawdź:

czy pytania są dobre,
czy odpowiedzi są poprawne,
czy JSON jest zgodny z oczekiwaniami.
Etap 2 – pilotaż

Potem zwiększ do 100–200 chunków.

To już wystarczy do pierwszych testów retrievera.

Etap 3 – pełny benchmark

Dopiero gdy prompt będzie dopracowany, wygeneruj pytania dla wszystkich chunków. To możesz zostawić na noc.

###
Masz więc bardzo logiczną sekwencję eksperymentów do opisania:

Dense retrieval (baseline)
Hybrid retrieval (dense + sparse) → wyraźna poprawa Recall i MRR
Hybrid + reranker → próba dalszej poprawy Recall@1 i MRR

To jest spójna ścieżka badawcza i łatwa do uzasadnienia w pracy.


<!-- API -->
```bash
curl -s http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Hive an example manifest that shows the required fields and object spec for a Kubernetes Deployment.",
    "limit": 5
  }' | jq