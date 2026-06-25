# k8s-rag
https://qdrant.tech/course/essentials/day-3/hybrid-search-demo/
https://www.pinecone.io/learn/chunking-strategies/
## TO DO
upsert_chunks - cognitive debt
chunker - cognitive debt
## uruchomienie aplikacji
docker compose run --service-ports app uvicorn app.api:app --host 0.0.0.0 --port 8000
### ingest
python -m app.ingest
### test
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"question": "What is a Kubernetes Deployment?", "limit": 3}'
### docs dev serwer
http://localhost:8000/docs

## Docker
docker build -t k8s-rag . && \
docker run -it --rm k8s-rag bash
### docker compose build
docker compose up -d --build
### przebudowa bez cache
docker compose build --no-cache app
### deveopment
docker compose run --rm app bash
### konretny skrypt
docker compose run --rm app python app/ingest.py
### uruchamia bazę wektorową
docker compose up -d qdrant

## eksperymenty
### środowisko wirtualne
conda create -n k8s-rag python=3.11
conda activate k8s-rag
pip install -r requirements.txt
### odpala eksperyment
python -m experiments.benchmark_hnsw
### test chunkera 
python -m experiments.export_chunks

## lokalny develompent, wszytsko
docker compose up -d qdrant && \
conda activate k8s-rag && \
python -m experiments.benchmark_hnsw


