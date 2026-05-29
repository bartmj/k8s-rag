# k8s-rag

## Docker
docker build -t k8s-rag . && \
docker run -it --rm k8s-rag bash
### docker compose
docker compose up -d --build
#### deveopment
docker compose run --rm app bash
#### konretny skrypt
docker compose run --rm app python app/ingest.py
#### osobny w tle
docker compose up -d qdrant

## Python
python ./app/chunker.py