# k8s-rag

## Docker
docker build -t k8s-rag . && \
docker run -it --rm k8s-rag bash
### docker compose build
docker compose up -d --build
#### deveopment
docker compose run --rm app bash
#### konretny skrypt
docker compose run --rm app python app/ingest.py

## Python
python ./app/chunker.py