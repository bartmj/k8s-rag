from app.chunker import chunk_markdown
from app.cleaner import clean_markdown
from app.embeddings import EmbeddingModel
from app.loaders import load_markdown_files
from app.vector_store import VectorStore


RAW_DOCS_DIR = "data/kubernetes-website/content/en/docs"


# uruchamia pipeline ingestu dokumentów
def run_ingest():
    docs = load_markdown_files(RAW_DOCS_DIR)

    all_chunks = []

    for doc in docs:
        cleaned = clean_markdown(doc["text"])
        chunks = chunk_markdown(
            cleaned,
            doc["path"],
        )
        all_chunks.extend(chunks)

    embedding_model = EmbeddingModel()

    texts = [
        chunk["text"]
        for chunk in all_chunks
    ]

    vectors = embedding_model.embed(texts)

    store = VectorStore()

    store.recreate_collection(
        vector_size=len(vectors[0]),
    )

    store.upsert_chunks(
        all_chunks,
        vectors,
    )

    print(
        f"Indexed {len(all_chunks)} chunks"
    )


if __name__ == "__main__":
    run_ingest()