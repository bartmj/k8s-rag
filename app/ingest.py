from app.build_chunks import build_chunks
from app.embeddings import EmbeddingService
from app.vector_store import VectorStore
from app.sparse_embeddings import SparseEmbeddingService

def run_ingest() -> None:
    # Build chunks using the shared chunking pipeline.
    all_chunks = build_chunks()

    # Remove chunks that are unlikely to improve retrieval quality.
    all_chunks = [
        chunk
        for chunk in all_chunks
        if not is_low_value_chunk(chunk)
    ]

    # Initialize the embedding model used to convert chunk texts into vectors.
    dense_embedding_service = EmbeddingService()

    # Initialize the sparse embedding model used to convert chunk texts into sparse vectors.
    sparse_embedding_service = SparseEmbeddingService()
    
    # Extract only chunk content because embeddings should not be generated
    # from metadata.
    texts = [
        chunk["text"]
        for chunk in all_chunks
    ]

    # Generate one vector embedding for each chunk text.
    dense_vectors = dense_embedding_service.embed(texts)

    # Generate one sparse vector embedding for each chunk text.
    sparse_vectors = sparse_embedding_service.embed(texts)

    # Initialize the vector store client.
    store = VectorStore()

    # Recreate the collection so the index matches the current chunk set.
    store.recreate_collection(
        vector_size=len(dense_vectors[0]),
    )

    # Store chunks together with their dense and sparse embeddings.
    store.upsert_chunks(
        chunks=all_chunks,
        dense_vectors=dense_vectors,
        sparse_vectors=sparse_vectors,
    )

    print(
        f"Indexed {len(all_chunks)} chunks"
    )


def is_low_value_chunk(chunk: dict) -> bool:
    """Return True for short index chunks without useful links."""

    return (
        chunk["source_file"].endswith("_index.md")
        and chunk["word_count"] < 50
        and not chunk["links"]
    )


if __name__ == "__main__":
    run_ingest()