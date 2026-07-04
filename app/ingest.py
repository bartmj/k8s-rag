from app.build_chunks import build_chunks
from app.embeddings import EmbeddingService
from app.vector_store import VectorStore
from app.sparse_embeddings import SparseEmbeddingService


def create_embedding_text(chunk: dict) -> str:
    """
    Create text used for embedding a chunk.
    """

    return (
        f"Source file: {chunk['source_file']}\n"
        f"Section: {chunk['title_path']}\n\n"
        f"{chunk['text']}"
    )

    
def run_ingest() -> None:

    # Build chunks using the shared chunking pipeline.
    all_chunks = build_chunks()

    # Initialize the embedding model used to convert chunk texts into vectors.
    dense_embedding_service = EmbeddingService()

    # Initialize the sparse embedding model used to convert chunk texts into sparse vectors.
    sparse_embedding_service = SparseEmbeddingService()
    
    # Create enriched texts for embedding. Metadata is included only in the
    # embedded representation to improve retrieval, while original chunks are
    # still stored unchanged in the vector store.
    texts = [
        create_embedding_text(chunk)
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


if __name__ == "__main__":
    run_ingest()