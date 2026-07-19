from app.build_chunks import build_chunks, save_chunks
from app.embeddings import EmbeddingService
from app.vector_store import VectorStore
from app.sparse_embeddings import SparseEmbeddingService
from app.config import settings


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
    """Build chunks, generate embeddings, and index them in the vector store."""
    # Build chunks using the shared chunking pipeline.
    chunks = build_chunks()

    # Save chunks as JSON for inspection, evaluation, and reproducibility.
    save_chunks(chunks)

    # Initialize embedding services.
    dense_embedding_service = EmbeddingService()
    sparse_embedding_service = SparseEmbeddingService()

    # Create enriched texts for embedding. Metadata is included only in the
    # embedded representation, while original chunks are stored unchanged.
    texts = [
        create_embedding_text(chunk)
        for chunk in chunks
    ]

    # Generate dense and sparse embeddings for each chunk.
    dense_vectors = dense_embedding_service.embed(texts)
    sparse_vectors = sparse_embedding_service.embed(texts)

    # Initialize the vector store client.
    store = VectorStore()

    # Recreate the collection so the index matches the current chunk set.
    store.recreate_collection(
        vector_size=len(dense_vectors[0]),
    )

    # Store chunks together with their dense and sparse embeddings.
    store.upsert_chunks(
        chunks=chunks,
        dense_vectors=dense_vectors,
        sparse_vectors=sparse_vectors,
    )

    print(f"Saved {len(chunks)} chunks to {settings.chunks_dir}")
    print(f"Indexed {len(chunks)} chunks")


if __name__ == "__main__":
    run_ingest()