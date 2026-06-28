from app.chunker import chunk_markdown
from app.cleaner import clean_markdown
from app.embeddings import EmbeddingModel
from app.loaders import load_markdown_files
from app.vector_store import VectorStore


RAW_DOCS_DIR = "data/kubernetes-website/content/en/docs"


def is_low_value_chunk(chunk: dict) -> bool:
    return (
        chunk["source_file"].endswith("_index.md")
        and chunk["word_count"] < 50
        and not chunk["links"]
    )


def run_ingest():
    # Load all raw Markdown documents from the configured documentation
    # directory. Each document should contain its text and source path.
    docs = sorted(
        load_markdown_files(RAW_DOCS_DIR),
        key=lambda doc: doc["path"],
    )

    # Collect chunks from all documents before embedding them.
    # This allows us to assign globally unique chunk IDs.
    all_chunks = []

    for doc in docs:
        # Normalize the Markdown before chunking so the chunker receives
        # cleaner and more consistent input.
        cleaned = clean_markdown(doc["text"])

        # Split one cleaned document into smaller semantic chunks.
        # The document path is kept as metadata for tracing chunks back
        # to their original source file.
        chunks = chunk_markdown(
            cleaned,
            doc["path"],
        )

        all_chunks.extend(chunks)

    # Assign a globally unique ID to every chunk.
    # This ID can later be used in Qdrant payloads and evaluation datasets
    # as a stable reference to retrieved chunks.
    for chunk_id, chunk in enumerate(all_chunks):
        chunk["chunk_id"] = chunk_id

    # Initialize the embedding model used to convert chunk texts into vectors.
    embedding_model = EmbeddingModel()

    # Extract only the text field because embeddings should be generated
    # from chunk content, not from metadata.
    texts = [
        chunk["text"]
        for chunk in all_chunks
    ]

    # Generate one vector embedding for each chunk text.
    vectors = embedding_model.embed(texts)

    # Initialize the vector store client.
    store = VectorStore()

    # Recreate the collection before inserting new vectors.
    # This removes old data and ensures the index matches the current chunks.
    store.recreate_collection(
        vector_size=len(vectors[0]),
    )

    # Store chunks together with their corresponding vector embeddings.
    # Metadata such as source file, title path, URL, and chunk ID should be
    # saved in the vector store payload.
    store.upsert_chunks(
        all_chunks,
        vectors,
    )

    print(
        f"Indexed {len(all_chunks)} chunks"
    )
    
if __name__ == "__main__":
    run_ingest()