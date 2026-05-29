from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)


# dzieli markdown na chunki z metadanymi
def chunk_markdown(text: str, source_path: str) -> list[dict]:
    # dzieli tekst po nagłówkach markdown
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
        ],
    )

    header_chunks = header_splitter.split_text(text)

    # dzieli dłuższe sekcje na mniejsze chunki z overlapem
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )

    chunks = []

    for doc in header_chunks:
        parts = text_splitter.split_text(doc.page_content)

        for part in parts:
            chunks.append(
                {
                    "text": part,
                    "metadata": {
                        "source_path": source_path,
                        **doc.metadata,
                    },
                }
            )

    return chunks