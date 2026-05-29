from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from app.loaders import load_markdown_files
from app.cleaner import clean_markdown


docs = load_markdown_files("data/raw")
cleaned = clean_markdown(docs[0]["text"])


# dzieli długi text na docelowe chunks, przyjmuje text oraz source path
def chunk_markdown(text: str, source_path: str) -> list[dict]:
    # deklaracja obiektu z biblioteki langchain służącego do dzielenia po nagłówkach
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#","h1"),
            ("##","h2"),
            ("###","h3"),
        ]
    )
    # dzieli text po nagłówkach
    header_chunks = header_splitter.split_text(text)
    # deklaracja obiektu służącego do dzielenia rekursywnego
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1200,
        chunk_overlap = 150
    )

    chunks = []

    for doc in header_chunks:
        # dzieli długi tekst na mniejsze chunki z overlapem
        # zachowując możliwie naturalne granice tekstu
        parts = text_splitter.split_text(doc.page_content)
        # dołącza do chunks kawałki podzielone splitterem 
        # wraz z metadanymi source path oraz tymi z naglówków
        for part in parts:
            chunks.append({
                "text": part,
                "metadata": {
                    "source_path": source_path,
                    **doc.metadata,
                }
            })

    return chunks