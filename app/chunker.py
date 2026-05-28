from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

def chunk_markdown(text: str, source_path: str) -> list[dict]:
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#","h1"),
            ("##","h2"),
            ("###","h3"),
        ]
    )

    header_chunks = header_splitter.split_text(text)

    text_spitter = RecursiveCharacterTextSplitter(
        chunk_size = 1200,
        chunk_overlap = 150
    )

    chunks = []
    
    for doc in header_chunks():
        # dzieli długi tekst na mniejsze chunki z overlapem
        # zachowując możliwie naturalne granice tekstu
        parts = text_spitter.split_text(doc.page_content)

        for i in range(10):
            print(parts[i])