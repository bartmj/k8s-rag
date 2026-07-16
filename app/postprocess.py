INTRO_PHRASES = (
    "this task shows",
    "this page provides",
    "this page explains",
    "this page describes",
)

UNINFORMATIVE_PHRASES = (
    "for general concepts",
)

UNINFORMATIVE_CHUNK_TITLES = {
    "what's next",
    "see also",
    "configuring garbage collection",
}

TRANSITION_TITLES = {
    "before you begin",
}

TRANSITION_PHRASES = (
    "selected addons are described below",
    "understanding these variations",
)
    

def is_uninformative_chunk(
    chunk: dict,
) -> bool:
    """Return whether a chunk contains no useful standalone information."""
    title = chunk["title"].strip().lower()

    if (
        title in UNINFORMATIVE_CHUNK_TITLES
        and chunk["word_count"] < 50
    ):
        return True

    if chunk["word_count"] >= 50:
        return False

    body = get_chunk_body(chunk).lower()

    return body.startswith(UNINFORMATIVE_PHRASES)


def get_chunk_body(chunk: dict) -> str:
    """Return chunk text without its Markdown heading."""
    lines = chunk["text"].splitlines()
    return "\n".join(lines[1:]).strip()


def discard_uninformative_chunks(
    chunks: list[dict],
) -> list[dict]:
    """Discard uninformative chunks."""
    return [
        chunk
        for chunk in chunks
        if not is_uninformative_chunk(chunk)
    ]


def should_discard_intro_chunk(
    chunk: dict,
    previous_chunk: dict | None,
) -> bool:
    """Return whether a chunk is an uninformative page introduction."""
    is_first_on_page = (
        previous_chunk is None
        or not belongs_to_same_page(previous_chunk, chunk)
    )

    if not is_first_on_page:
        return False

    if chunk["heading_level"] != 1:
        return False

    if chunk["word_count"] >= 50:
        return False

    body = get_chunk_body(chunk)

    if not body:
        return True

    if contains_meaningful_markdown(body):
        return False

    return body.lower().startswith(INTRO_PHRASES)


def contains_meaningful_markdown(body: str) -> bool:
    """Return whether body contains meaningful Markdown structures."""
    lines = body.splitlines()

    return any(
        line.startswith(("```", "- ", "* ", "|"))
        for line in lines
    )


def discard_intro_chunks(
    chunks: list[dict],
) -> list[dict]:
    """Remove short, uninformative introduction chunks."""
    result: list[dict] = []

    for index, chunk in enumerate(chunks):
        previous_chunk = (
            chunks[index - 1]
            if index > 0
            else None
        )

        if not should_discard_intro_chunk(
            chunk,
            previous_chunk,
        ):
            result.append(chunk)

    return result


def belongs_to_same_page(
    chunk: dict,
    next_chunk: dict,
) -> bool:
    """Return whether two adjacent chunks belong to the same page."""
    return chunk.get("url") == next_chunk.get("url")


def is_transition_chunk(chunk: dict) -> bool:
    """Return whether a chunk mainly introduces the following section."""
    title = chunk["title"].strip().lower()

    if chunk["word_count"] >= 50:
        return False

    if title in TRANSITION_TITLES:
        return True

    body = get_chunk_body(chunk).lower()

    return body.startswith(TRANSITION_PHRASES)


def merge_transition_chunks(
    chunks: list[dict],
) -> list[dict]:
    """Merge transition chunks with the following chunk on the same page."""
    merged_chunks: list[dict] = []
    pending_chunks: list[dict] = []

    for chunk in chunks:
        if is_transition_chunk(chunk):
            if (
                not pending_chunks
                or belongs_to_same_page(
                    pending_chunks[-1],
                    chunk,
                )
            ):
                pending_chunks.append(chunk)
                continue

        if (
            pending_chunks
            and belongs_to_same_page(
                pending_chunks[-1],
                chunk,
            )
        ):
            combined_text = "\n\n".join(
                pending["text"]
                for pending in pending_chunks
            )

            combined_text = (
                f"{combined_text}\n\n"
                f"{chunk['text']}"
            )

            chunk = {
                **chunk,
                "text": combined_text,
                "word_count": len(combined_text.split()),
            }

            pending_chunks.clear()

        elif pending_chunks:
            merged_chunks.extend(pending_chunks)
            pending_chunks.clear()

        merged_chunks.append(chunk)

    merged_chunks.extend(pending_chunks)

    return merged_chunks


def postprocess_chunks(
    chunks: list[dict],
) -> list[dict]:
    """Apply postprocessing rules to generated chunks."""
    chunks = discard_intro_chunks(chunks)
    chunks = discard_uninformative_chunks(chunks)
    chunks = merge_transition_chunks(chunks)

    return chunks