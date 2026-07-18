INTRO_PHRASES = (
    "this task shows",
    "this page provides",
    "this page explains",
    "this page describes",
)

UNINFORMATIVE_PHRASES = (
    "for general concepts",
)

ALWAYS_UNINFORMATIVE_CHUNK_TITLES = {
    "what's next",
    "see also",
}

SHORT_UNINFORMATIVE_CHUNK_TITLES = {
    "configuring garbage collection",
    "addons",
}

TRANSITION_TITLES = {
    "before you begin",
}

TRANSITION_PHRASES = (
    "understanding these variations",
)

REFERENCE_ONLY_PHRASES = (
    "see ",
    "read ",
    "you can learn how",
    "refer to ",
)


SECTION_WRAPPER_MAX_BODY_WORDS = 30


# def discard_section_wrapper_chunks(
#     chunks: list[dict],
# ) -> list[dict]:
#     """Discard short parent chunks that only introduce child sections."""
#     filtered_chunks: list[dict] = []

#     for index, chunk in enumerate(chunks):
#         next_chunk = (
#             chunks[index + 1]
#             if index + 1 < len(chunks)
#             else None
#         )

#         if is_section_wrapper(chunk, next_chunk):
#             continue

#         filtered_chunks.append(chunk)

#     return filtered_chunks


# def is_section_wrapper(
#     chunk: dict,
#     next_chunk: dict | None,
# ) -> bool:
#     """Return whether a chunk only introduces its child sections."""
#     if next_chunk is None:
#         return False

#     if not belong_to_same_page(chunk, next_chunk):
#         return False

#     if next_chunk["heading_level"] <= chunk["heading_level"]:
#         return False

#     current_path = chunk["title_path"].strip()
#     next_path = next_chunk["title_path"].strip()

#     if not next_path.startswith(f"{current_path} >"):
#         return False

#     body = get_chunk_body(chunk).strip()

#     if not body:
#         return False  # heading-only obsługujesz osobno

#     body_word_count = len(body.split())

#     return body_word_count <= SECTION_WRAPPER_MAX_BODY_WORDS


def discard_heading_only_chunks(
    chunks: list[dict],
) -> list[dict]:
    """Discard chunks that contain only a Markdown heading."""
    return [
        chunk
        for chunk in chunks
        if get_chunk_body(chunk).strip()
    ]


def is_uninformative_chunk(chunk: dict) -> bool:
    """Return whether a chunk contains no useful standalone information."""
    title = chunk["title"].strip().lower()

    if title in ALWAYS_UNINFORMATIVE_CHUNK_TITLES:
        return True

    if (
        title in SHORT_UNINFORMATIVE_CHUNK_TITLES
        and chunk["word_count"] < 50
    ):
        return True

    if chunk["word_count"] >= 50:
        return False

    body = get_chunk_body(chunk).strip().lower()

    return (
        body.startswith(UNINFORMATIVE_PHRASES)
        or body.startswith(REFERENCE_ONLY_PHRASES)
    )


def discard_uninformative_chunks(
    chunks: list[dict],
) -> list[dict]:
    """Discard uninformative chunks."""
    return [
        chunk
        for chunk in chunks
        if not is_uninformative_chunk(chunk)
    ]


def get_chunk_body(chunk: dict) -> str:
    """Return chunk text without its Markdown heading."""
    lines = chunk["text"].splitlines()
    return "\n".join(lines[1:]).strip()


def should_discard_intro_chunk(
    chunk: dict,
    previous_chunk: dict | None,
) -> bool:
    """Return whether a chunk is an uninformative page introduction."""
    is_first_on_page = (
        previous_chunk is None
        or not belong_to_same_page(previous_chunk, chunk)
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
    return any(
        line.lstrip().startswith(("```", "- ", "* ", "|"))
        for line in body.splitlines()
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


def belong_to_same_page(
    chunk: dict,
    next_chunk: dict,
) -> bool:
    """Return whether two adjacent chunks belong to the same page."""
    return chunk["url"] == next_chunk["url"]


def is_transition_chunk(chunk: dict) -> bool:
    """Return whether a chunk mainly introduces the following section."""
    title = chunk["title"].strip().lower()

    if chunk["word_count"] >= 50:
        return False

    if title in TRANSITION_TITLES:
        return True

    body = get_chunk_body(chunk).lower()

    return any(
        phrase in body
        for phrase in TRANSITION_PHRASES
    )


def merge_transition_chunks(
    chunks: list[dict],
) -> list[dict]:
    """Merge transition chunks with the following chunk on the same page."""
    merged_chunks: list[dict] = []
    pending_chunks: list[dict] = []

    for chunk in chunks:
        if pending_chunks and not belong_to_same_page(
            pending_chunks[-1],
            chunk,
        ):
            merged_chunks.extend(pending_chunks)
            pending_chunks.clear()

        if is_transition_chunk(chunk):
            pending_chunks.append(chunk)
            continue

        if pending_chunks:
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

        merged_chunks.append(chunk)

    merged_chunks.extend(pending_chunks)

    return merged_chunks


def postprocess_chunks(
    chunks: list[dict],
) -> list[dict]:
    """Apply postprocessing rules to generated chunks."""
    """Apply postprocessing rules to generated chunks."""
    chunks = discard_intro_chunks(chunks)
    chunks = merge_transition_chunks(chunks)
    chunks = discard_heading_only_chunks(chunks)
    chunks = discard_uninformative_chunks(chunks)
    # chunks = discard_section_wrapper_chunks(chunks)

    return chunks