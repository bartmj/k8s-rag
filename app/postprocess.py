INTRO_PHRASES = (
    "this task shows",
    "this page provides",
    "this page explains",
    "this page describes",
)

TRANSITION_TITLES = {
    "before you begin",
}

TRANSITION_PHRASES = (
    "selected addons are described below",
    "understanding these variations",
)

UNINFORMATIVE_CHUNK_TITLES = {
    "what's next",
    "see also",
    "configuring garbage collection",
}

    
def discard_uninformative_chunks(
    chunks: list[dict],
) -> list[dict]:
    """Discard uninformative chunks."""
    return [
        chunk
        for chunk in chunks
        if chunk["title"].strip().lower() not in UNINFORMATIVE_CHUNK_TITLES
    ]
    

def should_discard_intro_chunk(
    chunk: dict,
    index: int,
) -> bool:
    """Return whether a chunk is an uninformative page introduction."""
    if index != 0:
        return False

    if chunk["heading_level"] != 1:
        return False

    if chunk["word_count"] >= 50:
        return False

    lines = chunk["text"].splitlines()

    body = "\n".join(lines[1:]).strip()

    if not body:
        return True

    # Keep introductions containing meaningful Markdown structures.
    if any(
        token in body
        for token in (
            "```",
            "- ",
            "* ",
            "|",
        )
    ):
        return False

    return body.lower().startswith(
        INTRO_PHRASES
    )


def discard_intro_chunks(
    chunks: list[dict],
) -> list[dict]:
    """Remove short, uninformative introduction chunks."""
    return [
        chunk
        for index, chunk in enumerate(chunks)
        if not should_discard_intro_chunk(
            chunk,
            index,
        )
    ]


def belongs_to_same_branch(
    chunk: dict,
    next_chunk: dict,
) -> bool:
    """Return whether two adjacent chunks belong to the same page."""
    return chunk.get("url") == next_chunk.get("url")


def is_short_parent_chunk(
    chunk: dict,
    next_chunk: dict,
) -> bool:
    """Return whether a short parent section should be merged with its first child."""
    if chunk["word_count"] >= 30:
        return False

    if next_chunk["heading_level"] != chunk["heading_level"] + 1:
        return False

    parent_path = chunk["title_path"]
    child_path = next_chunk["title_path"]

    return child_path.startswith(
        f"{parent_path} > "
    )


def is_transition_chunk(chunk: dict) -> bool:
    """Return whether a chunk mainly introduces the following section."""
    title = chunk["title"].strip().lower()
    text = chunk["text"].strip().lower()

    if chunk["word_count"] >= 50:
        return False

    if title in TRANSITION_TITLES:
        return True

    return any(
        phrase in text
        for phrase in TRANSITION_PHRASES
    )


def merge_transition_chunks(
    chunks: list[dict],
) -> list[dict]:
    """Merge short introductory chunks with the following related chunk."""
    merged_chunks: list[dict] = []
    index = 0

    while index < len(chunks):
        chunk = chunks[index]

        if index + 1 < len(chunks):
            next_chunk = chunks[index + 1]

            should_merge = (
                (
                    is_transition_chunk(chunk)
                    and belongs_to_same_branch(
                        chunk,
                        next_chunk,
                    )
                )
                or is_short_parent_chunk(
                    chunk,
                    next_chunk,
                )
            )

            if should_merge:
                combined_text = (
                    f"{chunk['text']}\n\n"
                    f"{next_chunk['text']}"
                )

                merged_chunks.append(
                    {
                        **next_chunk,
                        "text": combined_text,
                        "word_count": len(
                            combined_text.split()
                        ),
                    }
                )

                index += 2
                continue

        merged_chunks.append(chunk)
        index += 1

    return merged_chunks


def postprocess_chunks(
    chunks: list[dict],
) -> list[dict]:
    """Apply postprocessing rules to generated chunks."""
    chunks = discard_intro_chunks(chunks)
    chunks = discard_uninformative_chunks(chunks)
    chunks = merge_transition_chunks(chunks)

    return chunks