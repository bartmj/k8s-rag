import re
from pathlib import Path


K8S_DOCS_PREFIX = "content/en/docs/"

# Very small chunks usually lack context, so they are merged.
MIN_CHUNK_WORDS = 120

# Maximum size of one chunk before it is split further.
MAX_CHUNK_WORDS = 700

# Shared words between neighbouring chunks after splitting large sections.
CHUNK_OVERLAP_WORDS = 80


def extract_title(markdown: str, source_file: str) -> str:
    """
    Extracts the document title from front matter, heading, or filename.
    """

    front_matter_match = re.match(
        r"^---\n(.*?)\n---",
        markdown,
        flags=re.DOTALL,
    )

    if front_matter_match:
        title_match = re.search(
            r"^title:\s*(.+)$",
            front_matter_match.group(1),
            flags=re.MULTILINE,
        )

        if title_match:
            return title_match.group(1).strip().strip('"')

    heading_match = re.search(r"^#\s+(.+)$", markdown, flags=re.MULTILINE)

    if heading_match:
        return heading_match.group(1).strip()

    return Path(source_file).stem.replace("-", " ").title()


def remove_front_matter(markdown: str) -> str:
    """
    Removes Hugo front matter from the beginning of a Markdown document.
    """

    return re.sub(
        r"^---\n.*?\n---\n?",
        "",
        markdown,
        flags=re.DOTALL,
    )


def build_k8s_url(source_file: str) -> str:
    """
    Builds a public Kubernetes documentation URL from a local source path.
    """

    normalized_path = source_file.replace("\\", "/")

    if K8S_DOCS_PREFIX in normalized_path:
        normalized_path = normalized_path.split(K8S_DOCS_PREFIX, 1)[1]

    normalized_path = normalized_path.replace("_index.md", "")
    normalized_path = normalized_path.replace("index.md", "")
    normalized_path = normalized_path.replace(".md", "/")

    return f"https://kubernetes.io/docs/{normalized_path}"


def extract_links(markdown: str) -> list[dict]:
    """
    Extracts Markdown links so they can be stored in metadata.

    Only anchor text is preserved in the chunk content because raw URLs
    usually add noise to embeddings.
    """

    links = []

    for match in re.finditer(r"\[([^\]]+)\]\(([^)]+)\)", markdown):
        text = match.group(1).strip()
        url = match.group(2).strip()

        links.append(
            {
                "text": text,
                "url": url,
                "type": "external" if url.startswith("http") else "internal",
            }
        )

    return links


def detect_code_language(file_path: str) -> str:
    """
    Detects code block language from file extension.
    """

    suffix = Path(file_path).suffix.lower()

    language_by_suffix = {
        ".yaml": "yaml",
        ".yml": "yaml",
        ".json": "json",
        ".sh": "shell",
        ".conf": "conf",
        ".txt": "text",
    }

    return language_by_suffix.get(suffix, "")


def expand_code_sample_shortcodes(
    markdown: str,
    source_file: str,
) -> str:
    """
    Replaces Kubernetes code_sample shortcodes with real example files.

    Kubernetes documentation usually stores large examples in
    content/en/examples, while Markdown documents reference them through
    Hugo shortcodes.
    """

    source_path = Path(source_file)
    normalized_source = source_file.replace("\\", "/")

    if "content/en/docs/" not in normalized_source:
        return markdown

    website_root = normalized_source.split("content/en/docs/", 1)[0]
    examples_root = Path(website_root) / "content/en/examples"

    pattern = r"\{\{[<%]\s*code_sample\s+file=\"([^\"]+)\"\s*[>%]\}\}"

    def replace_match(match: re.Match) -> str:
        sample_path = match.group(1)
        full_sample_path = examples_root / sample_path

        if not full_sample_path.exists():
            return f"\n\nCode sample: {sample_path}\n\n"

        language = detect_code_language(sample_path)

        try:
            code = full_sample_path.read_text(encoding="utf-8")
        except OSError:
            return f"\n\nCode sample: {sample_path}\n\n"

        return (
            f"\n\nCode sample: {sample_path}\n\n"
            f"```{language}\n"
            f"{code.strip()}\n"
            f"```\n\n"
        )

    return re.sub(pattern, replace_match, markdown)



def extract_code_samples(markdown: str) -> list[dict]:
    """
    Extracts Kubernetes Hugo code_sample shortcodes.

    The actual code can be loaded later from the referenced example path.
    """

    samples = []
    pattern = r"\{\{%?\s*code_sample\s+file=\"([^\"]+)\"\s*%?\}\}"

    for match in re.finditer(pattern, markdown):
        samples.append(
            {
                "path": match.group(1),
                "shortcode": match.group(0),
            }
        )

    return samples


def replace_code_sample_shortcodes(markdown: str) -> str:
    """
    Replaces Hugo code_sample shortcodes with readable placeholders.

    Keeping the referenced file path helps retrieval for queries about
    specific manifests, such as cronjob.yaml.
    """

    pattern = r"\{\{%?\s*code_sample\s+file=\"([^\"]+)\"\s*%?\}\}"

    return re.sub(
        pattern,
        r"\n\nCode sample: \1\n\n",
        markdown,
    )


def replace_links_with_anchor_text(markdown: str) -> str:
    """
    Replaces Markdown links with their anchor text.

    Raw URLs are removed because they add noise to embeddings.

    Example:
        [CronJob](https://kubernetes.io/docs/concepts/workloads/controllers/cron-jobs/)
        becomes:

        CronJob
    """

    pattern = r"\[([^\]]+)\]\([^)]+\)"

    return re.sub(
        pattern=pattern,
        repl=r"\1",
        string=markdown,
    )

def clean_markdown_for_chunking(
    markdown: str,
    source_file: str,
) -> str:
    markdown = remove_front_matter(markdown)
    markdown = remove_html_comments(markdown)
    markdown = expand_admonition_shortcodes(markdown)
    markdown = replace_glossary_tooltips(markdown)
    markdown = expand_code_sample_shortcodes(
        markdown=markdown,
        source_file=source_file,
    )
    markdown = replace_links_with_anchor_text(markdown)
    markdown = remove_remaining_hugo_shortcodes(markdown)

    return markdown.strip()

def remove_html_comments(markdown: str) -> str:
    return re.sub(
        r"<!--.*?-->",
        "",
        markdown,
        flags=re.DOTALL,
    )

def replace_glossary_tooltips(markdown: str) -> str:
    return re.sub(
        r'\{\{<\s*glossary_tooltip\s+text="([^"]+)".*?>\}\}',
        r"\1",
        markdown,
    )

def expand_admonition_shortcodes(markdown: str) -> str:
    shortcode_names = [
        "note",
        "warning",
        "caution",
        "important",
        "tip",
    ]

    for name in shortcode_names:
        pattern = (
            r"\{\{<\s*"
            + name
            + r"\s*>}}(.*?)\{\{<\s*/"
            + name
            + r"\s*>}}"
        )

        replacement = f"\n\n{name.upper()}:\n\\1\n\n"

        markdown = re.sub(
            pattern,
            replacement,
            markdown,
            flags=re.DOTALL,
        )

    return markdown

def remove_remaining_hugo_shortcodes(markdown: str) -> str:
    markdown = re.sub(
        r"\{\{<.*?>\}\}",
        "",
        markdown,
        flags=re.DOTALL,
    )

    markdown = re.sub(
        r"\{\{%.*?%\}\}",
        "",
        markdown,
        flags=re.DOTALL,
    )

    return markdown

def split_by_headings(markdown: str) -> list[dict]:
    """
    Splits Markdown into sections while preserving heading hierarchy.

    Each section stores a title path, for example:
        Workloads > CronJob > Example
    """

    lines = markdown.splitlines()

    sections = []
    current_lines = []
    current_path = []

    for line in lines:
        heading_match = re.match(r"^(#{1,6})\s+(.+)$", line)

        if heading_match:
            if current_lines:
                sections.append(
                    {
                        "title_path": " > ".join(current_path),
                        "text": "\n".join(current_lines).strip(),
                    }
                )

            level = len(heading_match.group(1))
            heading = heading_match.group(2).strip()

            current_path = current_path[: level - 1]
            current_path.append(heading)
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines:
        sections.append(
            {
                "title_path": " > ".join(current_path),
                "text": "\n".join(current_lines).strip(),
            }
        )

    return [section for section in sections if section["text"]]


def count_words(text: str) -> int:
    """
    Counts words using a simple whitespace-based approximation.
    """

    return len(text.split())


def merge_short_sections(sections: list[dict]) -> list[dict]:
    """
    Merges very small sections with neighbouring sections.

    Tiny chunks usually provide insufficient context and can reduce
    retrieval quality.
    """

    merged = []
    buffer = None

    for section in sections:
        if buffer is None:
            buffer = section
            continue

        buffer_words = count_words(buffer["text"])

        if buffer_words < MIN_CHUNK_WORDS:
            buffer = {
                "title_path": (
                    f"{buffer['title_path']} + {section['title_path']}"
                ),
                "text": f"{buffer['text']}\n\n{section['text']}",
            }
        else:
            merged.append(buffer)
            buffer = section

    if buffer is not None:
        merged.append(buffer)

    return merged


def split_large_section(section: dict) -> list[dict]:
    """
    Splits oversized sections into overlapping chunks.

    Overlap helps preserve context between neighbouring chunks.
    """

    words = section["text"].split()

    if len(words) <= MAX_CHUNK_WORDS:
        return [section]

    chunks = []
    start = 0

    while start < len(words):
        end = start + MAX_CHUNK_WORDS
        chunk_words = words[start:end]

        chunks.append(
            {
                "title_path": section["title_path"],
                "text": " ".join(chunk_words).strip(),
            }
        )

        if end >= len(words):
            break

        start += MAX_CHUNK_WORDS - CHUNK_OVERLAP_WORDS

    return chunks


def add_context_to_text(title: str, title_path: str, text: str) -> str:
    """
    Prepends document and section context to the chunk text.

    Heading context often improves retrieval because the chunk keeps
    information about where it appears in the documentation.
    """

    context_parts = [title]

    if title_path:
        context_parts.append(title_path)

    context = " > ".join(context_parts)

    return f"{context}\n\n{text}".strip()


def chunk_markdown(
    markdown: str,
    source_file: str,
) -> list[dict]:
    """
    Converts a Kubernetes Markdown document into RAG-ready chunks.

    Strategy:
    1. Clean Markdown and expand code sample shortcodes.
    2. Split by Markdown heading hierarchy.
    3. Merge tiny sections.
    4. Split oversized sections with overlap.
    5. Attach metadata and heading context.
    """

    title = extract_title(markdown, source_file)
    url = build_k8s_url(source_file)

    cleaned_markdown = clean_markdown_for_chunking(
        markdown=markdown,
        source_file=source_file,
    )

    if not cleaned_markdown:
        return []

    # Markdown structure is the primary chunking signal.
    sections = split_by_headings(cleaned_markdown)

    # Very short sections are merged to avoid low-information chunks.
    sections = merge_short_sections(sections)

    final_sections = []

    for section in sections:
        # Large sections are split only after structure-based chunking.
        final_sections.extend(split_large_section(section))

    chunks = []

    for index, section in enumerate(final_sections):
        # Some files, especially _index.md files, may not have a section
        # heading. In that case, use the document title as fallback.
        title_path = section["title_path"] or title

        chunk_text = add_context_to_text(
            title=title,
            title_path=title_path,
            text=section["text"],
        )

        # Extract links per chunk, not per document. This keeps payload
        # metadata relevant to the retrieved text.
        links = extract_links(section["text"])

        chunks.append(
            {
                "text": chunk_text,
                "source_file": source_file,
                "title": title,
                "title_path": title_path,
                "url": url,
                "links": links,
                "chunk_index": index,
                "word_count": count_words(chunk_text),
            }
        )

    return chunks