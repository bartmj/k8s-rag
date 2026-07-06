import re
from pathlib import Path
from markdown_it import MarkdownIt


K8S_DOCS_PREFIX = "content/en/docs/"

MIN_CHUNK_WORDS = 120
MAX_CHUNK_WORDS = 400
CHUNK_OVERLAP_WORDS = 60


def remove_inline_markdown_formatting(text: str) -> str:
    """
    Removes inline Markdown formatting while preserving the rendered text.

    The Markdown parser converts the input into inline tokens, allowing
    formatting markers (such as emphasis) to be removed without affecting
    plain text, inline code, or other Markdown constructs.
    """

    md = MarkdownIt("commonmark")
    tokens = md.parseInline(text, env={})

    # If no inline tokens were produced, return the original text unchanged.
    if not tokens or not tokens[0].children:
        return text

    output: list[str] = []

    for token in tokens[0].children:
        # Plain text and inline code contain meaningful content that should
        # remain unchanged in the cleaned output.
        #
        # Examples:
        #   text        -> "Pods are "
        #   code_inline -> "kubectl get pods"
        if token.type in {"text", "code_inline"}:
            output.append(token.content)

        # Preserve line breaks produced by the Markdown parser.
        #
        # softbreak: newline in the source.
        # hardbreak: explicit Markdown line break (two trailing spaces).
        elif token.type in {"softbreak", "hardbreak"}:
            output.append("\n")

        # Discard emphasis markers while preserving the enclosed text.
        #
        # Example:
        #   em_open
        #   text("Pods")
        #   em_close
        #
        # becomes:
        #   Pods
        elif token.type in {
            "em_open",
            "em_close",
            "strong_open",
            "strong_close",
        }:
            continue

        # Ignore link markers because the link text is emitted separately
        # as text tokens. For example:
        #
        #   link_open
        #   text("Pods")
        #   link_close
        #
        # becomes:
        #   Pods
        elif token.type in {"link_open", "link_close"}:
            continue

        # Preserve the textual content of any remaining inline elements,
        # such as image alt text or inline HTML.
        else:
            output.append(token.content)

    return "".join(output)


def count_words(text: str) -> int:
    """Return the number of whitespace-separated words in the text."""
    return len(text.split())


def slugify_heading(heading: str) -> str:
    """
    Convert a Markdown heading into a URL-friendly slug.

    The transformation follows the Kubernetes documentation anchor format by:
    - converting text to lowercase,
    - removing inline code markers,
    - removing punctuation,
    - replacing whitespace with hyphens,
    - collapsing consecutive hyphens.
    """
    heading = heading.strip().lower()

    # Remove inline code markers while preserving their content.
    heading = re.sub(r"`([^`]+)`", r"\1", heading)

    # Remove punctuation except whitespace and hyphens.
    heading = re.sub(r"[^\w\s-]", "", heading)

    # Replace whitespace with hyphens.
    heading = re.sub(r"\s+", "-", heading)

    # Collapse consecutive hyphens.
    heading = re.sub(r"-+", "-", heading)

    return heading.strip("-")


def extract_title(markdown: str, source_file: str) -> str:
    """
    Extract the document title from Markdown.

    The title is determined using the following priority:
    1. The ``title`` field from the front matter.
    2. The first level-1 Markdown heading.
    3. The source filename converted into title case.
    """
    # Look for YAML front matter at the beginning of the document.
    front_matter_match = re.match(
        r"^---\n(.*?)\n---",
        markdown,
        flags=re.DOTALL,
    )

    if front_matter_match:
        # Extract the title field from the front matter.
        title_match = re.search(
            r"^title:\s*(.+)$",
            front_matter_match.group(1),
            flags=re.MULTILINE,
        )

        if title_match:
            return title_match.group(1).strip().strip('"')

    # Fall back to the first level-1 heading.
    heading_match = re.search(
        r"^#\s+(.+)$",
        markdown,
        flags=re.MULTILINE,
    )

    if heading_match:
        return heading_match.group(1).strip()

    # Use the filename if no title could be extracted.
    return Path(source_file).stem.replace("-", " ").title()


def remove_front_matter(markdown: str) -> str:
    # Remove YAML front matter from the beginning of the Markdown document.
    return re.sub(
        r"^---\n.*?\n---\n?",
        "",
        markdown,
        flags=re.DOTALL,
    )


def extract_heading_anchor(heading: str) -> tuple[str, str]:
    """Return a clean heading title and its anchor."""
    anchor_match = re.search(r"\s*\{#([^}]+)\}\s*$", heading)

    if anchor_match:
        anchor = anchor_match.group(1)
        clean_heading = heading[: anchor_match.start()].strip()
        return clean_heading, anchor

    clean_heading = heading.strip()
    return clean_heading, slugify_heading(clean_heading)


def build_k8s_url(source_file: str) -> str:
    """
    Build the public Kubernetes documentation URL for a source Markdown file.

    The returned URL points to the corresponding documentation page by
    removing the local documentation prefix and converting the Markdown file
    path into the URL format used on kubernetes.io.
    """
    # Normalize path separators to ensure consistent processing across
    # operating systems.
    normalized_path = Path(source_file).as_posix()

    # Remove the local documentation root so that only the path relative to
    # the Kubernetes documentation remains.
    if K8S_DOCS_PREFIX in normalized_path:
        normalized_path = normalized_path.split(K8S_DOCS_PREFIX, 1)[1]

    # Convert special index pages and Markdown filenames into documentation
    # URL paths.
    normalized_path = normalized_path.replace("_index.md", "")
    normalized_path = normalized_path.replace("index.md", "")
    normalized_path = normalized_path.replace(".md", "/")

    return f"https://kubernetes.io/docs/{normalized_path}"


def build_section_url(base_url: str, anchor: str) -> str:
    """Build a URL pointing to a specific section of a document."""
    if not anchor:
        return base_url

    return f"{base_url}#{anchor}"


def extract_links(markdown: str) -> list[dict]:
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
    Replace Hugo code sample shortcodes with the referenced code blocks.

    Each ``code_sample`` shortcode is replaced with the contents of the
    referenced file from the Kubernetes ``content/en/examples`` directory.
    If the referenced file cannot be found or read, only the file name is
    inserted as a placeholder.
    """
    normalized_path = Path(source_file).as_posix()

    # Skip files that are not part of the Kubernetes documentation tree.
    if "content/en/docs/" not in normalized_path:
        return markdown

    # Determine the root directory containing Kubernetes example files.
    website_root = normalized_path.split("content/en/docs/", 1)[0]
    examples_root = Path(website_root) / "content/en/examples"

    # Match Hugo code sample shortcodes, for example:
    #
    #   {{< code_sample file="application/deployment.yaml" >}}
    #   {{% code_sample file="application/deployment.yaml" %}}
    #
    pattern = r'\{\{[<%]\s*code_sample\s+file="([^"]+)"\s*[>%]\}\}'

    def replace_match(match: re.Match) -> str:
        """Replace a single shortcode with the referenced code sample."""
        sample_path = match.group(1)
        full_sample_path = examples_root / sample_path

        # If the referenced example does not exist, preserve the filename so
        # the missing reference remains visible in the processed document.
        if not full_sample_path.exists():
            return f"\n\nCode sample: {sample_path}\n\n"

        language = detect_code_language(sample_path)

        # Read the referenced code sample. If reading fails, fall back to the
        # placeholder instead of interrupting chunk generation.
        try:
            code = full_sample_path.read_text(encoding="utf-8")
        except OSError:
            return f"\n\nCode sample: {sample_path}\n\n"

        # Insert the example as a fenced Markdown code block.
        return (
            f"\n\nCode sample: {sample_path}\n\n"
            f"```{language}\n"
            f"{code.strip()}\n"
            f"```\n\n"
        )

    return re.sub(pattern, replace_match, markdown)


def replace_links_with_anchor_text(markdown: str) -> str:
    return re.sub(
        pattern=r"\[([^\]]+)\]\([^)]+\)",
        repl=r"\1",
        string=markdown,
    )


def remove_html_comments(markdown: str) -> str:
    # Remove HTML comments from the Markdown content.
    return re.sub(
        r"<!--.*?-->",
        "",
        markdown,
        flags=re.DOTALL,
    )


def replace_glossary_tooltips(markdown: str) -> str:
    """
    Replace Hugo glossary tooltip shortcodes with their visible text.

    For example:

        {{< glossary_tooltip text="Pod" term_id="pod" >}}

    becomes:

        Pod
    """
    return re.sub(
        r'\{\{<\s*glossary_tooltip\s+text="([^"]+)".*?>\}\}',
        r"\1",
        markdown,
    )


def expand_admonition_shortcodes(markdown: str) -> str:
    """
    Converts Kubernetes documentation admonition shortcodes into plain text.

    Kubernetes Markdown files use Hugo shortcodes for callout blocks such as
    notes, warnings, cautions, important messages, and tips. These shortcodes
    are not useful for embeddings, but the content inside them often contains
    important information. This function removes the shortcode syntax and
    keeps the callout content with a readable label.
    """

    # These are the Hugo admonition shortcodes commonly used in Kubernetes
    # documentation.
    shortcode_names = [
        "note",
        "warning",
        "caution",
        "important",
        "tip",
    ]

    for name in shortcode_names:
        # Match an opening shortcode, its content, and the matching closing
        # shortcode. The content is captured so it can be preserved.
        #
        # Example:
        #   {{< warning >}}
        #   Do not delete this Pod.
        #   {{< /warning >}}
        pattern = (
            r"\{\{<\s*"
            + name
            + r"\s*>}}(.*?)\{\{<\s*/"
            + name
            + r"\s*>}}"
        )

        # Replace the shortcode block with plain text. The uppercase label
        # preserves the warning/note/tip meaning for retrieval and answer
        # generation.
        #
        # Example output:
        #   WARNING:
        #   Do not delete this Pod.
        replacement = f"\n\n{name.upper()}:\n\\1\n\n"

        # DOTALL allows the captured content to span multiple lines, which is
        # common for documentation callout blocks.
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

    markdown = remove_remaining_hugo_shortcodes(markdown)
    markdown = remove_inline_markdown_formatting(markdown)

    return markdown.strip()


def split_by_headings(markdown: str) -> list[dict]:
    """Split Markdown text into sections based on heading hierarchy."""
    lines = markdown.splitlines()

    sections = []
    current_lines = []
    current_path = []
    current_anchor = ""

    for line in lines:
        heading_match = re.match(r"^(#{1,6})\s+(.+)$", line)

        if heading_match:
            if current_lines:
                sections.append(
                    {
                        "title_path": " > ".join(current_path),
                        "title_paths": [" > ".join(current_path)] if current_path else [],
                        "anchor": current_anchor,
                        "text": "\n".join(current_lines).strip(),
                    }
                )

            level = len(heading_match.group(1))
            raw_heading = heading_match.group(2).strip()

            heading, anchor = extract_heading_anchor(raw_heading)

            current_path = current_path[: level - 2]
            current_path.append(heading)
            current_anchor = anchor

            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines:
        sections.append(
            {
                "title_path": " > ".join(current_path),
                "title_paths": [" > ".join(current_path)] if current_path else [],
                "anchor": current_anchor,
                "text": "\n".join(current_lines).strip(),
            }
        )

    return [section for section in sections if section["text"]]


def merge_short_sections(sections: list[dict]) -> list[dict]:
    merged = []
    buffer = None

    for section in sections:
        if buffer is None:
            buffer = section
            continue

        if count_words(buffer["text"]) < MIN_CHUNK_WORDS:
            title_paths = list(
                dict.fromkeys(
                    buffer.get("title_paths", [buffer["title_path"]])
                    + section.get("title_paths", [section["title_path"]])
                )
            )

            buffer = {
                "title_path": title_paths[-1],
                "title_paths": title_paths,
                "text": f"{buffer['text']}\n\n{section['text']}",
            }
        else:
            merged.append(buffer)
            buffer = section

    if buffer is not None:
        merged.append(buffer)

    return merged


def split_markdown_blocks(text: str) -> list[str]:
    blocks = []
    current_block = []
    in_code_block = False

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code_block = not in_code_block

        if not line.strip() and not in_code_block:
            if current_block:
                blocks.append("\n".join(current_block).strip())
                current_block = []
            continue

        current_block.append(line)

    if current_block:
        blocks.append("\n".join(current_block).strip())

    return blocks


def split_large_section(section: dict) -> list[dict]:
    """Split a large section without leaving chunks below MIN_CHUNK_WORDS."""
    blocks = split_markdown_blocks(section["text"])

    chunks = []
    current_blocks = []
    current_word_count = 0

    for block in blocks:
        block_word_count = count_words(block)

        # Save the current chunk only if adding the next block would exceed
        # the maximum size and the current chunk is already large enough.
        if (
            current_blocks
            and current_word_count >= MIN_CHUNK_WORDS
            and current_word_count + block_word_count > MAX_CHUNK_WORDS
        ):
            chunk_text = "\n\n".join(current_blocks).strip()
            chunks.append(
                {
                    "title_path": section["title_path"],
                    "title_paths": section.get(
                        "title_paths",
                        [section["title_path"]],
                    ),
                    "text": chunk_text,
                }
            )

            # Start a new chunk after saving the completed one.
            current_blocks = []
            current_word_count = 0

        current_blocks.append(block)
        current_word_count += block_word_count

    # If the final chunk is too small, merge it with the previous chunk.
    if current_blocks:
        chunk_text = "\n\n".join(current_blocks).strip()

        if chunks and current_word_count < MIN_CHUNK_WORDS:
            chunks[-1]["text"] = (
                chunks[-1]["text"].rstrip() + "\n\n" + chunk_text
            )
        else:
            chunks.append(
                {
                    "title_path": section["title_path"],
                    "title_paths": section.get(
                        "title_paths",
                        [section["title_path"]],
                    ),
                    "text": chunk_text,
                }
            )

    return chunks


def build_full_title_path(title: str, title_path: str) -> str:
    if not title_path:
        return title

    if title_path == title or title_path.startswith(f"{title} >"):
        return title_path

    return f"{title} > {title_path}"


def prepend_title_to_title_path(title: str, title_path: str) -> str:
    if not title_path:
        return title

    parts = [
        part.strip()
        for part in title_path.split(">")
        if part.strip()
    ]

    if not parts:
        return title

    if parts[0] == title:
        return " > ".join(parts)

    return " > ".join([title, *parts])


def build_full_title_paths(title: str, title_paths: list[str]) -> list[str]:
    return [
        build_full_title_path(title=title, title_path=title_path)
        for title_path in title_paths
        if title_path
    ]


def remove_duplicate_heading(text: str, title_path: str) -> str:
    last_heading = title_path.split(">")[-1].strip()

    lines = text.splitlines()

    while lines and not lines[0].strip():
        lines.pop(0)

    if not lines:
        return ""

    first_line = lines[0].strip()

    heading_pattern = rf"^#{{1,6}}\s+{re.escape(last_heading)}\s*$"

    if re.match(heading_pattern, first_line):
        lines.pop(0)

    return "\n".join(lines).strip()


def extract_code_sample_files(markdown: str) -> list[str]:
    # Extract Hugo code_sample shortcode file paths.
    return re.findall(
        r'{{%?\s*code_sample\s+file="([^"]+)"\s*%?}}',
        markdown,
    )


def load_code_sample(code_sample_file: str) -> str:
    # Kubernetes code samples are stored in content/en/examples.
    path = Path("data/kubernetes-website/content/en/examples") / code_sample_file

    if not path.exists():
        return ""

    return path.read_text(encoding="utf-8").strip()


def format_code_sample_chunk(
    title: str,
    title_path: str,
    code_sample_file: str,
    code_sample_text: str,
) -> str:
    # Add document and section context so the code sample is easier to
    # retrieve semantically.
    return (
        f"Title: {title}\n"
        f"Section: {title_path}\n"
        f"Code sample: {code_sample_file}\n\n"
        f"```yaml\n{code_sample_text}\n```"
    )


def chunk_markdown(
    markdown: str,
    source_file: str,
) -> list[dict]:
    """Split a Markdown document into searchable chunks with metadata."""
    title = extract_title(markdown, source_file)
    base_url = build_k8s_url(source_file)

    # Extract code sample references before cleaning, because cleaning may
    # replace Hugo shortcodes with plain text markers.
    code_sample_files = extract_code_sample_files(markdown)

    cleaned_markdown = clean_markdown_for_chunking(
        markdown=markdown,
        source_file=source_file,
    )

    if not cleaned_markdown:
        return []

    # Split the document into sections based on Markdown headings.
    sections = split_by_headings(cleaned_markdown)

    # Merge very short sections so they contain enough context for retrieval.
    sections = merge_short_sections(sections)

    final_sections = []

    # Split very large sections to keep chunks within the configured size.
    for section in sections:
        final_sections.extend(split_large_section(section))

    chunks = []

    for section in final_sections:
        title_path = prepend_title_to_title_path(
            title=title,
            title_path=section["title_path"],
        )

        # Keep original Markdown links as metadata.
        links = extract_links(section["text"])

        # Replace Markdown links in the chunk text with visible anchor text.
        section_text = replace_links_with_anchor_text(section["text"])

        # Use the section anchor only to build the final URL. The anchor does
        # not need to be stored separately in the chunk metadata.
        anchor = section.get("anchor", "")

        chunks.append(
            {
                "text": section_text,
                "source_file": source_file,
                "title": title,
                "title_path": title_path,
                "url": build_section_url(base_url, anchor),
                "links": links,
                "chunk_type": "text",
                "chunk_index": len(chunks),
                "word_count": count_words(section_text),
            }
        )

    for code_sample_file in code_sample_files:
        code_sample_text = load_code_sample(code_sample_file)

        if not code_sample_text:
            continue

        code_sample_title_path = f"{title} > Code sample: {code_sample_file}"

        code_sample_chunk_text = format_code_sample_chunk(
            title=title,
            title_path=code_sample_title_path,
            code_sample_file=code_sample_file,
            code_sample_text=code_sample_text,
        )

        chunks.append(
            {
                "text": code_sample_chunk_text,
                "source_file": source_file,
                "title": title,
                "title_path": code_sample_title_path,
                "url": base_url,
                "links": [],
                "chunk_type": "code_sample",
                "code_sample_file": code_sample_file,
                "chunk_index": len(chunks),
                "word_count": count_words(code_sample_chunk_text),
            }
        )

    return chunks