import re
from pathlib import Path
from urllib.parse import urljoin
from pprint import pprint
import logging

from markdown_it import MarkdownIt

from app.config import settings

from bs4 import BeautifulSoup, Tag


MIN_CHUNK_WORDS = 120
MAX_CHUNK_WORDS = 400
CHUNK_OVERLAP_WORDS = 60


logger = logging.getLogger(__name__)


MD = MarkdownIt("commonmark")


TRANSITION_PATTERNS = (
    r"\bthis guide demonstrates\b",
    r"\bthis page shows\b",
    r"\bthis task shows\b",
    r"\bthe following examples?\b",
)


INTRO_PHRASES = (
    "This page provides",
    "This page explains",
    "This page describes",
)


def print_short_chunks(
    chunks: list[dict],
    max_words: int = 30,
    limit: int = 50,
) -> None:
    """Print chunks containing at most ``max_words`` words."""

    short_chunks = sorted(
        (
            (chunk_index, chunk)
            for chunk_index, chunk in enumerate(chunks)
            if len(chunk["text"].split()) <= max_words
        ),
        key=lambda item: len(item[1]["text"].split()),
    )

    for index, (chunk_index, chunk) in enumerate(
        short_chunks[:limit],
        start=1,
    ):
        print("\n" + "-" * 80)
        print(f"Short chunk #{index} (original index: {chunk_index})")
        print(f"Words      : {len(chunk['text'].split())}")
        print(f"Title path : {chunk['title_path']}")
        print(f"Source     : {chunk['source_file']}")
        print(f"URL        : {chunk['url']}")
        print("\nText:")
        print(chunk["text"])


def expand_include_shortcodes(
    markdown: str,
    includes_dir: Path,
) -> str:
    """Replace Kubernetes include shortcodes with included file content."""

    def replace_include(match: re.Match[str]) -> str:
        filename = match.group(1)
        include_path = includes_dir / filename

        if not include_path.is_file():
            logger.warning(
                "Include file not found: %s",
                include_path,
            )
            return match.group(0)

        try:
            content = include_path.read_text(
                encoding="utf-8",
            ).strip()
        except OSError as error:
            logger.warning(
                "Could not read include file %s: %s",
                include_path,
                error,
            )
            return match.group(0)

        if not content:
            logger.warning(
                "Include file is empty: %s",
                include_path,
            )
            return match.group(0)

        return content

    pattern = re.compile(
        r'\{\{[<%]\s*include\s+"([^"]+)"\s*[>%]\}\}'
    )

    return pattern.sub(
        replace_include,
        markdown,
    )


def should_discard_intro_chunk(chunk: dict) -> bool:
    """Return whether a chunk is an uninformative document introduction."""
    if chunk["chunk_index"] != 0:
        return False

    if chunk["word_count"] >= 40:
        return False

    text = chunk["text"].strip()

    # Keep introductions containing meaningful Markdown structures.
    if any(token in text for token in ("#", "* ", "- ", "```")):
        return False
    
    return text.startswith(INTRO_PHRASES)


def merge_small_chunks(chunks: list[dict]) -> list[dict]:
    """Merge eligible small chunks with following chunks."""
    if not chunks:
        return []

    merged_chunks = []
    current_chunk = chunks[0]

    for next_chunk in chunks[1:]:
        if should_merge_small_chunk(current_chunk, next_chunk):
            current_chunk = {
                **next_chunk,
                "text": (
                    f"{current_chunk['text'].rstrip()}\n\n"
                    f"{next_chunk['text'].lstrip()}"
                ),
                "word_count": (
                    current_chunk["word_count"]
                    + next_chunk["word_count"]
                ),
            }
            continue

        merged_chunks.append(current_chunk)
        current_chunk = next_chunk

    merged_chunks.append(current_chunk)

    return merged_chunks


def is_prerequisites_chunk(chunk: dict) -> bool:
    """Return whether the chunk contains a Prerequisites section."""
    title_path = chunk.get("title_path", "").lower()
    text = chunk.get("text", "").lower()

    return (
        title_path.endswith("> prerequisites")
        or "## prerequisites" in text
    )


def should_merge_small_chunk(
    chunk: dict,
    next_chunk: dict,
) -> bool:
    """Return whether a small chunk should be merged with the next chunk."""
    text = chunk["text"].strip()
    word_count = chunk["word_count"]

    if chunk["source_file"] != next_chunk["source_file"]:
        return False

    # if is_prerequisites_chunk(chunk):
    #     print("\nPREREQUISITES DEBUG")
    #     print("Current:", chunk["title_path"])
    #     print("Next:", next_chunk["title_path"])
    #     print("Same source:", chunk["source_file"] == next_chunk["source_file"])
    #     print("Word count:", chunk["word_count"])

    if is_prerequisites_chunk(chunk):
        return word_count < 60

    if not next_chunk["title_path"].startswith(chunk["title_path"]):
        return False

    if any(token in text for token in ("```", "|", "- ", "* ")):
        return False

    if is_transition_chunk(chunk):
        return word_count < 50

    if text.startswith("#"):
        return word_count < 20

    return False


def remove_heading_only_chunks(
    chunks: list[dict],
) -> list[dict]:
    """Remove chunks containing only Markdown headings."""
    return [
        chunk
        for chunk in chunks
        if not is_heading_only_chunk(chunk)
    ]


def is_heading_only_chunk(chunk: dict) -> bool:
    """Return True if the chunk contains only Markdown headings."""
    text = chunk.get("text", "").strip()

    if not text:
        return True

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    return bool(lines) and all(
        re.fullmatch(r"#{1,6}\s+.+", line)
        for line in lines
    )


def postprocess_chunks(chunks: list[dict]) -> list[dict]:
    """Clean, merge, and reindex generated chunks."""
    chunks = [
        chunk
        for chunk in chunks
        if not should_discard_intro_chunk(chunk)
    ]

    chunks = remove_heading_only_chunks(chunks)
    chunks = merge_small_chunks(chunks)
    chunks = reindex_chunks(chunks)

    if settings.debug_short_chunks:
        print_short_chunks(chunks)

    return chunks


def is_transition_chunk(chunk: dict) -> bool:
    """Return whether a chunk only introduces the following content."""
    if chunk["word_count"] > 40:
        return False

    text = " ".join(chunk["text"].lower().split())

    return any(
        re.search(pattern, text)
        for pattern in TRANSITION_PATTERNS
    )


def reindex_chunks(chunks: list[dict]) -> list[dict]:
    """Reassign sequential chunk indexes."""
    for index, chunk in enumerate(chunks):
        chunk["chunk_index"] = index

    return chunks


def remove_inline_markdown_formatting(text: str) -> str:
    """
    Remove inline Markdown formatting while preserving fenced code blocks.
    """
    parts = re.split(
        r"(```[^\n]*\n.*?```)",
        text,
        flags=re.DOTALL,
    )

    output: list[str] = []

    for part in parts:
        if not part:
            continue

        # Preserve fenced code blocks exactly as they appear.
        if part.startswith("```") and part.rstrip().endswith("```"):
            output.append(part)
            continue

        output.append(remove_inline_formatting_from_text(part))

    return "".join(output)


def remove_inline_formatting_from_text(text: str) -> str:
    """
    Remove inline Markdown markers while preserving their rendered content.
    """
    tokens = MD.parseInline(text)

    if not tokens or not tokens[0].children:
        return text

    output: list[str] = []

    for token in tokens[0].children:
        if token.type in {"text", "code_inline"}:
            output.append(token.content)

        elif token.type in {"softbreak", "hardbreak"}:
            output.append("\n")

        elif token.type in {
            "em_open",
            "em_close",
            "strong_open",
            "strong_close",
            "link_open",
            "link_close",
        }:
            continue

        else:
            output.append(token.content)

    return "".join(output)


def count_words(text: str) -> int:
    """Return the number of whitespace-separated words in the text."""
    return len(text.split())


def expand_heading_shortcodes(markdown: str) -> str:
    """Replace every Hugo heading shortcode with readable Markdown text."""

    def replace_heading(match: re.Match[str]) -> str:
        hashes = match.group("hashes")
        heading_key = match.group("key")

        heading_text = (
            heading_key
            .replace("-", " ")
            .replace("_", " ")
            .strip()
            .capitalize()
        )

        return f"{hashes} {heading_text}"

    return re.sub(
        r'(?m)^(?P<hashes>#{1,6})\s*'
        r'\{\{%\s*heading\s+"(?P<key>[^"]+)"\s*%\}\}\s*$',
        replace_heading,
        markdown,
    )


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
    """Remove the YAML front matter from the beginning of the Markdown document."""
    return re.sub(
        r"^---\n.*?\n---\n?",
        "",
        markdown,
        flags=re.DOTALL,
    )


def extract_heading_anchor(heading: str) -> tuple[str, str]:
    """Return a clean heading title and its anchor."""
    # Kubernetes headings may define an explicit anchor, for example:
    # "Pod failure policy {#pod-failure-policy}".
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
    if settings.k8s_docs_prefix in normalized_path:
        normalized_path = normalized_path.split(settings.k8s_docs_prefix, 1)[1]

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


def extract_links(markdown: str, page_url: str) -> list[dict]:
    """Extract Markdown links together with their normalized URL and type."""
    links = []

    for token in MD.parse(markdown):
        if token.type != "inline":
            continue

        children = token.children or []
        i = 0

        while i < len(children):
            child = children[i]

            if child.type != "link_open":
                i += 1
                continue

            href = child.attrGet("href")
            if href is None:
                i += 1
                continue

            text = ""
            j = i + 1

            while j < len(children) and children[j].type != "link_close":
                text += children[j].content
                j += 1

            if href.startswith(("http://", "https://")):
                link_type = "external"
            else:
                link_type = "internal"
                href = urljoin(page_url, href)

            links.append(
                {
                    "text": text,
                    "url": href,
                    "type": link_type,
                }
            )

            i = j + 1

    return links


def detect_code_language(file_path: str) -> str:
    suffix = Path(file_path).suffix.lower()

    language_by_suffix = {
        ".yaml": "yaml",
        ".yml": "yaml",
        ".json": "json",
        ".sh": "bash",
        ".bash": "bash",
        ".py": "python",
        ".go": "go",
        ".js": "javascript",
        ".ts": "typescript",
        ".java": "java",
        ".cs": "csharp",
        ".xml": "xml",
        ".toml": "toml",
        ".ini": "ini",
        ".conf": "conf",
        ".txt": "text",
    }

    return language_by_suffix.get(suffix, "")


def replace_links_with_anchor_text(markdown: str) -> str:
    """Replace Markdown links with their visible anchor text."""
    return re.sub(
        pattern=r"\[([^\]]+)\]\([^)]+\)",
        repl=r"\1",
        string=markdown,
    )


def remove_html_comments(markdown: str) -> str:
    """Remove HTML comments from the Markdown content."""
    return re.sub(
        r"<!--.*?-->",
        "",
        markdown,
        flags=re.DOTALL,
    )


def remove_html_anchors(markdown: str) -> str:
    """Remove HTML anchor tags used only for navigation."""
    return re.sub(
        r"<a\b[^>]*id=\"[^\"]*\"[^>]*>(?:</a>)?|<a\b[^>]*id=\"[^\"]*\"\s*/>",
        "",
        markdown,
    )


# def remove_html_navigation_elements(markdown: str) -> str:
#     """Remove HTML elements used only for document navigation."""
#     markdown = re.sub(
#         r"<a\b[^>]*id=\"[^\"]*\"[^>]*>(?:</a>)?|<a\b[^>]*id=\"[^\"]*\"\s*/>",
#         "",
#         markdown,
#     )
#     return markdown


def clean_html(markdown: str) -> str:
    """Remove HTML elements that do not contribute semantic content."""
    markdown = remove_html_comments(markdown)
    markdown = remove_html_anchors(markdown)
    return markdown


def replace_glossary_tooltips(markdown: str) -> str:
    """Replace Hugo glossary tooltip shortcodes with visible text."""

    # {{< glossary_tooltip text="Pod" term_id="pod" >}} -> Pod
    markdown = re.sub(
        r'\{\{<\s*glossary_tooltip\b[^>]*\btext="([^"]+)"[^>]*>\}\}',
        r"\1",
        markdown,
    )

    # {{< glossary_tooltip term_id="etcd" >}} -> etcd
    markdown = re.sub(
        r'\{\{<\s*glossary_tooltip\b[^>]*\bterm_id="([^"]+)"[^>]*>\}\}',
        r"\1",
        markdown,
    )

    return markdown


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
    """Remove any Hugo shortcodes that were not handled explicitly."""
    # Drop any remaining Hugo shortcodes to avoid embedding template syntax.
    patterns = [
        r"\{\{<.*?>\}\}",
        r"\{\{%.*?%\}\}",
    ]

    for pattern in patterns:
        markdown = re.sub(
            pattern,
            "",
            markdown,
            flags=re.DOTALL,
        )

    return markdown


def append_section(
    sections: list[dict],
    current_lines: list[str],
    current_path: list[str],
    current_anchor: str,
) -> None:
    """Append a non-empty section built from collected Markdown lines."""
    section_text = "\n".join(current_lines).strip()

    if not section_text:
        return

    sections.append(
        {
            "title_path": " > ".join(current_path),
            "anchor": current_anchor,
            "text": section_text,
        }
    )


def get_current_path(headings_by_level: dict[int, str]) -> list[str]:
    return [headings_by_level[level] for level in sorted(headings_by_level)]


def build_final_sections(markdown: str) -> list[dict]:
    """Split cleaned Markdown into final text sections."""
    sections = split_by_headings(markdown)

    final_sections = []

    for section in sections:
        final_sections.extend(split_large_section(section))

    return final_sections


def split_by_headings(markdown: str) -> list[dict]:
    """Split Markdown by headings while ignoring headings inside code blocks."""
    lines = markdown.splitlines()

    sections = []
    current_lines = []
    headings_by_level = {}
    current_anchor = ""
    in_code_block = False

    for line in lines:
        stripped_line = line.strip()

        # Preserve fenced code blocks and track whether we are inside one.
        if stripped_line.startswith("```"):
            current_lines.append(line)
            in_code_block = not in_code_block
            continue

        # Lines beginning with # inside code are comments, not headings.
        if in_code_block:
            current_lines.append(line)
            continue

        heading_match = re.match(r"^(#{1,6})\s+(.+)$", line)

        if not heading_match:
            current_lines.append(line)
            continue

        append_section(
            sections=sections,
            current_lines=current_lines,
            current_path=get_current_path(headings_by_level),
            current_anchor=current_anchor,
        )

        level = len(heading_match.group(1))
        raw_heading = heading_match.group(2).strip()

        heading, current_anchor = extract_heading_anchor(raw_heading)

        headings_by_level[level] = heading

        for lvl in list(headings_by_level):
            if lvl > level:
                del headings_by_level[lvl]

        current_lines = [line]

    append_section(
        sections=sections,
        current_lines=current_lines,
        current_path=get_current_path(headings_by_level),
        current_anchor=current_anchor,
    )

    return sections


def split_markdown_blocks(text: str) -> list[str]:
    """Split Markdown into paragraph-like blocks while preserving code fences."""
    blocks = []
    current_block = []
    in_code_block = False

    for line in text.splitlines():
        # Toggle the code block state when entering or leaving a fenced block.
        if line.strip().startswith("```"):
            in_code_block = not in_code_block

        # Treat blank lines outside code blocks as block separators.
        if not line.strip() and not in_code_block:
            if current_block:
                blocks.append("\n".join(current_block).strip())
                current_block = []
            continue

        # Add the current line to the active block.
        current_block.append(line)

    # Append the final block after processing all lines.
    if current_block:
        blocks.append("\n".join(current_block).strip())

    return blocks


def get_overlap_blocks(
    blocks: list[str],
    overlap_words: int,
) -> list[str]:
    """Return the trailing blocks used as overlap for the next chunk."""
    overlap = []
    word_count = 0

    for block in reversed(blocks):
        overlap.insert(0, block)
        word_count += count_words(block)

        if word_count >= overlap_words:
            break

    return overlap


def remove_overlap_prefix(
    blocks: list[str],
    overlap_blocks: list[str],
) -> list[str]:
    """Remove overlap blocks from the beginning of a chunk."""
    if blocks[: len(overlap_blocks)] == overlap_blocks:
        return blocks[len(overlap_blocks):]

    return blocks
    

def split_large_section(section: dict) -> list[dict]:
    """Split a large section into chunks with block-based overlap."""
    blocks = split_markdown_blocks(section["text"])

    chunks = []
    current_blocks = []
    current_word_count = 0
    current_overlap_blocks = []

    for block in blocks:
        block_word_count = count_words(block)

        if (
            current_blocks
            and current_word_count >= MIN_CHUNK_WORDS
            and current_word_count + block_word_count > MAX_CHUNK_WORDS
        ):
            chunk_text = "\n\n".join(current_blocks).strip()

            chunk = section.copy()
            chunk["text"] = chunk_text
            chunks.append(chunk)

            current_overlap_blocks = get_overlap_blocks(
                current_blocks,
                CHUNK_OVERLAP_WORDS,
            )

            current_blocks = current_overlap_blocks.copy()
            current_word_count = count_words(
                "\n\n".join(current_blocks)
            )

        current_blocks.append(block)
        current_word_count += block_word_count

    if current_blocks:
        if chunks and current_word_count < MIN_CHUNK_WORDS:
            non_overlap_blocks = remove_overlap_prefix(
                current_blocks,
                current_overlap_blocks,
            )

            if non_overlap_blocks:
                chunks[-1]["text"] = (
                    chunks[-1]["text"].rstrip()
                    + "\n\n"
                    + "\n\n".join(non_overlap_blocks).strip()
                )
        else:
            chunk_text = "\n\n".join(current_blocks).strip()

            chunk = section.copy()
            chunk["text"] = chunk_text
            chunks.append(chunk)

    return chunks

    
def prepend_title_to_title_path(title: str, title_path: str) -> str:
    """Prepend the document title to the heading path if needed."""
    # Use the document title when the section has no headings.
    if not title_path:
        return title

    # Split the heading path into individual heading names.
    parts = [
        part.strip()
        for part in title_path.split(">")
        if part.strip()
    ]

    # Fall back to the document title if the path is empty.
    if not parts:
        return title

    # Avoid duplicating the title if it is already the first heading.
    if parts[0] == title:
        return " > ".join(parts)

    # Prepend the document title to the heading path.
    return " > ".join([title, *parts])


def load_code_sample(code_sample_file: str) -> str:
    """Load the content of a code sample file."""
    path = settings.code_samples_dir / code_sample_file

    if not path.exists():
        return ""

    return path.read_text(encoding="utf-8").strip()


def remove_whats_next_section(markdown: str) -> str:
    """Remove the final 'What's next' section from a Kubernetes document."""
    return re.sub(
        r'^#{2,6}\s+\{\{%\s*heading\s+"whatsnext"\s*%\}\}.*\Z',
        "",
        markdown,
        flags=re.MULTILINE | re.DOTALL
    )


def expand_feature_state_shortcodes(markdown: str) -> str:
    """
    Convert Kubernetes feature-state shortcodes to readable plain text.

    Preserve feature gate names and feature maturity when they are explicitly
    defined in the shortcode so they remain available for retrieval and
    embeddings.
    """

    def replace(match: re.Match[str]) -> str:
        shortcode = match.group(0)

        lines = []

        state = re.search(r'state="([^"]+)"', shortcode)
        if state:
            lines.append(f"Feature State: {state.group(1).title()}")

        feature_gate = re.search(
            r'feature_gate_name="([^"]+)"',
            shortcode,
        )
        if feature_gate:
            lines.append(f"Feature Gate: {feature_gate.group(1)}")

        return "\n\n" + "\n".join(lines) + "\n\n" if lines else ""

    return re.sub(
        r"\{\{<\s*feature-state\b.*?>\}\}",
        replace,
        markdown,
        flags=re.DOTALL,
    )


def expand_kubernetes_version_shortcodes(
    markdown: str,
    kubernetes_version: str,
) -> str:
    """Replace Kubernetes version shortcodes with the current version."""
    return re.sub(
        r"\{\{<\s*skew\s+currentVersion\s*>\}\}",
        kubernetes_version,
        markdown,
    )


def convert_html_tables(markdown: str) -> str:
    """
    Convert HTML tables into Markdown or readable lists.

    Only HTML table fragments are parsed, so Hugo shortcodes and the
    remaining Markdown content are preserved unchanged.
    """

    def replace_table(match: re.Match[str]) -> str:
        table_html = match.group(0)
        soup = BeautifulSoup(table_html, "html.parser")
        table = soup.find("table")

        if not isinstance(table, Tag):
            return table_html

        has_merged_cells = (
            table.find(attrs={"rowspan": True}) is not None
            or table.find(attrs={"colspan": True}) is not None
        )

        if has_merged_cells:
            replacement = _html_table_to_list(table)
        else:
            replacement = _html_table_to_markdown(table)

        return f"\n\n{replacement}\n\n"

    return re.sub(
        r"<table\b[^>]*>.*?</table>",
        replace_table,
        markdown,
        flags=re.DOTALL | re.IGNORECASE,
    )


def _html_table_to_markdown(table: Tag) -> str:
    """Convert a simple HTML table to a Markdown table."""
    rows = _extract_table_rows(table)

    if not rows:
        return ""

    headers = rows[0]
    body = rows[1:]

    column_count = max(len(row) for row in rows)
    headers = _pad_row(headers, column_count)
    body = [_pad_row(row, column_count) for row in body]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in range(column_count)) + " |",
    ]

    lines.extend(
        "| " + " | ".join(row) + " |"
        for row in body
    )

    return "\n".join(lines)


def _html_table_to_list(table: Tag) -> str:
    """
    Convert a table containing merged cells into a readable list.

    Values from rowspan cells are propagated to subsequent rows so that
    each list item contains complete context.
    """
    rows = _extract_expanded_table_rows(table)

    if len(rows) < 2:
        return _html_table_to_markdown(table)

    headers = rows[0]
    body = rows[1:]
    lines = []

    for row in body:
        values = _pad_row(row, len(headers))
        fields = []

        for header, value in zip(headers, values):
            if not value:
                continue

            if header:
                fields.append(f"{header}: {value}")
            else:
                fields.append(value)

        if fields:
            lines.append(f"- {'; '.join(fields)}")

    return "\n".join(lines)


def _extract_table_rows(table: Tag) -> list[list[str]]:
    """Extract rows and cells from a simple HTML table."""
    rows = []

    for row in table.find_all("tr"):
        cells = row.find_all(["th", "td"], recursive=False)

        if not cells:
            continue

        rows.append([
            _get_cell_text(cell)
            for cell in cells
        ])

    return rows


def _extract_expanded_table_rows(table: Tag) -> list[list[str]]:
    """
    Extract table rows while expanding rowspan and colspan cells.

    A rowspan value is repeated in subsequent rows. A colspan value is
    repeated across all covered columns.
    """
    result = []
    active_rowspans: dict[int, tuple[str, int]] = {}

    for row in table.find_all("tr"):
        output_row = []
        column_index = 0

        cells = row.find_all(["th", "td"], recursive=False)
        cell_index = 0

        while cell_index < len(cells) or active_rowspans:
            if column_index in active_rowspans:
                value, remaining_rows = active_rowspans[column_index]
                output_row.append(value)

                if remaining_rows <= 1:
                    del active_rowspans[column_index]
                else:
                    active_rowspans[column_index] = (
                        value,
                        remaining_rows - 1,
                    )

                column_index += 1
                continue

            if cell_index >= len(cells):
                break

            cell = cells[cell_index]
            cell_index += 1

            value = _get_cell_text(cell)
            rowspan = int(cell.get("rowspan", 1))
            colspan = int(cell.get("colspan", 1))

            for offset in range(colspan):
                output_row.append(value)

                if rowspan > 1:
                    active_rowspans[column_index + offset] = (
                        value,
                        rowspan - 1,
                    )

            column_index += colspan

        if output_row:
            result.append(output_row)

    return result


def _get_cell_text(cell: Tag) -> str:
    """Return normalized text from an HTML table cell."""
    text = cell.get_text(" ", strip=True)
    return " ".join(text.split())


def _pad_row(row: list[str], size: int) -> list[str]:
    """Pad a table row to the requested number of columns."""
    return row + [""] * (size - len(row))


def prepare_markdown_for_chunking(
    markdown: str,
    kubernetes_version: str,
    includes_dir: Path,
) -> str:
    """Clean Kubernetes Markdown before semantic chunking."""
    markdown = remove_front_matter(markdown)
    markdown = remove_whats_next_section(markdown)

    markdown = expand_include_shortcodes(
        markdown,
        includes_dir,
    )
    markdown = expand_code_sample_shortcodes(markdown)

    markdown = convert_html_tables(markdown)
    markdown = clean_html(markdown)

    markdown = expand_kubernetes_version_shortcodes(
        markdown,
        kubernetes_version,
    )
    markdown = expand_admonition_shortcodes(markdown)
    markdown = replace_glossary_tooltips(markdown)
    markdown = expand_feature_state_shortcodes(markdown)
    markdown = expand_heading_shortcodes(markdown)

    markdown = remove_remaining_hugo_shortcodes(markdown)

    return markdown.strip()


def build_text_chunk(
    section: dict,
    source_file: str,
    title: str,
    base_url: str,
    chunk_index: int,
) -> dict:
    """Build a final searchable text chunk from a section."""
    raw_text = section["text"]
    section_text = replace_links_with_anchor_text(raw_text)
    section_text = remove_inline_markdown_formatting(section_text)

    title_path = prepend_title_to_title_path(
        title=title,
        title_path=section["title_path"],
    )

    anchor = section.get("anchor", "")

    return {
        "text": section_text,
        "source_file": source_file,
        "title": title,
        "title_path": title_path,
        "url": build_section_url(base_url, anchor),
        "links": extract_links(
            markdown=raw_text,
            page_url=base_url,
        ),
        "chunk_type": "text",
        "chunk_index": chunk_index,
        "word_count": count_words(section_text),
    }


def expand_code_sample_shortcodes(markdown: str) -> str:
    """Replace Hugo code_sample shortcodes with actual fenced code blocks."""

    def replace(match: re.Match[str]) -> str:
        code_sample_file = match.group(1)
        code_sample_text = load_code_sample(code_sample_file)

        if not code_sample_text:
            return ""

        language = detect_code_language(code_sample_file) or "text"

        return (
            f"\n\n```{language}\n"
            f"{code_sample_text}\n"
            f"```\n\n"
        )

    return re.sub(
        r'{{%?\s*code_sample\s+file="([^"]+)"\s*%?}}',
        replace,
        markdown,
    )


def chunk_markdown(
    markdown: str,
    source_file: str,
    kubernetes_version: str,
) -> list[dict]:
    """Split a Markdown document into searchable chunks with metadata."""
    title = extract_title(markdown, source_file)
    base_url = build_k8s_url(source_file)

    prepared_markdown = prepare_markdown_for_chunking(
        markdown=markdown,
        kubernetes_version=kubernetes_version,
        includes_dir=settings.includes_dir
    )

    if not prepared_markdown:
        return []

    sections = build_final_sections(prepared_markdown)

    chunks = []

    for section in sections:
        chunks.append(
            build_text_chunk(
                section=section,
                source_file=source_file,
                title=title,
                base_url=base_url,
                chunk_index=len(chunks),
            )
        )

    return postprocess_chunks(chunks)


def main() -> None:
    # Run the chunking pipeline on a single document for local debugging.
    # This hard-coded value is only for dubugging and testing purposes.
    source_file = (
        "data/kubernetes-website/content/en/docs/concepts/overview/kubernetes-api.md"
    )

    markdown = Path(source_file).read_text(encoding="utf-8")

    chunks = chunk_markdown(
        markdown=markdown,
        source_file=source_file,
        kubernetes_version="1.32", # This hard-coded value is only for dubugging and testing purposes.
    )

    # Inspect the generated chunks while developing.
    # print(chunks[0])


# Execute the debug entry point only when this module is run directly.
if __name__ == "__main__":
    main()