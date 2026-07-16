import requests
from bs4 import BeautifulSoup
from bs4.element import Tag
from markdownify import markdownify
from bs4 import Tag

from app.postprocess import postprocess_chunks

import re


HEADING_TAGS = {
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
}


def replace_figures_with_captions(
    soup: BeautifulSoup,
) -> None:
    """Replace figure elements with their captions, if present."""
    for figure in soup.select("figure"):
        caption = figure.find("figcaption")

        if caption is not None:
            figure.replace_with(caption)
        else:
            figure.decompose()


def html_elements_to_markdown(
    elements: list[Tag],
) -> str:
    """Convert article elements to Markdown."""
    html = "\n".join(
        str(element)
        for element in elements
    )

    markdown = markdownify(
        html,
        heading_style="ATX",
        bullets="-",
    )

    lines = [
        line.rstrip()
        for line in markdown.splitlines()
    ]

    return "\n".join(lines).strip()


def unwrap_links(
    content: Tag,
) -> None:
    """Replace HTML links with their visible content."""
    for link in content.find_all("a"):
        link.unwrap()


def load_rendered_page(url: str) -> BeautifulSoup:
    """Load a rendered HTML page."""
    response = requests.get(
        url,
        timeout=30,
    )
    response.raise_for_status()

    return BeautifulSoup(
        response.text,
        "html.parser",
    )


def find_article_content(
    soup: BeautifulSoup,
) -> Tag:
    """Find the main Kubernetes documentation content."""
    content = soup.select_one(
        "div.td-content"
    )

    if not isinstance(content, Tag):
        raise ValueError(
            "Could not find div.td-content"
        )

    return content


def clean_article_content(
    content: Tag,
) -> None:
    """Remove UI and metadata elements from article content."""
    selectors_to_remove = (
        "header.article-meta",
        "#pre-footer",
        "script",
        ".td-page-meta__lastmod",
        ".td-heading-self-link",
    )

    for selector in selectors_to_remove:
        for element in content.select(
            selector
        ):
            element.decompose()


def normalize_code_blocks(
    content: Tag,
) -> None:
    """Normalize Hugo code blocks before Markdown conversion."""
    for highlight in content.select(
        "div.highlight"
    ):
        code = highlight.select_one(
            "pre > code"
        )

        if not isinstance(code, Tag):
            continue

        language = code.get(
            "data-lang"
        )

        if language:
            code["class"] = [
                f"language-{language}"
            ]

        pre = code.parent

        if isinstance(pre, Tag):
            highlight.replace_with(pre)


def split_into_sections(
    content: Tag,
) -> list[dict]:
    """Split article content into heading-based sections."""
    sections: list[dict] = []
    heading_stack: list[str] = []
    current_section: dict | None = None

    for element in content.find_all(
        recursive=False,
    ):
        if element.name in HEADING_TAGS:
            level = int(
                element.name[1]
            )

            title = element.get_text(
                " ",
                strip=True,
            )

            heading_stack = heading_stack[
                : level - 1
            ]
            heading_stack.append(title)

            current_section = {
                "title": title,
                "heading_level": level,
                "title_path": (
                    heading_stack.copy()
                ),
                "elements": [],
            }

            sections.append(
                current_section
            )
            continue

        if current_section is not None:
            current_section[
                "elements"
            ].append(element)

    return sections


def remove_horizontal_rules(
    content: Tag,
) -> None:
    """Remove horizontal rules from article content."""
    for rule in content.find_all("hr"):
        rule.decompose()


def build_chunks_from_page(
    url: str,
    source_file: str,
) -> list[dict]:
    """Build Markdown chunks from a rendered documentation page."""
    soup = load_rendered_page(url)
    content = find_article_content(
        soup
    )

    clean_article_content(content)
    remove_horizontal_rules(content)
    normalize_code_blocks(content)
    replace_figures_with_captions(content)
    unwrap_links(content)

    sections = split_into_sections(content)
    chunks: list[dict] = []

    for section in sections:
        heading_level = section[
            "heading_level"
        ]
        heading = "#" * heading_level

        body = html_elements_to_markdown(
            section["elements"]
        )

        text = (
            f"{heading} "
            f"{section['title']}"
        )

        if body:
            text = (
                f"{text}\n\n{body}"
            )

        chunks.append(
            {
                "text": text,
                "title": section["title"],
                "title_path": " > ".join(
                    section["title_path"]
                ),
                "heading_level": (
                    heading_level
                ),
                "source_file": (
                    source_file
                ),
                "url": url,
                "word_count": len(
                    text.split()
                ),
            }
        )

    return postprocess_chunks(
        chunks
    )


def print_chunks(
    chunks: list[dict],
) -> None:
    """Print generated chunks for inspection."""
    for index, chunk in enumerate(
        chunks,
        start=1,
    ):
        print(
            "\n" + "=" * 80
        )
        print(f"Chunk {index}")
        print(
            "Source file: "
            f"{chunk['source_file']}"
        )
        print(
            "Title path: "
            f"{chunk['title_path']}"
        )
        print(
            f"URL: {chunk['url']}"
        )
        print(
            "Words: "
            f"{chunk['word_count']}"
        )
        print("-" * 80)
        print(chunk["text"])


if __name__ == "__main__":
    page_url = (
        "http://localhost:1313/docs/tasks/"
        "run-application/delete-stateful-set/"
    )

    source_file = (
        "data/kubernetes-website/content/en/docs/"
        "tasks/run-application/"
        "delete-stateful-set.md"
    )

    chunks = build_chunks_from_page(
        url=page_url,
        source_file=source_file,
    )

    print_chunks(chunks)

