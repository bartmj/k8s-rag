import re


def remove_front_matter(text: str) -> str:
    return re.sub(
        pattern=r"^---\n.*?\n---\n",
        repl="",
        string=text,
        flags=re.DOTALL,
    )


def replace_glossary_tooltip(match: re.Match) -> str:
    shortcode = match.group(0)

    text_match = re.search(
        pattern=r'text="([^"]+)"',
        string=shortcode,
    )

    if text_match:
        return text_match.group(1)

    term_match = re.search(
        pattern=r'term_id="([^"]+)"',
        string=shortcode,
    )

    if term_match:
        return term_match.group(1).replace("-", " ")

    return ""


def remove_hugo_shortcodes(text: str) -> str:
    text = re.sub(
        pattern=r"\{\{<\s*glossary_tooltip.*?>\}\}",
        repl=replace_glossary_tooltip,
        string=text,
        flags=re.DOTALL,
    )

    text = re.sub(
        pattern=r"\{\{<.*?>\}\}",
        repl="",
        string=text,
        flags=re.DOTALL,
    )

    text = re.sub(
        pattern=r"\{\{%.*?%\}\}",
        repl="",
        string=text,
        flags=re.DOTALL,
    )

    return text


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n")

    text = re.sub(
        pattern=r"\n{3,}",
        repl="\n\n",
        string=text,
    )

    return text.strip()


def remove_heading_anchors(text: str) -> str:
    return re.sub(
        pattern=r"\s*\{#[^}]+\}",
        repl="",
        string=text,
    )


def clean_markdown(text: str) -> str:
    text = remove_front_matter(text)
    text = remove_hugo_shortcodes(text)
    text = normalize_whitespace(text)
    text = remove_heading_anchors(text)
    
    return text 