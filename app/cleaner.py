import re


# usuwa front matter z początku pliku markdown
def remove_front_matter(text: str) -> str:
    return re.sub(
        pattern=r"^---\n.*?\n---\n",
        repl="",
        string=text,
        flags=re.DOTALL,
    )


# usuwa shortcode'y Hugo z markdownu
def remove_hugo_shortcodes(text: str) -> str:
    # usuwa {{< ... >}}
    text = re.sub(
        pattern=r"\{\{<.*?>\}\}",
        repl="",
        string=text,
        flags=re.DOTALL,
    )

    # usuwa {{% ... %}}
    text = re.sub(
        pattern=r"\{\{%.*?%\}\}",
        repl="",
        string=text,
        flags=re.DOTALL,
    )

    return text


# normalizuje odstępy i znaki końca linii
def normalize_whitespace(text: str) -> str:
    # zamienia windowsowe końce linii na unixowe
    text = text.replace("\r\n", "\n")

    # usuwa nadmiar pustych linii
    text = re.sub(
        pattern=r"\n{3,}",
        repl="\n\n",
        string=text,
    )

    return text


# wykonuje pełne czyszczenie markdownu
def clean_markdown(text: str) -> str:
    text = remove_front_matter(text)
    text = remove_hugo_shortcodes(text)
    text = normalize_whitespace(text)

    return text