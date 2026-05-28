import re


# usuwa metadane, które znajdują się pomiędzy w skecji pomiędzy dwoma ciągami znaków '--- '
def remove_front_matter(text: str) -> str:
    return re.sub(pattern=r"^---\n.*?\n---\n", repl="", string=text, flags=re.DOTALL)


# usuwa shortcodes Hugo - frameworku do markdown
def remove_hugo_shortcodes(text: str) -> str:
    # usuwa {{< >}}
    text = re.sub(pattern=r"\{\{<.*?>\}\}", repl="", string=text, flags=re.DOTALL)
    # usuwa {{% %}} 
    text = re.sub(pattern=r"\{\{%.*?%\}\}", repl="", string=text, flags=re.DOTALL)
    return text


def normalize_whitespace(text: str) -> str:
    # zamienia Windowsowe znaki końca linni na Unixowe
    text = text.replace("\r\n", "\n")
    # usuwa nadmiar pustych linni w celu stablizacji chunkingu
    text = re.sub(pattern=r"\n{3,}", repl="\n\n", string=text)
    return text


def clean_markdown(text: str) -> str:
    text = remove_front_matter(text)
    text = remove_hugo_shortcodes(text)
    text = normalize_whitespace(text)
    return text
