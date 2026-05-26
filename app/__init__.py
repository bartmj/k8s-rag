from app.loaders import load_markdown_files
from app.cleaner import clean_markdown

docs = load_markdown_files('data/raw')

print(clean_markdown(docs[0]['text'])[:200])