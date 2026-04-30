from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader


def load_corpus_texts(data_dir: Path) -> List[str]:
    texts = []
    for pdf_path in sorted(data_dir.glob("*.pdf")):
        docs = PyPDFLoader(str(pdf_path)).load()
        merged = "\n".join([d.page_content for d in docs if d.page_content.strip()])
        if merged.strip():
            texts.append(merged)
    return texts


def make_training_units(texts: List[str], min_chars: int = 600) -> List[str]:
    units = []
    for t in texts:
        for idx in range(0, len(t), min_chars):
            chunk = t[idx : idx + min_chars]
            if len(chunk.strip()) > 120:
                units.append(chunk.strip())
    return units
