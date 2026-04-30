from pathlib import Path
from typing import Dict, List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


def load_and_chunk_documents(data_dir: Path) -> List[Dict]:
    docs = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=180,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    for pdf_path in sorted(data_dir.glob("*.pdf")):
        pages = PyPDFLoader(str(pdf_path)).load()
        split_docs = splitter.split_documents(pages)
        for d in split_docs:
            docs.append(
                {
                    "content": d.page_content,
                    "source": pdf_path.name,
                    "page": d.metadata.get("page", -1),
                }
            )
    return docs


def build_vector_store(chunks: List[Dict]) -> FAISS:
    texts = [c["content"] for c in chunks]
    metadatas = [{"source": c["source"], "page": c["page"]} for c in chunks]
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.from_texts(texts=texts, embedding=embeddings, metadatas=metadatas)


def retrieve_top_k(store: FAISS, query: str, k: int = 5) -> List[Dict]:
    docs = store.similarity_search(query, k=k)
    return [
        {
            "content": d.page_content,
            "source": d.metadata.get("source", "unknown"),
            "page": d.metadata.get("page", -1),
        }
        for d in docs
    ]
