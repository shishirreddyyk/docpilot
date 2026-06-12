"""Document ingestion pipeline.

Loads every .pdf/.txt/.md under DATA_DIR, splits into overlapping chunks,
embeds them, and persists the vectors to a local Chroma store.
"""
import os

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from app.config import settings
from app.models import get_embeddings


def _load_documents(data_dir: str):
    docs = []
    for root, _, files in os.walk(data_dir):
        for name in files:
            path = os.path.join(root, name)
            lower = name.lower()
            if lower.endswith(".pdf"):
                docs.extend(PyPDFLoader(path).load())
            elif lower.endswith((".txt", ".md")):
                docs.extend(TextLoader(path, encoding="utf-8").load())
    return docs


def ingest():
    docs = _load_documents(settings.data_dir)
    if not docs:
        print(f"No .pdf/.txt/.md files found under {settings.data_dir}")
        return 0

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = splitter.split_documents(docs)

    Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=settings.collection,
        persist_directory=settings.chroma_dir,
    )
    print(f"Ingested {len(docs)} document(s) -> {len(chunks)} chunks "
          f"into {settings.chroma_dir}")
    return len(chunks)


if __name__ == "__main__":
    ingest()
