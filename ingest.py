"""
ingest.py
---------
Reads the company FAQ document, splits it into overlapping chunks,
generates embeddings using a local/free HuggingFace embedding model,
and persists them into a local Chroma vector store on disk.

Run this once (and again whenever company_faq.txt changes):
    python ingest.py
"""

import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

FAQ_FILE = "company_faq.txt"
PERSIST_DIR = "chroma_db"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def build_vector_store():
    if not os.path.exists(FAQ_FILE):
        raise FileNotFoundError(
            f"Could not find '{FAQ_FILE}'. Make sure it exists in the project root."
        )

    print(f"Loading document: {FAQ_FILE}")
    loader = TextLoader(FAQ_FILE, encoding="utf-8")
    documents = loader.load()

    print("Splitting document into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.")

    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME} (first run downloads it)")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    print(f"Generating embeddings and persisting to '{PERSIST_DIR}'...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
    )

    print("Vector store built and saved successfully.")
    print(f"Total vectors stored: {vector_store._collection.count()}")


if __name__ == "__main__":
    build_vector_store()
