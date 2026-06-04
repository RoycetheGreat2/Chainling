"""
document_loader.py — Document parsing and ChromaDB vector indexing.

Each group gets its own ChromaDB collection (collection_name = group_id),
ensuring complete isolation between groups.
"""

import os
import uuid
from typing import Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Persistent directory for ChromaDB data
CHROMA_BASE_DIR = os.path.join(os.path.dirname(__file__), "chroma_data")
UPLOAD_BASE_DIR = os.path.join(os.path.dirname(__file__), "uploads")

# Text splitter config
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def get_embeddings() -> HuggingFaceEmbeddings:
    """Get the embedding model instance (runs locally, no API key needed)."""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def get_vectorstore(group_id: str) -> Chroma:
    """Get or create a ChromaDB collection for a specific group."""
    persist_dir = os.path.join(CHROMA_BASE_DIR, group_id)
    os.makedirs(persist_dir, exist_ok=True)
    return Chroma(
        collection_name=group_id,
        embedding_function=get_embeddings(),
        persist_directory=persist_dir,
    )


def load_and_index_document(
    file_path: str,
    group_id: str,
    document_id: str,
    document_name: str,
) -> bool:
    """
    Parse a document file, split into chunks, and index into
    the group's ChromaDB collection.

    Returns True on success, False on failure.
    """
    try:
        ext = os.path.splitext(file_path)[1].lower()

        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
        elif ext == ".docx":
            loader = Docx2txtLoader(file_path)
        elif ext == ".txt":
            loader = TextLoader(file_path, encoding="utf-8")
        else:
            print(f"Unsupported file type: {ext}")
            return False

        raw_docs = loader.load()

        # Add metadata to each chunk for citation
        for i, doc in enumerate(raw_docs):
            doc.metadata["document_id"] = document_id
            doc.metadata["document_name"] = document_name
            if "page" in doc.metadata:
                doc.metadata["page_or_section"] = f"Page {doc.metadata['page'] + 1}"
            else:
                doc.metadata["page_or_section"] = f"Section {i + 1}"

        chunks = text_splitter.split_documents(raw_docs)

        if not chunks:
            print(f"No content extracted from {document_name}")
            return False

        # Add unique IDs so we can delete by document later
        ids = [f"{document_id}_{j}" for j in range(len(chunks))]

        vectorstore = get_vectorstore(group_id)
        vectorstore.add_documents(chunks, ids=ids)

        print(f"Indexed {len(chunks)} chunks from {document_name} into group {group_id}")
        return True

    except Exception as e:
        print(f"Error indexing {document_name}: {e}")
        return False


def delete_document_vectors(group_id: str, document_id: str) -> None:
    """Remove all vector chunks for a specific document from the group's collection."""
    try:
        vectorstore = get_vectorstore(group_id)
        # Get all IDs that start with the document_id prefix
        collection = vectorstore._collection
        results = collection.get(where={"document_id": document_id})
        if results and results["ids"]:
            collection.delete(ids=results["ids"])
            print(f"Deleted {len(results['ids'])} chunks for document {document_id}")
    except Exception as e:
        print(f"Error deleting vectors for {document_id}: {e}")


def delete_group_vectors(group_id: str) -> None:
    """Delete the entire ChromaDB collection for a group."""
    import shutil
    persist_dir = os.path.join(CHROMA_BASE_DIR, group_id)
    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)
        print(f"Deleted vector store for group {group_id}")
