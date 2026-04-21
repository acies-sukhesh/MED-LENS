"""
helper.py — Core RAG utilities for MED-LENS
"""

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings


# ── 1. Load PDFs from a folder ─────────────────────────────────────────────

def load_pdf_file(data_dir: str):
    """
    Load all PDF files from `data_dir` using LangChain's DirectoryLoader.

    Args:
        data_dir: Path to the folder containing PDF files (e.g. 'Data/')

    Returns:
        List of LangChain Document objects.
    """
    loader = DirectoryLoader(
        data_dir,
        glob="*.pdf",
        loader_cls=PyPDFLoader,
    )
    documents = loader.load()
    print(f"[helper] Loaded {len(documents)} pages from '{data_dir}'")
    return documents


# ── 2. Split documents into chunks ─────────────────────────────────────────

def text_split(documents, chunk_size: int = 500, chunk_overlap: int = 50):
    """
    Split documents into smaller overlapping chunks for embedding.

    Args:
        documents:     List of LangChain Document objects.
        chunk_size:    Max characters per chunk (default 500).
        chunk_overlap: Overlap between consecutive chunks (default 50).

    Returns:
        List of chunked Document objects.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    print(f"[helper] Split into {len(chunks)} chunks")
    return chunks


# ── 3. Load HuggingFace embedding model ────────────────────────────────────

def download_hugging_face_embeddings(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """
    Load a HuggingFace sentence-transformer embedding model.

    The default model (all-MiniLM-L6-v2) produces 384-dimensional vectors
    and is free, small, and fast — no API key required.

    Args:
        model_name: HuggingFace model identifier.

    Returns:
        HuggingFaceEmbeddings instance ready for use with Pinecone / LangChain.
    """
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    print(f"[helper] Loaded embedding model: {model_name}")
    return embeddings
