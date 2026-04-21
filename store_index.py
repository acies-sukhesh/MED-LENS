"""
store_index.py
──────────────
Run this ONCE to:
  1. Load the PDF from Data/
  2. Split it into chunks
  3. Embed each chunk with HuggingFace all-MiniLM-L6-v2
  4. Upsert all vectors into a Pinecone serverless index

Usage:
    python store_index.py

Prerequisites:
    - Copy .env.example → .env and fill in your keys.
    - PINECONE_INDEX_NAME in .env must match the `INDEX_NAME` below.
"""

import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore

from src.helper import load_pdf_file, text_split, download_hugging_face_embeddings

# ── Load environment variables ──────────────────────────────────────────────
load_dotenv()

PINECONE_API_KEY = os.environ["PINECONE_API_KEY"]
INDEX_NAME       = os.environ["PINECONE_INDEX_NAME"]   # e.g. "medlens"
EMBEDDING_DIM    = 384                                  # all-MiniLM-L6-v2

# ── Step 1 — Load & chunk the PDF ──────────────────────────────────────────
print("Step 1: Loading PDFs …")
documents = load_pdf_file(data_dir="Data/")

print("Step 2: Splitting into chunks …")
chunks = text_split(documents, chunk_size=500, chunk_overlap=50)

# ── Step 2 — Load embedding model ──────────────────────────────────────────
print("Step 3: Loading embedding model …")
embeddings = download_hugging_face_embeddings()

# ── Step 3 — Connect to Pinecone & create index if needed ──────────────────
print("Step 4: Connecting to Pinecone …")
pc = Pinecone(api_key=PINECONE_API_KEY)

existing_indexes = [idx.name for idx in pc.list_indexes()]

if INDEX_NAME not in existing_indexes:
    print(f"  Creating new index '{INDEX_NAME}' …")
    pc.create_index(
        name=INDEX_NAME,
        dimension=EMBEDDING_DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    print(f"  Index '{INDEX_NAME}' created.")
else:
    print(f"  Index '{INDEX_NAME}' already exists — skipping creation.")

# ── Step 4 — Embed & upsert ────────────────────────────────────────────────
print(f"Step 5: Embedding {len(chunks)} chunks and upserting into Pinecone …")
PineconeVectorStore.from_documents(
    documents=chunks,
    index_name=INDEX_NAME,
    embedding=embeddings,
)

print(f"\n✅ Done! {len(chunks)} chunks stored in Pinecone index '{INDEX_NAME}'.")
print("You can now run: python app.py")
