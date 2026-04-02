"""
index.py - PDF ingestion and indexing into Pinecone
Mirrors index.js from RAG_JS_App

Usage:
    python index.py
"""

from dotenv import load_dotenv
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pinecone import Pinecone

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
PINECONE_INDEX_HOST = os.getenv("PINECONE_INDEX_HOST")

PDF_PATH = "dsa.pdf"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
BATCH_SIZE = 50
EMBEDDING_MODEL = "models/gemini-embedding-001"


def main():
    print(f"Loading PDF: {PDF_PATH} ...")
    loader = PyPDFLoader(PDF_PATH)
    pages = loader.load()
    print(f"Loaded {len(pages)} pages")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(pages)

    # Filter empty chunks
    chunks = [c for c in chunks if c.page_content.strip()]
    print(f"Created {len(chunks)} non-empty chunks")

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GEMINI_API_KEY
    )

    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(host=PINECONE_INDEX_HOST)

    print(f"Upserting to Pinecone index '{PINECONE_INDEX_NAME}' in batches of {BATCH_SIZE}...")

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        texts = [c.page_content for c in batch]

        vectors = embeddings.embed_documents(texts)

        records = []
        for j, (chunk, vector) in enumerate(zip(batch, vectors)):
            records.append({
                "id": f"doc-{i + j}",
                "values": vector,
                "metadata": {
                    "text": chunk.page_content,
                    "page": chunk.metadata.get("page", 0),
                    "source": chunk.metadata.get("source", PDF_PATH)
                }
            })

        index.upsert(vectors=records)
        print(f"  Batch {i // BATCH_SIZE + 1}: upserted chunks {i} – {i + len(batch) - 1}")

    print("\nIndexing complete!")


if __name__ == "__main__":
    main()
