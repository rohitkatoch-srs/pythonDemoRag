"""
testpinecone.py - End-to-end pipeline validation (embed → upsert → query)
Mirrors testpinecone.js from RAG_JS_App

Usage:
    python testpinecone.py
"""

from dotenv import load_dotenv
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pinecone import Pinecone

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_HOST = os.getenv("PINECONE_INDEX_HOST")

EMBEDDING_MODEL = "models/gemini-embedding-001"


def main():
    print("=== Pinecone Pipeline Validation ===\n")

    # 1. Embed a test sentence
    print("Step 1: Embedding test text...")
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GEMINI_API_KEY
    )
    test_text = "Explain quick sort algorithm"
    vector = embeddings.embed_query(test_text)
    print(f"  Embedding dimensions: {len(vector)}")

    # 2. Upsert to Pinecone
    print("\nStep 2: Upserting test vector to Pinecone...")
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(host=PINECONE_INDEX_HOST)

    index.upsert(vectors=[{
        "id": "test-validation-001",
        "values": vector,
        "metadata": {"text": test_text, "source": "test"}
    }])
    print("  Upsert successful")

    # 3. Query back
    print("\nStep 3: Querying Pinecone...")
    results = index.query(vector=vector, top_k=3, include_metadata=True)
    matches = results.get("matches", [])
    print(f"  Found {len(matches)} matches")
    for i, match in enumerate(matches):
        print(f"  [{i+1}] score={match['score']:.4f} | text={match['metadata'].get('text', '')[:60]}...")

    print("\n=== Pipeline validation complete! ===")


if __name__ == "__main__":
    main()
