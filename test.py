"""
test.py - Quick embedding test to verify API keys and embedding pipeline
Mirrors test.js from RAG_JS_App

Usage:
    python test.py
"""

from dotenv import load_dotenv
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
EMBEDDING_MODEL = "models/gemini-embedding-001"


def main():
    print("Testing Gemini embedding...")

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GEMINI_API_KEY
    )

    test_text = "What is a binary search tree?"
    vector = embeddings.embed_query(test_text)

    print(f"Input: '{test_text}'")
    print(f"Embedding dimensions: {len(vector)}")
    print(f"First 5 values: {vector[:5]}")
    print("\nEmbedding test passed!")


if __name__ == "__main__":
    main()
