"""
query.py - Interactive RAG chatbot using gemini-2.0-flash
Mirrors query.js from RAG_JS_App

Usage:
    python query.py
"""

from dotenv import load_dotenv
import os
from google import genai
from google.genai import types
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pinecone import Pinecone

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_HOST = os.getenv("PINECONE_INDEX_HOST")

GENERATION_MODEL = "gemini-2.0-flash"
REWRITE_MODEL = "gemini-2.0-flash-lite"
EMBEDDING_MODEL = "models/gemini-embedding-001"
TOP_K = 10

client = genai.Client(api_key=GEMINI_API_KEY)
embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    google_api_key=GEMINI_API_KEY
)
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(host=PINECONE_INDEX_HOST)

# In-memory conversation history: [{"role": "user"|"model", "parts": [{"text": "..."}]}]
history = []

SYSTEM_PROMPT = """You are an expert in Data Structures and Algorithms (DSA).
Answer questions based ONLY on the provided context from the document.
If the answer is not in the context, clearly say that you don't have enough information."""


def transform_query(question: str) -> str:
    """Rewrite a follow-up question into a standalone question using chat history."""
    if not history:
        return question

    history_text = "\n".join(
        f"{msg['role']}: {msg['parts'][0]['text']}"
        for msg in history[-4:]  # Use last 4 turns for context
    )

    prompt = (
        f"Given this conversation history and a follow-up question, "
        f"rewrite the follow-up as a fully self-contained standalone question.\n\n"
        f"History:\n{history_text}\n\n"
        f"Follow-up: {question}\n\n"
        f"Standalone question:"
    )

    response = client.models.generate_content(
        model=REWRITE_MODEL,
        contents=prompt
    )
    return response.text.strip()


def query_rag(question: str) -> str:
    """Run RAG: rewrite query → embed → search Pinecone → generate answer."""
    standalone = transform_query(question)
    if standalone != question:
        print(f"  [Rewritten]: {standalone}")

    # Embed the (rewritten) query
    query_vector = embeddings.embed_query(standalone)

    # Retrieve top-K chunks from Pinecone
    results = index.query(vector=query_vector, top_k=TOP_K, include_metadata=True)

    context = "\n\n".join(
        match["metadata"]["text"]
        for match in results.get("matches", [])
        if match.get("metadata", {}).get("text")
    )

    # Build conversation contents including history
    contents = []
    for msg in history:
        contents.append(
            types.Content(
                role=msg["role"],
                parts=[types.Part(text=msg["parts"][0]["text"])]
            )
        )

    user_message = f"Context from document:\n{context}\n\nQuestion: {question}"
    contents.append(
        types.Content(role="user", parts=[types.Part(text=user_message)])
    )

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT)
    )
    return response.text


def main():
    print(f"RAG Chatbot ready (model: {GENERATION_MODEL}). Type 'exit' to quit.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        answer = query_rag(question)
        print(f"\nAssistant: {answer}\n")

        history.append({"role": "user", "parts": [{"text": question}]})
        history.append({"role": "model", "parts": [{"text": answer}]})


if __name__ == "__main__":
    main()
