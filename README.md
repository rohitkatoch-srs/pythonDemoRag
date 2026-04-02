# RAG Python App

Python version of RAG_JS_App. Uses Google Gemini for embeddings + LLM generation and Pinecone as the vector database.

## Tech Stack

| JS Package | Python Equivalent |
|---|---|
| `@google/genai` | `google-genai` |
| `@langchain/google-genai` | `langchain-google-genai` |
| `@langchain/community` (PDFLoader) | `langchain-community` (PyPDFLoader) |
| `@langchain/textsplitters` | `langchain-text-splitters` |
| `@pinecone-database/pinecone` | `pinecone` |
| `dotenv` | `python-dotenv` |
| `readline-sync` | built-in `input()` |

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

```env
GEMINI_API_KEY=your_google_ai_studio_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_ENVIRONMENT=us-east-1
PINECONE_INDEX_NAME=your_index_name
PINECONE_INDEX_HOST=https://your-index-host.pinecone.io
```

> Get `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/)  
> Get Pinecone keys from [Pinecone Console](https://app.pinecone.io/)

### 3. Place your PDF

Put your PDF (e.g. `dsa.pdf`) in the project root. Update `PDF_PATH` in `index.py` if using a different filename.

## Usage

### Step 1 — Index your PDF

```bash
python index.py
```

Loads the PDF → splits into chunks (1000 chars, 200 overlap) → embeds with Gemini → upserts to Pinecone.

### Step 2 — Chat with your document

```bash
python query.py        # uses gemini-2.0-flash (primary)
python query2.py       # uses gemini-2.0-flash-lite (fallback if rate limited)
```

Type your question and press Enter. Type `exit` to quit.

## Architecture

```
PDF
 ↓
PyPDFLoader → RecursiveCharacterTextSplitter (1000 chars / 200 overlap)
 ↓
GoogleGenerativeAIEmbeddings (gemini-embedding-001, 768 dims)
 ↓
Pinecone.upsert() — stored as {id, values, metadata{text, page, source}}

──── Query time ────

User question
 ↓
transform_query() — LLM rewrites follow-ups using chat history
 ↓
embed_query() — same 768-dim embedding model
 ↓
Pinecone.query(top_k=10) — cosine similarity search
 ↓
generate_content() — Gemini with system prompt + context + history
 ↓
Answer displayed; history updated in memory
```

## Files

| File | Purpose |
|---|---|
| `index.py` | Ingest PDF and upsert to Pinecone |
| `query.py` | Interactive chatbot (gemini-2.0-flash) |
| `query2.py` | Interactive chatbot (gemini-2.0-flash-lite) |
| `test.py` | Quick embedding test |
| `testpinecone.py` | End-to-end pipeline validation |
| `requirements.txt` | Python dependencies |
| `.env.example` | Environment variable template |
