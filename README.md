# 🩺 MED-LENS — Medical RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers medical questions
using a medical knowledge base (PDF) stored in Pinecone, powered by Groq's
free LLM API (Llama 3) and HuggingFace embeddings.

---

## Architecture

```
User Question
     │
     ▼
HuggingFace Embeddings          Pinecone Vector Store
(all-MiniLM-L6-v2, 384-dim)  ←──── Medical_book.pdf chunks
     │                                (pre-indexed)
     ▼
Top-K similar chunks (k=4)
     │
     ▼
Groq LLM  (llama3-8b-8192)
     │
     ▼
Answer → Flask → Browser
```

---

## Tech Stack

| Layer       | Technology                              |
|-------------|-----------------------------------------|
| LLM         | Groq — `llama3-8b-8192` (free tier)    |
| Embeddings  | HuggingFace `all-MiniLM-L6-v2` (local) |
| Vector DB   | Pinecone Serverless (free tier)         |
| RAG Framework | LangChain                             |
| Web         | Flask + Bootstrap 5                     |

---

## Setup (Step-by-step)

### 1. Clone / download and enter the project folder

```bash
cd MED-LENS
```

### 2. Create a Python virtual environment

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Get your API keys (all free tiers)

| Service  | Sign-up URL                        | Key needed              |
|----------|------------------------------------|-------------------------|
| Pinecone | https://app.pinecone.io            | `PINECONE_API_KEY`      |
| Groq     | https://console.groq.com           | `GROQ_API_KEY`          |

### 5. Create your `.env` file

```bash
cp .env.example .env
# Then edit .env and fill in your keys
```

Your `.env` should look like:

```ini
PINECONE_API_KEY=pc-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
PINECONE_INDEX_NAME=medlens
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
FLASK_SECRET_KEY=any-long-random-string-here
```

### 6. Index the medical book into Pinecone (run ONCE)

This loads `Data/Medical_book.pdf`, splits it into 500-character chunks,
embeds each chunk, and upserts them into your Pinecone index.

```bash
python store_index.py
```

Expected output:
```
Step 1: Loading PDFs …
[helper] Loaded 1948 pages from 'Data/'
Step 2: Splitting into chunks …
[helper] Split into 7202 chunks
Step 3: Loading embedding model …
Step 4: Connecting to Pinecone …
  Creating new index 'medlens' …
Step 5: Embedding 7202 chunks and upserting into Pinecone …
✅ Done! 7202 chunks stored in Pinecone index 'medlens'.
```

### 7. Run the app

```bash
python app.py
```

Then open **http://localhost:8080** in your browser.

---

## Features

- 💬 **Chat UI** — clean dark-themed interface
- 🔍 **RAG pipeline** — answers grounded in medical book, not hallucinations
- 📄 **Upload your own PDF** — `/upload` route lets users add their own docs
  (stored in a private per-session Pinecone namespace)
- 🗑️ **Clear chat** — resets session history

---

## Project Structure

```
MED-LENS/
├── app.py              ← Flask application (routes, RAG chain)
├── store_index.py      ← One-time indexing script
├── requirements.txt    ← All Python dependencies
├── setup.py
├── .env.example        ← Copy to .env and fill in keys
├── Data/
│   └── Medical_book.pdf
├── src/
│   ├── helper.py       ← PDF loading, chunking, embedding helpers
│   └── prompt.py       ← System prompt for the medical assistant
├── templates/
│   ├── chat.html       ← Main chat UI
│   └── upload.html     ← PDF upload page
└── static/
    └── style.css       ← Dark theme styles
```

---

## Troubleshooting

**`Missing environment variable` error on startup**
→ Make sure `.env` exists and all 4 keys are filled in.

**`Index not found` error**
→ Run `python store_index.py` first to create and populate the Pinecone index.

**Slow first response**
→ The HuggingFace model downloads on first run (~90 MB). Subsequent runs are instant.

**`dimension mismatch` in Pinecone**
→ `all-MiniLM-L6-v2` produces 384-dim vectors. Make sure your Pinecone index
   was created with `dimension=384` (store_index.py does this automatically).
