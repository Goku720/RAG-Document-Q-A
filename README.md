# RAG Document Q&A

A Retrieval-Augmented Generation (RAG) system that lets users upload PDF documents (e.g. research papers) and ask questions answered directly from the document's content — grounded in the actual text, not the LLM's general knowledge.

## How It Works

```
PDF Upload
   │
   ▼
Text Extraction (pypdf)
   │
   ▼
Chunking — overlapping ~400-word chunks (custom sliding-window splitter)
   │
   ▼
Embedding — each chunk converted to a 384-dim vector (sentence-transformers)
   │
   ▼
Vector Storage — persisted in ChromaDB, tagged with source filename
   │
   ▼
[ User asks a question ]
   │
   ▼
Question embedded with the same model
   │
   ▼
Retrieval — top-k most similar chunks found via vector search (optionally
             filtered to a single source document)
   │
   ▼
Generation — retrieved chunks + question sent to an LLM (Groq), which
             answers using only the provided context
   │
   ▼
Answer returned to the user
```

## Tech Stack

- **Backend:** Python, Flask, Flask-CORS
- **PDF Processing:** pypdf
- **Embeddings:** sentence-transformers (`all-MiniLM-L6-v2`)
- **Vector Database:** ChromaDB (persistent, disk-backed)
- **LLM:** Groq API (`openai/gpt-oss-20b`)
- **Frontend:** Plain HTML/JS (no framework)

## Key Features

- Custom chunking with configurable overlap, so ideas aren't cut off at chunk boundaries
- Persistent vector storage — survives app restarts, no need to re-embed documents
- Upload any PDF through the browser UI; it's chunked, embedded, and made queryable immediately
- Optional per-document filtering — restrict a query to a single uploaded source instead of searching everything
- Collision-safe chunk IDs (filename + timestamp), so uploading files with the same name doesn't overwrite existing data

## Setup

1. Clone the repo and navigate into it
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Create a `.env` file with your Groq API key:
   ```
   GROQ_API_KEY=your_key_here
   ```
   (Get a free key at [console.groq.com](https://console.groq.com))
4. Run the backend:
   ```bash
   python app.py
   ```
5. Open `index.html` in your browser

## Example

**Uploaded:** a research paper on multimodal AI research agents

**Query:** "What is OmniScientist?"

**Answer:**
> OmniScientist is an end-to-end, omni-modal AI scientist that conducts multidisciplinary research directly from heterogeneous raw evidence. It includes a perception layer to ingest and align multimodal data and three autonomous agents that generate hypotheses, run experiments, and produce written reports. The system enforces novelty screening, statistical validity, execution provenance, and numerical traceability, completing the full research workflow from raw data to a compiled manuscript.

## Architecture Notes

- Chunking uses a sliding window (`chunk_size=400`, `overlap=50` words) — the overlap ensures no idea is fully lost at a chunk boundary.
- Retrieval and generation are cleanly separated: ChromaDB does pure vector similarity search (no LLM involved), and the LLM is only used at the final generation step to synthesize a coherent answer from the retrieved chunks.
- Ingestion (`/upload`) and querying (`/ask`) are handled by the same running Flask app but are logically independent — new documents can be added at any time without restarting or re-processing existing ones.
