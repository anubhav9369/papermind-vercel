# PaperMind — Research Paper Q&A (Vercel)

Upload a PDF research paper, ask anything about it, and get grounded
answers with figures — RAG over Pinecone, answered by Gemini 3.5
Flash-Lite. Ported from the Streamlit app
(`anubhav9369/Research-Paper-QA`) to Next.js 14 + Vercel Python
serverless functions.

## How it works

PDF Upload → PyMuPDF text + figure extraction → Chunk (500 words, 100
overlap) → Gemini `gemini-embedding-001` (384-dim Matryoshka) →
Pinecone upsert (cosine index `research-papers`) → Query → embed →
Pinecone top-5 search → retrieved chunks + keyword-matched figures →
Gemini 3.5 Flash-Lite → grounded answer.

Tabs: **Ask Questions** (chat + source chunks + latency/token metrics +
auto-matched figures), **Figures** (gallery), **Semantic Search**
(top-k 3/5/8/10), **RAG Stats**.

## Why the stack changed

- **Embeddings:** local `sentence-transformers` + torch is 1–2 GB and
  cannot run in a Vercel serverless function. Embeddings first used the
  Hugging Face Inference API hosting the same model — that path died
  2026-12-08 (HF returns HTTP 402 Payment Required for
  `all-MiniLM-L6-v2`; the free Inference API no longer serves it). They
  then moved to Gemini `text-embedding-004` — which is also dead: Google
  shut it down on the Gemini API on 2026-01-14 (live calls 404). They
  now use Gemini `gemini-embedding-001` with `outputDimensionality: 384`
  (Matryoshka truncation; Google lists its output dimension as flexible
  128–3072), on the same `GEMINI_API_KEY` as the LLM, so
  vectors stay 384-dim and the Pinecone index is unchanged. Note:
  retrieval quality may shift slightly vs all-MiniLM-L6-v2 — a different
  embedding model, same dimension, same index.
- **LLM:** Groq retired `llama-3.1-8b-instant` (2026-08-16). Answers and
  summaries now use Gemini `gemini-3.5-flash-lite` via Google's
  OpenAI-compatible endpoint — the same key as the ResumeAI and
  MediSimplify apps.
- **Upload:** the pipeline is split into short-lived step endpoints
  (`/api/upload` → `/api/index_paper` → `/api/summary`) because no
  single serverless request can run the whole parse → embed → upsert →
  summary flow inside the function timeout. PDFs over 4 MB are rejected
  (Vercel request bodies cap at ~4.5 MB).

## Environment variables (Vercel Project Settings → Environment Variables)

| Variable | Purpose |
|---|---|
| `PINECONE_API_KEY` | Pinecone key; index `research-papers` (384-dim, cosine, serverless AWS us-east-1) |
| `GEMINI_API_KEY` | Google AI Studio key for Gemini 3.5 Flash-Lite (LLM) **and** `gemini-embedding-001` embeddings |

`HF_TOKEN` is no longer used by any code path (HF Inference API died
2026-12-08, HTTP 402) — the variable can stay in Vercel harmlessly, but
nothing reads it. Add the two keys above, then redeploy. `GET /api/status`
shows which are set (booleans only). Without them the UI shows a "not
configured" banner and uploads/chat fail with a clear error.

## API routes

| Route | Purpose |
|---|---|
| `POST /api/upload` | Parse PDF + chunk. Returns `paper_id`, `chunks`, `summary_text`, `figures` |
| `POST /api/index_paper` | Embed chunks + upsert to Pinecone. Returns `vectors_upserted` |
| `POST /api/summary` | Gemini structured summary (one-liner, problem, approach, findings, keywords, difficulty, field) |
| `POST /api/chat` | Top-5 retrieval + Gemini answer. Returns `answer`, `sources`, token/latency metrics |
| `POST /api/search` | Semantic search, top-k ∈ {3,5,8,10} |
| `GET /api/status` | Service configuration flags |

## Develop

```bash
npm install
npm run dev        # frontend on http://localhost:3000
npm run typecheck  # tsc --noEmit
npm run build      # production build
python -m unittest discover -s tests   # 29 smoke tests (no keys needed)
```

Python API dependencies are pinned in `api/requirements.txt`
(`openai`, `httpx`, `PyMuPDF`). Pinecone is called via its REST API —
no SDK dependency.

## Notes / known behaviour (preserved from the original)

- Stored chunk text in Pinecone is truncated to the first 1000
  characters of each chunk.
- Paper IDs are `md5(filename)[:12]` — two papers with the same filename
  share an ID.
- "Add Another Paper" does not delete vectors from Pinecone.
- If a summary call fails, the app shows "Summary unavailable" with no
  error (original behaviour).
- If the Pinecone index exists with a dimension other than 384, the API
  refuses to proceed — it never deletes/recreates the index.
