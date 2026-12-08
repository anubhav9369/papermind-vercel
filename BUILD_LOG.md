# PaperMind — Vercel migration build log

Ported from Streamlit (`anubhav9369/Research-Paper-QA`) to Next.js 14 +
Vercel Python serverless functions. Built 2026-12-08.

## What changed vs the Streamlit app

| Area | Streamlit | This build |
|---|---|---|
| Frontend | Streamlit widgets + ~200-line CSS block | Next.js 14 App Router (TypeScript), CSS ported 1:1, same dark theme |
| Embeddings | Local `sentence-transformers` + torch (1–2 GB — cannot run on Vercel) | Gemini `gemini-embedding-001` with `outputDimensionality: 384` (Matryoshka), same `GEMINI_API_KEY` as the LLM; Pinecone index unchanged. Was HF Inference API (`all-MiniLM-L6-v2`) until 2026-12-08, then briefly `text-embedding-004` — see §"2026-12-08 embedder switch" below |
| Vector store | Pinecone SDK, index `research-papers` | Pinecone REST API (no SDK), same index/dimension/metric/region. Needs `PINECONE_API_KEY` |
| LLM | Groq `llama-3.1-8b-instant` | **Retired by Groq 2026-08-16** → Gemini `gemini-3.5-flash-lite` via Google's OpenAI-compatible endpoint. Needs `GEMINI_API_KEY` |
| Upload flow | One long Streamlit interaction with `st.status` | Split into short-lived step endpoints (see below) — no single request does the whole pipeline |
| State | `st.session_state` (papers, chat, figures) | Browser state (React); figures stay in browser memory, as before |
| Figure matching | Python `find_relevant_figures` (synonym map, 3/1/1 scoring) | Ported verbatim to TypeScript (`app/lib/figures.ts`), runs in the browser |

## 2026-12-08 embedder switch (HF 402 → Gemini embeddings)

All three env vars were confirmed present in Vercel (production) and the
app redeployed READY (`dpl_13DAWsUopt3nNzbWZYSt9hLjqc1k`), but indexing
failed: the Hugging Face Inference API returns **HTTP 402 Payment
Required** on `POST router.huggingface.co/hf-inference/models/
sentence-transformers/all-MiniLM-L6-v2` — HF no longer serves that model
free. Pinecone was confirmed FINE at the same time (GET `/indexes` and
GET `/indexes/research-papers` both 200 — key valid, index alive). HF was
not retried and the user was not asked to pay.

Fix: `api/_lib/rag_pipeline.py` — `HFEmbedder` replaced by
`GeminiEmbedder`, calling `:batchEmbedContents` on
`text-embedding-004` with `outputDimensionality: 384` and the
`x-goog-api-key` header from `GEMINI_API_KEY`. `embed_texts` /
`embed_query` signatures, batch size (32) and return types are unchanged,
so no call site changed. Response validation asserts every vector is at
least 384-dim and truncates longer vectors to their first 384 dims
(Matryoshka prefix — the same truncation `outputDimensionality`
performs server-side), because the first live call showed the API
returning full-length vectors despite `outputDimensionality: 384`.
A shorter vector still raises. Non-retryable embedding errors are
printed to server logs only (status + first 200 chars of the body), the
pattern that diagnosed the failures below — the API route still returns
only a generic message to the client. `GET /api/status` no longer
reports an `hf` flag — it reports `pinecone` and `gemini` only.
`HF_TOKEN` is no longer read anywhere; the variable was left in Vercel
untouched. Frontend architecture diagram and "not configured" banner
updated to match. Retrieval quality may shift slightly vs
all-MiniLM-L6-v2 (different embedding model, same dimension, same
index) — not measured against the old model.

**That model was itself dead on arrival.** Google shut down
`text-embedding-004` on the Gemini API on 2026-01-14, and the first live
indexing call (2026-12-08 23:07 IST) returned HTTP 404
"models/text-embedding-004 is not found for API version v1beta" (Vercel
runtime logs; Pinecone GETs in the same request were 200). Fix applied
the same night: `GEMINI_EMBED_MODEL` changed to `gemini-embedding-001`
(Google's current text embedding model; output dimension flexible
128–3072 per Google's docs, 384 requested), everything else unchanged.

**Second live failure (2026-12-08 ~23:18 IST).** Gemini
`gemini-embedding-001:batchEmbedContents` returned **200**, but
`/api/index_paper` still 500'd. Runtime logs for the request showed
Pinecone GETs 200, Gemini POST 200, then 500 — with no upsert call at
all. The exception (now logged server-side by `index_paper.py`) was
httpx `UnsupportedProtocol: Request URL is missing an 'http://' or
'https://' protocol`: Pinecone's `describe_index` returns a **bare
hostname** (no scheme) and `PineconeIndex` used it raw, so the upsert
URL had no protocol. Latent since the first build — indexing never got
past the embedder before, so it was never exercised live. Fix:
`PineconeIndex.__init__` now prepends `https://` when the host has no
scheme (regression test added).

## Async upload design (why there is no job queue)

Vercel serverless has no durable job store and no cross-request memory,
so a "job ID + polling" design cannot work without adding a database.
Instead the pipeline is split into short-lived step endpoints, each
well inside the function timeout, and the frontend drives them in order
with the same 4 progress steps the Streamlit app showed:

1. `POST /api/upload` — parse PDF (PyMuPDF text + figures) + chunk
   (500 words / 100 overlap). Returns `paper_id`, `chunks`,
   `summary_text` (first 3000 words), `figures`.
2. `POST /api/index_paper` — embed chunks (Gemini gemini-embedding-001, batch 32)
   + upsert to Pinecone. Returns `vectors_upserted`.
3. `POST /api/summary` — Gemini structured summary. Returns `summary`.
4. Chat/search then use `POST /api/chat` (top-5 retrieval + Gemini
   answer) and `POST /api/search` (top-k ∈ {3,5,8,10}, default 5).

`GET /api/status` reports which of the two services are configured
(booleans only) so the UI can say so instead of failing cryptically.

PDFs over 4 MB are rejected with a friendly error (Vercel request
bodies cap at ~4.5 MB).

## Deliberate behaviour preserved (do not "fix" silently)

- Chunk metadata text truncated to the first 1000 chars of each chunk
  (stored context is ~1/3 of each chunk) — as in the original.
- `paper_id = md5(filename)[:12]` — filename-only IDs can collide;
  preserved, pending a product decision.
- `delete_paper` is NOT wired to "Add Another Paper" — Pinecone vectors
  accumulate, as in the original.
- Summary silent-fallback dict (`one_liner: "Summary unavailable"`,
  `difficulty: "Unknown"`) on any LLM failure — as in the original.
- `page_count` derived from a form-feed split (usually 1) — as in the
  original.
- One SAFETY change: the original deleted and recreated the whole
  Pinecone index if its dimension was not 384. This build FAILS LOUDLY
  instead — a serverless function must never delete an index silently.
  The ready-poll loop also now has a 120 s timeout (the original polled
  forever).

## Verification (2026-12-08, no API keys available at first build)

- `tests/test_smoke.py`: **32/32 pass** (chunking 500/100, PDF parse,
  figure extraction + caption regex, figure matching, paper IDs,
  metadata truncation, score rounding, Gemini embedding normalisation +
  384-dim assertions + long-vector truncation + short-vector rejection +
  wrong-count rejection + 503-retry + 402 error surfacing + batch
  endpoint/request shape, Pinecone host-scheme regression test,
  Pinecone wrong-dimension refusal + poll timeout, Gemini model +
  summary fallback, no Groq/LLaMA references in code).
- `tsc --noEmit`: clean. `npm run build`: success (route `/`, 93.4 kB
  first load).
- Local route harness (no keys): `/api/status` → all services
  `false`; `/api/upload` on a real 2-page PDF → 200, title detected,
  1 figure (Fig. 1, caption matched), chunks returned; `/api/index_paper`,
  `/api/chat`, `/api/search`, `/api/summary` → clean 500 "not configured"
  errors (no crashes, no stack traces).
- Local `next start`: landing page serves with hero, Gemini copy, upload
  dropzone.

## Live verification (2026-12-08, after keys + embedder fix)

- `GET /api/status` (live) → `{"pinecone": true, "gemini": true}` — no
  `hf` flag anymore.
- Pinecone confirmed alive live: GET `/indexes` and
  GET `/indexes/research-papers` both 200.
- Full flow on the live URL (deployment `dpl_EwymiUEkAi9zLkxBe7LKe6ynB7rJ`,
  test PDF `test-paper.pdf`, 2 pages, 103 words) — all 23:00 IST:
  - `POST /api/upload` → 200, `paper_id 98deb9323600`, 1 chunk, title
    detected ("Test Paper: Attention-Based Screening for Grant Proposals").
  - `POST /api/index_paper` → 200, `{"vectors_upserted": 1}`. Logs:
    Gemini `gemini-embedding-001:batchEmbedContents` 200, Pinecone
    `/vectors/upsert` 200, **no 402 anywhere** in the deployment logs.
  - `POST /api/summary` → 200, full structured summary (one-liner,
    problem, approach naming the 12-layer transformer + 384-dim
    vectors, 3 key findings incl. 87% accuracy, limitations, keywords,
    difficulty Intermediate, field NLP).
  - `POST /api/chat` ("What methodology did the study use?") → 200.
    Answer names the transformer encoder with 12 layers, 384-dimensional
    vectors, attention-based screening, 87% accuracy. 1 source chunk,
    score 0.5782, correct paper_id. Model `gemini-3.5-flash-lite`,
    418 tokens in / 212 out, latency ~18.3 s (cold start + Gemini).
  - `POST /api/search` ("transformer encoder layers") → 200, top hit
    score 0.6073, chunk 0.
  - NOTE: the test paper's vector now lives in the shared Pinecone
    index under `paper_id 98deb9323600` (delete is unwired by design).

## NOT verified (at first build — needs the env vars in Vercel)

- Real Pinecone index liveness (`research-papers` — if the key/index is
  gone, previously uploaded papers are unrecoverable; they exist nowhere
  else), HF Inference API embedding values/rate limits, Gemini Q&A +
  summary end-to-end, full upload → chat → search flow on the live URL,
  large-PDF behaviour near 4 MB, cold-start latency.
- The frontend served locally shows the "not configured" banner when
  keys are missing; on Vercel it will show the same until the env vars
  are added and the project is redeployed.

## Env vars (names only — set in Vercel Project Settings)

- `PINECONE_API_KEY` — Pinecone key for index `research-papers`
- `GEMINI_API_KEY` — Google AI Studio key (same key as ResumeAI/MediSimplify) for the LLM **and** embeddings
- `HF_TOKEN` — NO LONGER USED (HF Inference API died 2026-12-08, HTTP 402). Left in Vercel untouched; nothing reads it.

## Follow-ups (not done in this build)

- No auth / per-IP rate limiting on the public API routes.
- `delete_paper` wiring + paper-ID collision fix (pending decision).
- Next.js 14.2.18 has a published security advisory (same as the
  ResumeAI/MediSimplify builds) — upgrade to a patched 14.x when the
  other two are upgraded.
