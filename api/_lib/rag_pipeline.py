# api/_lib/rag_pipeline.py — RAG pipeline for PaperMind on Vercel.
#
# Port of src/rag_pipeline.py from anubhav9369/Research-Paper-QA, with the
# two changes the audit's Option A requires:
#
# 1. EMBEDDINGS — local sentence-transformers/torch (1-2 GB installed) cannot
#    run in a Vercel serverless function. The embedder was first the Hugging
#    Face Inference API hosting the SAME model, sentence-transformers/
#    all-MiniLM-L6-v2. That path DIED 2026-12-08: HF now returns HTTP 402
#    Payment Required for that model (free Inference API no longer serves
#    it). The embedder was then switched to Google Gemini text-embedding-004
#    with outputDimensionality=384 — but that model is ALSO dead: Google
#    shut it down on the Gemini API on 2026-01-14 (requests now 404
#    "models/text-embedding-004 is not found for API version v1beta",
#    confirmed in Vercel runtime logs 2026-12-08 23:07 IST). The embedder
#    is now Gemini gemini-embedding-001 with outputDimensionality=384
#    (Matryoshka truncation; Google's docs list its output dimension as
#    flexible 128–3072, recommended 768/1536/3072), using the SAME
#    GEMINI_API_KEY as the LLM — no new account/key. Vectors stay 384-dim,
#    so the Pinecone index is unchanged. embed_texts/embed_query keep their
#    original signatures, batch size (32) and return types (lists of floats).
#    NOTE: retrieval quality may shift slightly vs all-MiniLM-L6-v2 — a
#    different embedding model, same dimension, same index.
# 2. PINECONE — the pinecone SDK is replaced by direct calls to Pinecone's
#    REST API (control plane api.pinecone.io + the index data-plane host),
#    which keeps the bundle small and avoids SDK major-version churn. The
#    auto-DELETE-and-recreate-index branch from the original is REMOVED:
#    if an existing index has the wrong dimension we now FAIL LOUDLY instead
#    of deleting the whole index (and every paper in it) from a serverless
#    function. The ready-poll loop now has a timeout (120 s).
#
# Everything else is verbatim: chunk_text (500 words / 100 overlap),
# upsert_paper (including the 1000-char metadata truncation — NOTE: stored
# chunk text is only the first ~1/3 of each chunk, as in the original;
# do not "fix" it silently), semantic_search (score rounded to 4 dp),
# make_paper_id (md5 of filename, first 12 chars — filename-only IDs can
# collide; preserved deliberately, pending a product decision),
# delete_paper (kept for parity; still unused by the app, as in the
# original — "Add Another Paper" does NOT delete Pinecone vectors).
import hashlib
import os
import time
from types import SimpleNamespace

import httpx

INDEX_NAME = "research-papers"
EMBEDDING_DIM = 384
GEMINI_EMBED_MODEL = "gemini-embedding-001"
GEMINI_EMBED_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_EMBED_MODEL}:batchEmbedContents"
)
PINECONE_CONTROL_URL = "https://api.pinecone.io"

# trust_env=False: the client must not pick up host proxy variables — a
# malformed NO_PROXY entry makes httpx raise InvalidURL at construction
# (same lesson as the ResumeAI build).
_http = httpx.Client(trust_env=False, timeout=60.0)


# ─────────────────────────────────────────────
# EMBEDDER — Google Gemini text-embedding-004
# ─────────────────────────────────────────────
class GeminiEmbedder:
    """Thin wrapper around the Gemini embeddings API (gemini-embedding-001)
    with outputDimensionality=384 (Matryoshka truncation), so vectors stay
    384-dim and the Pinecone index is unchanged. Same interface as the old
    local SentenceTransformer for the call sites in this module."""

    def __init__(self, api_key: str):
        self.api_key = api_key

    def encode(self, texts, show_progress_bar=False, batch_size=32):
        """Encode a list of texts. Returns a list of 384-dim vectors
        (list of lists of floats), batched 32 at a time like the original.
        One :batchEmbedContents call per batch (max 100 requests per call
        per Google's docs; our batches are 32)."""
        vectors = []
        for i in range(0, len(texts), batch_size):
            vectors.extend(self._encode_batch(texts[i:i + batch_size]))
        return vectors

    def _encode_batch(self, texts):
        last_error = None
        for attempt in range(4):  # retries cover 503/429 transient errors
            resp = _http.post(
                GEMINI_EMBED_URL,
                headers={
                    "x-goog-api-key": self.api_key,
                    "Content-Type": "application/json",
                },
                json={
                    "requests": [
                        {
                            "model": f"models/{GEMINI_EMBED_MODEL}",
                            "content": {"parts": [{"text": t}]},
                            "outputDimensionality": EMBEDDING_DIM,
                        }
                        for t in texts
                    ]
                },
            )
            if resp.status_code == 200:
                return _normalise_embeddings(resp.json(), len(texts))
            if resp.status_code in (503, 429):
                last_error = (
                    f"Gemini embeddings API returned {resp.status_code}"
                )
                time.sleep(2 ** attempt)  # 1s, 2s, 4s backoff
                continue
            # Log the real status + error body to server logs only (never
            # the client) — this is what diagnosed the text-embedding-004
            # 404; the API route returns only a generic message.
            print(
                f"[Gemini embeddings] HTTP {resp.status_code}: "
                f"{resp.text[:200]}"
            )
            raise RuntimeError(
                f"Gemini embeddings API error {resp.status_code}: "
                f"{resp.text[:200]}"
            )
        raise RuntimeError(
            f"Gemini embeddings API unavailable: {last_error}"
        )


def _normalise_embeddings(data, expected_count):
    """The :batchEmbedContents endpoint returns
    {"embeddings": [{"values": [N floats]}, ...]}. Validate the count.
    Vectors are expected 384-dim (outputDimensionality=384), but the API
    may return the full-length vector instead (e.g. 3072-dim) if it does
    not honour the requested size: in that case truncate to the first 384
    dims. That is exactly what outputDimensionality does server-side —
    gemini-embedding-001 uses Matryoshka Representation Learning, so the
    prefix of a longer vector IS the truncated embedding. A vector
    SHORTER than 384-dim cannot be padded honestly, so that still raises.
    Received dimensions are logged (server logs only) so a mismatch is
    diagnosable."""
    if not isinstance(data, dict) or "embeddings" not in data:
        raise RuntimeError(
            f"Gemini embeddings API error: {str(data)[:200]}"
        )
    embeddings = data["embeddings"]
    # Diagnostic (server logs only): record the shape we actually got —
    # a previous live failure raised here with no visible cause.
    print(
        "[Gemini embeddings] response: "
        f"{len(embeddings)} embeddings, "
        "first vector dims: "
        f"{len(embeddings[0].get('values', [])) if embeddings and isinstance(embeddings[0], dict) else 'n/a'}"
    )
    if len(embeddings) != expected_count:
        raise RuntimeError(
            f"Gemini embeddings API returned {len(embeddings)} embeddings "
            f"for {expected_count} inputs"
        )
    vectors = []
    for emb in embeddings:
        values = emb.get("values") if isinstance(emb, dict) else None
        if values is None:
            raise RuntimeError(
                "Gemini embeddings API returned an embedding with no values"
            )
        if len(values) < EMBEDDING_DIM:
            raise RuntimeError(
                "Gemini embeddings API returned a vector with "
                f"{len(values)} dimensions, expected {EMBEDDING_DIM}"
            )
        if len(values) != EMBEDDING_DIM:
            print(
                f"[Gemini embeddings] truncating {len(values)}-dim vector "
                f"to {EMBEDDING_DIM} dims (Matryoshka prefix)"
            )
        vectors.append(list(map(float, values[:EMBEDDING_DIM])))
    return vectors


def get_embedder():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not set in environment.")
    return GeminiEmbedder(api_key)


def embed_texts(texts: list, embedder) -> list:
    vectors = embedder.encode(texts, show_progress_bar=False, batch_size=32)
    return [list(v) for v in vectors]


def embed_query(query: str, embedder) -> list:
    vector = embedder.encode([query], show_progress_bar=False)
    return list(vector[0])


# ─────────────────────────────────────────────
# PINECONE — direct REST API
# ─────────────────────────────────────────────
class PineconeIndex:
    """Minimal Pinecone data-plane client (upsert / query / delete) over
    the index host returned by describe_index. Mirrors the SDK call
    shapes used by the original code so the port stays 1:1."""

    def __init__(self, host: str, api_key: str):
        # Pinecone's describe_index returns a BARE hostname (no scheme),
        # e.g. "research-papers-xxxx.svc...pinecone.io". httpx refuses a
        # URL without a protocol ("UnsupportedProtocol: Request URL is
        # missing an 'http://' or 'https://' protocol") — this bit the
        # first live indexing call (2026-12-08): embedding succeeded (200)
        # but the upsert never left the function. Always normalise here.
        host = host.rstrip("/")
        if not host.startswith(("http://", "https://")):
            host = "https://" + host
        self.host = host
        self.api_key = api_key

    def _headers(self):
        return {"Api-Key": self.api_key, "Content-Type": "application/json"}

    def upsert(self, vectors):
        resp = _http.post(
            f"{self.host}/vectors/upsert",
            headers=self._headers(),
            json={"vectors": vectors},
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"Pinecone upsert failed ({resp.status_code}): "
                f"{resp.text[:200]}"
            )
        return resp.json()

    def query(self, vector, top_k=5, include_metadata=True, filter=None):
        payload = {
            "vector": vector,
            "topK": top_k,
            "includeMetadata": include_metadata,
        }
        if filter:
            payload["filter"] = filter
        resp = _http.post(
            f"{self.host}/query",
            headers=self._headers(),
            json=payload,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"Pinecone query failed ({resp.status_code}): "
                f"{resp.text[:200]}"
            )
        data = resp.json()
        matches = []
        for m in data.get("matches", []):
            matches.append(SimpleNamespace(
                id=m.get("id", ""),
                score=m.get("score", 0.0),
                metadata=m.get("metadata", {}) or {},
            ))
        return SimpleNamespace(matches=matches)

    def delete(self, ids):
        resp = _http.post(
            f"{self.host}/vectors/delete",
            headers=self._headers(),
            json={"ids": ids},
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"Pinecone delete failed ({resp.status_code}): "
                f"{resp.text[:200]}"
            )
        return resp.json()


def _pinecone_control(method, path, api_key, payload=None):
    resp = _http.request(
        method,
        f"{PINECONE_CONTROL_URL}{path}",
        headers={"Api-Key": api_key, "Content-Type": "application/json"},
        json=payload,
    )
    if resp.status_code not in (200, 201):
        raise RuntimeError(
            f"Pinecone API {method} {path} failed ({resp.status_code}): "
            f"{resp.text[:200]}"
        )
    return resp.json()


def get_pinecone_index(index_name: str = INDEX_NAME):
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise ValueError("PINECONE_API_KEY not set in environment.")

    existing = [i["name"] for i in
                _pinecone_control("GET", "/indexes", api_key).get("indexes", [])]

    if index_name not in existing:
        _pinecone_control("POST", "/indexes", api_key, {
            "name": index_name,
            "dimension": EMBEDDING_DIM,
            "metric": "cosine",
            "spec": {"serverless": {"cloud": "aws", "region": "us-east-1"}},
        })

    # Poll until the index is ready, with a timeout (the original polled
    # forever with time.sleep(1) and no timeout).
    deadline = time.time() + 120
    while True:
        info = _pinecone_control("GET", f"/indexes/{index_name}", api_key)
        if info.get("dimension") != EMBEDDING_DIM:
            # DELIBERATE change from the original: the original DELETED the
            # whole index here and recreated it. That destroys every indexed
            # paper; a serverless function must never do it silently.
            raise ValueError(
                f"Pinecone index '{index_name}' has dimension "
                f"{info.get('dimension')}, expected {EMBEDDING_DIM}. "
                "Refusing to delete/recreate it — fix the index manually."
            )
        if info.get("status", {}).get("ready"):
            return PineconeIndex(info["host"], api_key)
        if time.time() > deadline:
            raise RuntimeError(
                f"Pinecone index '{index_name}' did not become ready "
                "within 120s."
            )
        time.sleep(2)


# ─────────────────────────────────────────────
# CHUNKING / UPSERT / SEARCH — verbatim from the original
# ─────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def upsert_paper(paper_id, paper_title, chunks, embedder, index, batch_size=100):
    vectors = embed_texts(chunks, embedder)
    records = []
    for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
        records.append({
            "id": f"{paper_id}_chunk_{i}",
            "values": vector,
            "metadata": {
                "paper_id": paper_id,
                "paper_title": paper_title,
                "chunk_index": i,
                # NOTE (preserved from the original): metadata text is
                # truncated to the first 1000 characters of each chunk,
                # while a 500-word chunk is typically ~3,000 characters.
                # Retrieved context therefore contains only the first ~1/3
                # of each chunk. Deliberately NOT fixed in this port.
                "text": chunk[:1000],
            }
        })
    total = 0
    for i in range(0, len(records), batch_size):
        index.upsert(vectors=records[i:i+batch_size])
        total += len(records[i:i+batch_size])
    return total


def semantic_search(query, embedder, index, top_k=5, filter_paper_id=None):
    query_vector = embed_query(query, embedder)
    filter_dict = {"paper_id": {"$eq": filter_paper_id}} if filter_paper_id else None
    results = index.query(vector=query_vector, top_k=top_k, include_metadata=True, filter=filter_dict)
    matches = []
    for match in results.matches:
        matches.append({
            "text": match.metadata.get("text", ""),
            "score": round(match.score, 4),
            "paper_title": match.metadata.get("paper_title", "Unknown"),
            "paper_id": match.metadata.get("paper_id", ""),
            "chunk_index": match.metadata.get("chunk_index", 0),
        })
    return matches


def make_paper_id(filename: str) -> str:
    return hashlib.md5(filename.encode()).hexdigest()[:12]


def delete_paper(paper_id, index):
    try:
        results = index.query(vector=[0.0]*384, top_k=1000,
                              filter={"paper_id": {"$eq": paper_id}}, include_metadata=False)
        ids = [m.id for m in results.matches]
        if ids:
            index.delete(ids=ids)
        return len(ids)
    except Exception as e:
        print(f"[Delete error] {e}")
        return 0
