# api/index_paper.py — POST /api/index_paper (pipeline step 3)
# Body: {paper_id, paper_title, chunks}
# Embeds the chunks via Gemini text-embedding-004 (384-dim) and upserts
# them into the Pinecone index "research-papers".
# Returns: {vectors_upserted}
# Needs GEMINI_API_KEY and PINECONE_API_KEY in the environment.
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from http.server import BaseHTTPRequestHandler

from _lib.http import MAX_CHUNKS_PER_INDEX_CALL, read_json, send_error, send_json
from _lib.rag_pipeline import get_embedder, get_pinecone_index, upsert_paper


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        data = read_json(self)
        paper_id = data.get("paper_id")
        paper_title = data.get("paper_title", "")
        chunks = data.get("chunks")
        if not paper_id or not isinstance(chunks, list) or not chunks:
            send_error(self, 400, "paper_id and a non-empty chunks list are required.")
            return
        if len(chunks) > MAX_CHUNKS_PER_INDEX_CALL:
            send_error(self, 400, "Too many chunks in one request.")
            return
        if not all(isinstance(c, str) and c.strip() for c in chunks):
            send_error(self, 400, "All chunks must be non-empty strings.")
            return

        try:
            embedder = get_embedder()
            index = get_pinecone_index("research-papers")
        except ValueError as e:
            # Missing env var (or a wrong-dimension index) — configuration
            # problem, not a client error; message names the missing key.
            send_error(self, 500, f"The search service is not configured: {e}")
            return
        except Exception:
            send_error(self, 500, "The search service is unavailable right now.")
            return

        try:
            count = upsert_paper(
                paper_id=paper_id,
                paper_title=paper_title,
                chunks=chunks,
                embedder=embedder,
                index=index,
            )
        except Exception as e:
            # Server logs only — the client gets the generic message.
            print(f"[index_paper] {type(e).__name__}: {e}")
            send_error(self, 500, "Embedding/indexing failed. Please retry the upload.")
            return
        send_json(self, 200, {"vectors_upserted": count})

    def do_GET(self):
        send_json(self, 200, {"ok": True, "endpoint": "index_paper"})
