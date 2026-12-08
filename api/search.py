# api/search.py — POST /api/search
# Body: {paper_id, query, top_k} — top_k in {3, 5, 8, 10}, default 5.
# Embeds the query and returns the top-k matching chunks for this paper.
# Returns: {results: [{text, score, paper_title, paper_id, chunk_index}]}
# Needs GEMINI_API_KEY and PINECONE_API_KEY.
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from http.server import BaseHTTPRequestHandler

from _lib.http import MAX_QUESTION_CHARS, read_json, send_error, send_json
from _lib.rag_pipeline import get_embedder, get_pinecone_index, semantic_search

VALID_TOP_K = (3, 5, 8, 10)


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        data = read_json(self)
        paper_id = data.get("paper_id")
        query = data.get("query", "")
        top_k = data.get("top_k", 5)
        if not paper_id:
            send_error(self, 400, "paper_id is required.")
            return
        if not isinstance(query, str) or not query.strip():
            send_error(self, 400, "A search query is required.")
            return
        if len(query) > MAX_QUESTION_CHARS:
            send_error(self, 400, "Search query is too long (max 1,000 characters).")
            return
        if top_k not in VALID_TOP_K:
            top_k = 5

        try:
            embedder = get_embedder()
            index = get_pinecone_index("research-papers")
        except ValueError as e:
            send_error(self, 500, f"The search service is not configured: {e}")
            return
        except Exception:
            send_error(self, 500, "The search service is unavailable right now.")
            return

        try:
            results = semantic_search(
                query=query,
                embedder=embedder,
                index=index,
                top_k=top_k,
                filter_paper_id=paper_id,
            )
        except Exception:
            send_error(self, 500, "Search failed. Please retry.")
            return
        send_json(self, 200, {"results": results})

    def do_GET(self):
        send_json(self, 200, {"ok": True, "endpoint": "search"})
