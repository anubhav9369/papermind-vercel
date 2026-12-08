# api/status.py — GET /api/status
# Reports which of the two required services are configured, as
# booleans only (never any key material). The frontend uses this to show
# a clear "not configured yet" message instead of a cryptic failure.
# Required env vars: PINECONE_API_KEY, GEMINI_API_KEY. Embeddings run on
# the same GEMINI_API_KEY as the LLM (text-embedding-004) — the old
# HF_TOKEN is no longer read anywhere, so there is no "hf" flag anymore.
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from http.server import BaseHTTPRequestHandler

from _lib.http import send_json


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        send_json(self, 200, {
            "ok": True,
            "configured": {
                "pinecone": bool(os.getenv("PINECONE_API_KEY")),
                "gemini": bool(os.getenv("GEMINI_API_KEY")),
            },
        })
