# api/status.py — GET /api/status
# Reports which of the three required services are configured, as
# booleans only (never any key material). The frontend uses this to show
# a clear "not configured yet" message instead of a cryptic failure.
# Required env vars: PINECONE_API_KEY, HF_TOKEN, GEMINI_API_KEY.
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
                "hf": bool(os.getenv("HF_TOKEN")),
                "gemini": bool(os.getenv("GEMINI_API_KEY")),
            },
        })
