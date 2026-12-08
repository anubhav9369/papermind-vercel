# api/summary.py — POST /api/summary (pipeline step 4)
# Body: {paper_text} — the first 3000 words of the paper (the frontend
# sends summary_text from /api/upload; the function also truncates).
# Returns: {summary} — the structured dict from generate_paper_summary
# (title_detected, one_liner, problem, approach, key_findings,
# limitations, keywords, difficulty, field). On LLM failure the
# original's silent placeholder dict is returned, unchanged.
# Needs GEMINI_API_KEY in the environment.
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from http.server import BaseHTTPRequestHandler

from _lib.http import read_json, send_error, send_json
from _lib.llm_qa import generate_paper_summary, make_llm_client


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        data = read_json(self)
        paper_text = data.get("paper_text", "")
        if not isinstance(paper_text, str) or not paper_text.strip():
            send_error(self, 400, "paper_text is required.")
            return
        if len(paper_text) > 200_000:
            send_error(self, 400, "paper_text is too long.")
            return

        try:
            client = make_llm_client()
        except Exception:
            send_error(self, 500, "The AI service is not configured.")
            return

        summary = generate_paper_summary(paper_text, client)
        send_json(self, 200, {"summary": summary})

    def do_GET(self):
        send_json(self, 200, {"ok": True, "endpoint": "summary"})
