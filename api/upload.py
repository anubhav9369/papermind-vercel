# api/upload.py — POST /api/upload (pipeline step 1 + 2)
# Body: multipart PDF upload, raw application/pdf, or JSON {pdf_base64}.
# Parses the PDF (PyMuPDF text + figures) and chunks the text, then
# returns everything the browser needs to drive the remaining steps:
#   {job_id, paper_id, title, filename, word_count, chunk_count,
#    chunks, summary_text, figures}
# The remaining steps run as separate requests so no single serverless
# invocation does the whole pipeline (parse → chunk → embed → upsert →
# summary exceeds the Vercel function timeout for real papers):
#   step 3: POST /api/index_paper  (embed chunks + upsert to Pinecone)
#   step 4: POST /api/summary      (Gemini structured summary)
# PDFs over 4 MB are rejected with a friendly error (Vercel request
# bodies cap at ~4.5 MB) — the UI shows the limit up front.
# NOTE: paper_id is md5(filename)[:12], exactly as in the original
# (filename-only IDs can collide — preserved deliberately).
import base64
import json
import os
import sys
import uuid

sys.path.insert(0, os.path.dirname(__file__))

from http.server import BaseHTTPRequestHandler

from _lib.http import (
    MAX_PDF_BYTES,
    parse_multipart_pdf,
    read_body,
    send_error,
    send_json,
)
from _lib.pdf_parser import figure_to_dict, parse_paper
from _lib.rag_pipeline import chunk_text, make_paper_id


def _get_pdf_and_filename(handler):
    """Return (pdf_bytes, filename, error). Accepts multipart (with an
    optional `filename` field), raw application/pdf, or JSON
    {pdf_base64, filename}."""
    content_type = handler.headers.get("Content-Type", "")
    body = read_body(handler)
    if not body:
        return None, "paper.pdf", "No file uploaded."
    if len(body) > MAX_PDF_BYTES + 1024 * 1024:
        return None, "paper.pdf", "PDF is too large (max 4 MB)."
    if content_type.startswith("multipart/"):
        pdf_bytes, fields = parse_multipart_pdf(handler, body)
        if pdf_bytes is None:
            return None, "paper.pdf", "No PDF file found in the upload."
        if len(pdf_bytes) > MAX_PDF_BYTES:
            return None, "paper.pdf", "PDF is too large (max 4 MB)."
        return pdf_bytes, fields.get("filename") or "paper.pdf", None
    if content_type.startswith("application/pdf"):
        return body, "paper.pdf", None
    try:
        data = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None, "paper.pdf", "Unsupported upload format."
    b64 = data.get("pdf_base64") if isinstance(data, dict) else None
    if not b64:
        return None, "paper.pdf", "No PDF file found in the upload."
    try:
        pdf_bytes = base64.b64decode(b64, validate=True)
    except Exception:
        return None, "paper.pdf", "Invalid base64 PDF data."
    if len(pdf_bytes) > MAX_PDF_BYTES:
        return None, "paper.pdf", "PDF is too large (max 4 MB)."
    return pdf_bytes, data.get("filename") or "paper.pdf", None


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        pdf_bytes, filename, err = _get_pdf_and_filename(self)
        if err:
            send_error(self, 400, err)
            return
        try:
            paper = parse_paper(pdf_bytes, filename)
        except Exception:
            send_error(self, 400, "Could not read that PDF file.")
            return

        chunks = chunk_text(paper.full_text, chunk_size=500, overlap=100)
        summary_text = " ".join(paper.full_text.split()[:3000])
        send_json(self, 200, {
            "job_id": str(uuid.uuid4()),
            "paper_id": make_paper_id(filename),
            "title": paper.title,
            "filename": filename,
            "word_count": paper.word_count,
            "chunk_count": len(chunks),
            "chunks": chunks,
            "summary_text": summary_text,
            "figures": [figure_to_dict(f) for f in paper.figures],
        })

    def do_GET(self):
        send_json(self, 200, {"ok": True, "endpoint": "upload"})
