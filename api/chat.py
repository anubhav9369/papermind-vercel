# api/chat.py — POST /api/chat
# Body: {paper_id, question}
# Embeds the question (HF Inference API), retrieves the top-5 chunks for
# this paper from Pinecone, and answers with Gemini 3.5 Flash-Lite.
# Returns: {answer, sources, tokens_in, tokens_out, latency_ms, model}
# Figure matching is done in the browser (figures live in browser state,
# exactly as the original kept them in Streamlit session state).
# Needs HF_TOKEN, PINECONE_API_KEY and GEMINI_API_KEY.
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from http.server import BaseHTTPRequestHandler

from _lib.http import MAX_QUESTION_CHARS, read_json, send_error, send_json
from _lib.llm_qa import answer_question, make_llm_client
from _lib.rag_pipeline import get_embedder, get_pinecone_index, semantic_search


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        data = read_json(self)
        paper_id = data.get("paper_id")
        question = data.get("question", "")
        if not paper_id:
            send_error(self, 400, "paper_id is required.")
            return
        if not isinstance(question, str) or not question.strip():
            send_error(self, 400, "A question is required.")
            return
        if len(question) > MAX_QUESTION_CHARS:
            send_error(self, 400, "Question is too long (max 1,000 characters).")
            return

        try:
            embedder = get_embedder()
            index = get_pinecone_index("research-papers")
            client = make_llm_client()
        except ValueError as e:
            send_error(self, 500, f"A service is not configured: {e}")
            return
        except Exception:
            send_error(self, 500, "A service is unavailable right now.")
            return

        try:
            chunks = semantic_search(
                query=question,
                embedder=embedder,
                index=index,
                top_k=5,
                filter_paper_id=paper_id,
            )
            response = answer_question(
                question=question,
                retrieved_chunks=chunks,
                client=client,
            )
        except Exception:
            send_error(self, 500, "Could not generate an answer. Please retry.")
            return

        send_json(self, 200, {
            "answer": response.answer,
            "sources": response.sources,
            "tokens_in": response.tokens_in,
            "tokens_out": response.tokens_out,
            "latency_ms": response.latency_ms,
            "model": response.model,
        })

    def do_GET(self):
        send_json(self, 200, {"ok": True, "endpoint": "chat"})
