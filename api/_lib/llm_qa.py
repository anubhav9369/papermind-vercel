# api/_lib/llm_qa.py — LLM Question Answering with RAG Context
#
# Port of src/llm_qa.py from anubhav9369/Research-Paper-QA.
# ONE change: the LLM client. Groq retired llama-3.1-8b-instant on
# 2026-08-16, so the model is now Gemini gemini-3.5-flash-lite via
# Google's OpenAI-compatible endpoint — the same pattern as the ResumeAI
# build (make_llm_client reads GEMINI_API_KEY server-side only).
# Everything else is verbatim: SYSTEM_PROMPT, build_context (3000-word
# cap), answer_question (temperature 0.2, max_tokens 1000),
# generate_paper_summary (temperature 0.1, max_tokens 800, first 3000
# words, silent placeholder fallback on any failure).
import json
import os
import time
from dataclasses import dataclass

import httpx
import openai

MODEL = "gemini-3.5-flash-lite"


@dataclass
class QAResponse:
    answer: str
    sources: list[dict]
    tokens_in: int
    tokens_out: int
    latency_ms: float
    model: str


# ─────────────────────────────────────────────
# LLM CLIENT — Gemini via OpenAI-compatible endpoint
# ─────────────────────────────────────────────
def make_llm_client() -> openai.OpenAI:
    """OpenAI SDK pointed at Google's Gemini OpenAI-compatible endpoint.

    Key read server-side only from GEMINI_API_KEY — the same key the
    ResumeAI and MediSimplify apps use. (Switched from Groq 2026-12-08:
    Groq retired llama-3.1-8b-instant on 2026-08-16, so every Groq call
    404'd.)
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    # trust_env=False: the OpenAI client must not pick up host proxy
    # variables — a malformed NO_PROXY entry (e.g. bracketed IPv6) makes
    # httpx raise InvalidURL at client construction, which would drop
    # the request instead of returning a clean error.
    return openai.OpenAI(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key=api_key,
        http_client=httpx.Client(trust_env=False, timeout=30.0),
    )


# Backwards-compat alias (the original function name).
get_groq_client = make_llm_client


# ─────────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert AI research assistant specializing in analyzing academic papers.

You answer questions based STRICTLY on the provided context from the research paper(s).

RULES:
1. Only use information from the provided context — never fabricate or assume facts.
2. If the answer is not in the context, say: "This information is not covered in the provided paper sections."
3. Always be specific — cite actual details, numbers, and findings from the paper.
4. Structure your answers clearly:
   - Start with a direct answer
   - Follow with supporting evidence from the paper
   - End with your analytical insight if relevant
5. For technical questions, explain concepts clearly without oversimplifying.
6. If asked to compare or summarize, be comprehensive but concise.

You are talking to a researcher who wants deep, accurate insights — not surface-level summaries.
"""


# ─────────────────────────────────────────────
# BUILD CONTEXT FROM RETRIEVED CHUNKS
# ─────────────────────────────────────────────
def build_context(retrieved_chunks: list[dict], max_tokens: int = 3000) -> str:
    """
    Build a clean context string from retrieved chunks.
    Deduplicates and orders by relevance score.
    """
    # Sort by score descending
    sorted_chunks = sorted(retrieved_chunks, key=lambda x: x["score"], reverse=True)

    context_parts = []
    total_words = 0

    for i, chunk in enumerate(sorted_chunks):
        text = chunk["text"].strip()
        words = len(text.split())

        if total_words + words > max_tokens:
            break

        context_parts.append(
            f"[Source {i+1} | Paper: {chunk['paper_title']} | Relevance: {chunk['score']}]\n{text}"
        )
        total_words += words

    return "\n\n---\n\n".join(context_parts)


# ─────────────────────────────────────────────
# MAIN QA FUNCTION
# ─────────────────────────────────────────────
def answer_question(
    question: str,
    retrieved_chunks: list[dict],
    client: openai.OpenAI,
    model: str = MODEL
) -> QAResponse:
    """
    Generate an answer using RAG context + LLM.
    """
    context = build_context(retrieved_chunks)

    user_message = f"""Based on the following context from the research paper(s), answer this question:

QUESTION: {question}

CONTEXT:
{context}

Provide a detailed, accurate answer based strictly on the context above."""

    start = time.time()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ],
        temperature=0.2,
        max_tokens=1000,
    )
    latency_ms = (time.time() - start) * 1000

    answer = response.choices[0].message.content.strip()
    usage = response.usage

    return QAResponse(
        answer=answer,
        sources=retrieved_chunks,
        tokens_in=usage.prompt_tokens,
        tokens_out=usage.completion_tokens,
        latency_ms=latency_ms,
        model=model
    )


# ─────────────────────────────────────────────
# PAPER SUMMARY GENERATOR
# ─────────────────────────────────────────────
def generate_paper_summary(paper_text: str, client: openai.OpenAI) -> dict:
    """Generate structured summary of a research paper."""
    prompt = f"""Analyze this research paper and return a JSON object with these exact keys:
{{
  "title_detected": "paper title if you can detect it",
  "one_liner": "one sentence describing what this paper does",
  "problem": "what problem does this paper solve",
  "approach": "what method/approach do they use",
  "key_findings": ["finding 1", "finding 2", "finding 3"],
  "limitations": ["limitation 1", "limitation 2"],
  "keywords": ["keyword1", "keyword2", "keyword3", "keyword4", "keyword5"],
  "difficulty": "Beginner / Intermediate / Advanced",
  "field": "e.g. NLP, Computer Vision, Reinforcement Learning, etc."
}}

Return ONLY valid JSON. No markdown, no explanation.

Paper text (first 3000 words):
{" ".join(paper_text.split()[:3000])}"""

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are an expert at analyzing research papers. Return only valid JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=800,
        )
        raw = response.choices[0].message.content.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        return json.loads(raw)
    except Exception as e:
        # Preserved from the original: on any failure (bad JSON, API
        # error) silently return a placeholder dict — the UI then shows
        # an empty overview with no error.
        return {
            "title_detected": "Unknown",
            "one_liner": "Summary unavailable",
            "problem": "",
            "approach": "",
            "key_findings": [],
            "limitations": [],
            "keywords": [],
            "difficulty": "Unknown",
            "field": "Unknown"
        }
