"""Smoke tests for the PaperMind Vercel port.
Run from the build folder: /tmp/papermind-venv/bin/python -m unittest discover -s tests -v
Covers the ported logic that can be verified without API keys:
PDF parsing, chunking, figure extraction/matching, RAG helpers,
Gemini embedding normalisation (mocked HTTP), Pinecone safety behaviour
(mocked control plane), and the Gemini LLM switch (mocked client).
Nothing here touches the network or any real API key.
"""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "api"))

from _lib import llm_qa, pdf_parser, rag_pipeline  # noqa: E402


def make_test_pdf():
    """Build a small 2-page PDF with PyMuPDF: text with a figure
    caption on page 1, and a 300x200 red image on page 2."""
    import fitz

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text(
        (72, 72),
        "A Hybrid Quantum Graph Neural Network for Brain Tumor Classification\n"
        "Abstract\n"
        "We propose a hybrid architecture combining classical graph convolutional\n"
        "networks with quantum circuits for MRI tumor classification.\n"
        "Fig. 1: Architecture of the hybrid quantum graph neural network\n"
        "Introduction\n"
        "The methodology builds on graph neural networks and quantum encoding.\n"
        "Results show accuracy improvements over classical baselines.\n"
        "Conclusion\n"
        "The proposed method works well on the brain tumor dataset.\n",
        fontsize=11,
    )
    page2 = doc.new_page(width=595, height=842)
    page2.insert_text((72, 72), "See Fig. 1 for the architecture diagram.", fontsize=11)
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 300, 200))
    pix.set_rect(pix.irect, (200, 30, 40))  # solid-ish red block
    page2.insert_image(fitz.Rect(72, 100, 372, 300), pixmap=pix)
    data = doc.tobytes()
    doc.close()
    return data


class TestChunking(unittest.TestCase):
    def test_500_100_overlap_counts(self):
        text = " ".join(f"w{i}" for i in range(1000))
        chunks = rag_pipeline.chunk_text(text, chunk_size=500, overlap=100)
        self.assertEqual(len(chunks), 3)  # starts 0, 400, 800
        self.assertEqual(len(chunks[0].split()), 500)
        self.assertEqual(len(chunks[1].split()), 500)
        self.assertEqual(len(chunks[2].split()), 200)
        # overlap: chunk 2 starts with w400
        self.assertTrue(chunks[1].startswith("w400"))

    def test_empty_text(self):
        self.assertEqual(rag_pipeline.chunk_text(""), [])
        self.assertEqual(rag_pipeline.chunk_text("   "), [])


class TestPdfParsing(unittest.TestCase):
    def test_parse_paper(self):
        pdf = make_test_pdf()
        paper = pdf_parser.parse_paper(pdf, "test_paper.pdf")
        self.assertIn("Hybrid Quantum Graph", paper.title)
        self.assertGreater(paper.word_count, 40)
        self.assertIn("Abstract", paper.sections)
        self.assertIn("Methodology", paper.sections)

    def test_figure_extraction_and_caption(self):
        pdf = make_test_pdf()
        paper = pdf_parser.parse_paper(pdf, "test_paper.pdf")
        self.assertGreaterEqual(len(paper.figures), 1)
        fig = paper.figures[0]
        self.assertEqual(fig.fig_number, "1")
        self.assertIn("Architecture", fig.caption)
        self.assertTrue(len(fig.image_base64) > 100)

    def test_caption_regex(self):
        text = "Some text.\nFig. 3 — Architecture of classical GCN\nMore text.\nFigure 4: Hybrid quantum circuit design\n"
        caps = pdf_parser.extract_figure_captions(text)
        self.assertEqual(caps["3"], "Architecture of classical GCN")
        self.assertEqual(caps["4"], "Hybrid quantum circuit design")

    def test_title_fallback(self):
        self.assertEqual(
            pdf_parser.detect_title("short", "my_cool_paper.pdf"), "My Cool Paper"
        )


class TestFigureMatching(unittest.TestCase):
    def _fig(self, num, caption):
        return pdf_parser.Figure(
            fig_number=num, fig_label=f"Fig. {num}", caption=caption,
            image_base64="x", page=1,
        )

    def test_architecture_question_matches_architecture_figure(self):
        figs = [
            self._fig("1", "Architecture of the hybrid quantum graph neural network"),
            self._fig("2", "Confusion matrix on the brain tumor test set"),
        ]
        out = pdf_parser.find_relevant_figures(
            "What is the model architecture?", figs, top_k=2)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].fig_number, "1")

    def test_no_match_returns_empty(self):
        figs = [self._fig("1", "Confusion matrix on the brain tumor test set")]
        out = pdf_parser.find_relevant_figures("What is the loss function?", figs)
        self.assertEqual(out, [])

    def test_stop_words_only_returns_empty(self):
        figs = [self._fig("1", "Architecture diagram")]
        self.assertEqual(pdf_parser.find_relevant_figures("What is the?", figs), [])


class TestPaperId(unittest.TestCase):
    def test_deterministic_12_hex(self):
        pid = rag_pipeline.make_paper_id("paper.pdf")
        self.assertEqual(len(pid), 12)
        self.assertEqual(pid, rag_pipeline.make_paper_id("paper.pdf"))
        int(pid, 16)  # hex
        self.assertNotEqual(pid, rag_pipeline.make_paper_id("other.pdf"))


class TestUpsertAndSearch(unittest.TestCase):
    def test_metadata_truncated_to_1000_chars(self):
        # Preserved original behaviour: stored chunk text is chunk[:1000].
        class FakeEmbedder:
            def encode(self, texts, show_progress_bar=False, batch_size=32):
                return [[0.1] * 384 for _ in texts]

        class FakeIndex:
            def __init__(self):
                self.upserted = []

            def upsert(self, vectors):
                self.upserted.extend(vectors)

        chunk = "x" * 3000
        idx = FakeIndex()
        n = rag_pipeline.upsert_paper("abc123", "T", [chunk], FakeEmbedder(), idx)
        self.assertEqual(n, 1)
        self.assertEqual(len(idx.upserted[0]["metadata"]["text"]), 1000)
        self.assertEqual(idx.upserted[0]["id"], "abc123_chunk_0")
        self.assertEqual(len(idx.upserted[0]["values"]), 384)

    def test_semantic_search_rounds_scores(self):
        class FakeEmbedder:
            def encode(self, texts, show_progress_bar=False, batch_size=32):
                return [[0.1] * 384 for _ in texts]

        class FakeIndex:
            def query(self, vector, top_k=5, include_metadata=True, filter=None):
                self.seen_filter = filter
                return SimpleNamespace(matches=[
                    SimpleNamespace(
                        score=0.87654321,
                        metadata={"text": "chunk text", "paper_title": "T",
                                  "paper_id": "abc123", "chunk_index": 2},
                    )
                ])

        idx = FakeIndex()
        out = rag_pipeline.semantic_search(
            "q", FakeEmbedder(), idx, top_k=5, filter_paper_id="abc123")
        self.assertEqual(out[0]["score"], 0.8765)
        self.assertEqual(out[0]["chunk_index"], 2)
        self.assertEqual(idx.seen_filter, {"paper_id": {"$eq": "abc123"}})


class TestGeminiEmbedder(unittest.TestCase):
    def _gemini_resp(self, vectors):
        return {"embeddings": [{"values": v} for v in vectors]}

    def test_normalise_batch_and_count(self):
        out = rag_pipeline._normalise_embeddings(
            self._gemini_resp([[0.1] * 384, [0.2] * 384]), 2)
        self.assertEqual(len(out), 2)
        self.assertEqual(len(out[0]), 384)
        self.assertEqual(len(out[1]), 384)

    def test_normalise_truncates_longer_vector_to_384(self):
        # Matryoshka prefix truncation: a 768-dim vector is cut to its
        # first 384 dims (exactly what outputDimensionality does).
        out = rag_pipeline._normalise_embeddings(
            self._gemini_resp([[0.1] * 768]), 1)
        self.assertEqual(len(out), 1)
        self.assertEqual(len(out[0]), 384)
        self.assertEqual(out[0], [0.1] * 384)

    def test_normalise_rejects_shorter_vector(self):
        # A vector shorter than 384 cannot be padded honestly.
        with self.assertRaises(RuntimeError):
            rag_pipeline._normalise_embeddings(
                self._gemini_resp([[0.1] * 128]), 1)

    def test_normalise_rejects_wrong_count(self):
        with self.assertRaises(RuntimeError):
            rag_pipeline._normalise_embeddings(
                self._gemini_resp([[0.1] * 384]), 2)

    def test_normalise_error_dict_raises(self):
        with self.assertRaises(RuntimeError):
            rag_pipeline._normalise_embeddings({"error": "nope"}, 1)

    def test_encode_batch_retries_503_then_succeeds(self):
        calls = {"n": 0}

        class Resp:
            def __init__(self, status, data):
                self.status_code = status
                self._data = data
                self.text = str(data)

            def json(self):
                return self._data

        def fake_post(*a, **k):
            calls["n"] += 1
            if calls["n"] < 3:
                return Resp(503, {"error": "loading"})
            return Resp(200, self._gemini_resp([[0.5] * 384]))

        emb = rag_pipeline.GeminiEmbedder("fake-key")
        with mock.patch.object(rag_pipeline, "_http") as fake_http, \
                mock.patch.object(rag_pipeline.time, "sleep", lambda s: None):
            fake_http.post.side_effect = fake_post
            out = emb.encode(["hello world"])
        self.assertEqual(calls["n"], 3)
        self.assertEqual(out, [[0.5] * 384])
        self.assertEqual(len(out[0]), 384)

    def test_encode_uses_batch_endpoint_and_384_dim(self):
        seen = {}
        payload = {"embeddings": [{"values": [0.25] * 384},
                                   {"values": [0.75] * 384}]}

        class Resp:
            status_code = 200
            text = "ok"

            def json(self):
                return payload

        def fake_post(url, headers=None, json=None):
            seen["url"] = url
            seen["headers"] = headers
            seen["json"] = json
            return Resp()

        emb = rag_pipeline.GeminiEmbedder("fake-key")
        with mock.patch.object(rag_pipeline, "_http") as fake_http:
            fake_http.post.side_effect = fake_post
            out = emb.encode(["one", "two"])
        self.assertIn("gemini-embedding-001:batchEmbedContents", seen["url"])
        self.assertEqual(seen["headers"]["x-goog-api-key"], "fake-key")
        reqs = seen["json"]["requests"]
        self.assertEqual(len(reqs), 2)
        self.assertEqual(reqs[0]["model"], "models/gemini-embedding-001")
        self.assertEqual(reqs[0]["outputDimensionality"], 384)
        self.assertEqual(reqs[0]["content"]["parts"], [{"text": "one"}])
        self.assertEqual(len(out), 2)
        self.assertTrue(all(len(v) == 384 for v in out))

    def test_encode_non_retryable_error_raises(self):
        class Resp:
            status_code = 402
            text = "Payment Required"

            def json(self):
                return {}

        emb = rag_pipeline.GeminiEmbedder("fake-key")
        with mock.patch.object(rag_pipeline, "_http") as fake_http:
            fake_http.post.return_value = Resp()
            with self.assertRaises(RuntimeError) as ctx:
                emb.encode(["hello"])
        self.assertIn("402", str(ctx.exception))

    def test_get_embedder_requires_gemini_key(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                rag_pipeline.get_embedder()

    def test_get_embedder_uses_gemini_key(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}):
            emb = rag_pipeline.get_embedder()
        self.assertIsInstance(emb, rag_pipeline.GeminiEmbedder)


class TestPineconeIndexHost(unittest.TestCase):
    def test_bare_hostname_gets_https_prepended(self):
        # Regression test: describe_index returns a bare hostname; the
        # first live indexing call failed with httpx UnsupportedProtocol
        # because upsert built a schemeless URL.
        idx = rag_pipeline.PineconeIndex(
            "research-papers-abc123.svc.us-east-1.pinecone.io", "k")
        self.assertTrue(idx.host.startswith("https://"))

        seen = {}

        class Resp:
            status_code = 200
            text = "ok"

            def json(self):
                return {"upsertedCount": 1}

        def fake_post(url, headers=None, json=None):
            seen["url"] = url
            return Resp()

        with mock.patch.object(rag_pipeline, "_http") as fake_http:
            fake_http.post.side_effect = fake_post
            idx.upsert(vectors=[{"id": "a", "values": [0.1] * 384}])
        self.assertEqual(
            seen["url"],
            "https://research-papers-abc123.svc.us-east-1.pinecone.io"
            "/vectors/upsert")

    def test_host_with_scheme_left_alone(self):
        idx = rag_pipeline.PineconeIndex("https://x.pinecone.io/", "k")
        self.assertEqual(idx.host, "https://x.pinecone.io")


class TestPineconeSafety(unittest.TestCase):
    def test_wrong_dimension_refuses_instead_of_deleting(self):
        # The original DELETED the whole index on dimension mismatch.
        # The port must raise instead — and never call delete.
        def fake_control(method, path, api_key, payload=None):
            if method == "GET" and path == "/indexes":
                return {"indexes": [{"name": "research-papers"}]}
            if method == "GET":
                return {"name": "research-papers", "dimension": 1536,
                        "host": "https://x.pinecone.io", "status": {"ready": True}}
            raise AssertionError(f"unexpected call {method} {path}")

        with mock.patch.object(rag_pipeline, "_pinecone_control",
                               side_effect=fake_control), \
                mock.patch.dict(os.environ, {"PINECONE_API_KEY": "k"}):
            with self.assertRaises(ValueError):
                rag_pipeline.get_pinecone_index("research-papers")

    def test_ready_poll_timeout(self):
        def fake_control(method, path, api_key, payload=None):
            if method == "GET" and path == "/indexes":
                return {"indexes": [{"name": "research-papers"}]}
            return {"name": "research-papers", "dimension": 384,
                    "host": "https://x.pinecone.io", "status": {"ready": False}}

        with mock.patch.object(rag_pipeline, "_pinecone_control",
                               side_effect=fake_control), \
                mock.patch.dict(os.environ, {"PINECONE_API_KEY": "k"}), \
                mock.patch.object(rag_pipeline.time, "time",
                                  side_effect=[0, 0, 200, 200]):
            with self.assertRaises(RuntimeError):
                rag_pipeline.get_pinecone_index("research-papers")


class TestLlmQa(unittest.TestCase):
    def _mock_client(self, content='{"one_liner": "x"}', model_seen=None):
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=20)
        msg = SimpleNamespace(content=content)
        choice = SimpleNamespace(message=msg)
        resp = SimpleNamespace(choices=[choice], usage=usage)

        class Completions:
            def create(self, **kwargs):
                if model_seen is not None:
                    model_seen.append(kwargs.get("model"))
                return resp

        class Client:
            def __init__(self):
                self.chat = SimpleNamespace(completions=Completions())

        return Client()

    def test_answer_question_uses_gemini_model(self):
        seen = []
        client = self._mock_client("An answer.", seen)
        chunks = [{"text": "context words here", "score": 0.9,
                   "paper_title": "T", "paper_id": "p", "chunk_index": 0}]
        out = llm_qa.answer_question("What?", chunks, client)
        self.assertEqual(out.answer, "An answer.")
        self.assertEqual(out.tokens_in, 10)
        self.assertEqual(out.tokens_out, 20)
        self.assertEqual(seen, ["gemini-3.5-flash-lite"])
        self.assertEqual(out.model, "gemini-3.5-flash-lite")

    def test_build_context_caps_at_3000_words(self):
        chunks = [
            {"text": "a " * 2000, "score": 0.9, "paper_title": "T",
             "paper_id": "p", "chunk_index": 0},
            {"text": "b " * 2000, "score": 0.8, "paper_title": "T",
             "paper_id": "p", "chunk_index": 1},
        ]
        ctx = llm_qa.build_context(chunks, max_tokens=3000)
        self.assertIn("[Source 1", ctx)
        self.assertNotIn("[Source 2", ctx)
        # sorted by score desc
        self.assertLess(ctx.index("a"), ctx.index("---") if "---" in ctx else len(ctx))

    def test_summary_fallback_on_api_failure(self):
        class BadCompletions:
            def create(self, **kwargs):
                raise RuntimeError("boom")

        class BadClient:
            def __init__(self):
                self.chat = SimpleNamespace(completions=BadCompletions())

        out = llm_qa.generate_paper_summary("some paper text", BadClient())
        self.assertEqual(out["one_liner"], "Summary unavailable")
        self.assertEqual(out["difficulty"], "Unknown")
        self.assertEqual(out["key_findings"], [])

    def test_summary_parses_json(self):
        client = self._mock_client(
            '```json\n{"one_liner": "Does X", "difficulty": "Beginner"}\n```')
        out = llm_qa.generate_paper_summary("text", client)
        self.assertEqual(out["one_liner"], "Does X")
        self.assertEqual(out["difficulty"], "Beginner")

    def test_make_llm_client_requires_key(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                llm_qa.make_llm_client()


class TestNoRetiredReferences(unittest.TestCase):
    def test_no_groq_or_llama_in_built_code(self):
        root = os.path.join(os.path.dirname(__file__), "..")
        offenders = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames
                           if d not in ("node_modules", ".next", "__pycache__")]
            for fn in filenames:
                if fn.endswith((".py", ".ts", ".tsx", ".json", ".md")):
                    p = os.path.join(dirpath, fn)
                    with open(p, encoding="utf-8", errors="ignore") as f:
                        text = f.read()
                    for bad in ("groq", "llama-3.1", "llama 3.1"):
                        if bad in text.lower() and "Groq retired" not in text \
                                and "Switched from Groq" not in text:
                            offenders.append(f"{p}: {bad}")
        # Allow historical mentions in BUILD_LOG/README only if they say
        # "retired"/"switched"; code files must be clean.
        code_offenders = [o for o in offenders
                          if not o.split(":")[0].endswith((".md",))]
        self.assertEqual(code_offenders, [])


if __name__ == "__main__":
    unittest.main()
