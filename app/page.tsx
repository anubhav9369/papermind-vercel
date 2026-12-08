"use client";

import { useEffect, useRef, useState } from "react";
import { findRelevantFigures, type Figure } from "./lib/figures";

const MAX_PDF_BYTES = 4 * 1024 * 1024; // 4 MB — Vercel request bodies cap at ~4.5 MB

interface PaperSummary {
  title_detected?: string;
  one_liner?: string;
  problem?: string;
  approach?: string;
  key_findings?: string[];
  limitations?: string[];
  keywords?: string[];
  difficulty?: string;
  field?: string;
}

interface SourceChunk {
  text: string;
  score: number;
  paper_title: string;
  paper_id: string;
  chunk_index: number;
}

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  sources?: SourceChunk[];
  matchedFigures?: Figure[];
  meta?: { latency_ms: number; tokens_in: number; tokens_out: number };
}

interface PaperState {
  paper_id: string;
  title: string;
  filename: string;
  word_count: number;
  chunk_count: number;
  vectors_upserted: number;
  summary: PaperSummary;
  figures: Figure[];
}

interface ServiceStatus {
  pinecone: boolean;
  hf: boolean;
  gemini: boolean;
}

const SUGGESTIONS = [
  "What problem does this paper solve?",
  "What is the main methodology or approach?",
  "What are the key results and findings?",
  "What datasets were used for evaluation?",
  "What are the limitations of this work?",
  "How does this compare to previous approaches?",
];

const FLOW_STEPS = [
  { icon: "📄", title: "1. Parse", desc: "PDF text + figures extracted with PyMuPDF" },
  { icon: "✂️", title: "2. Chunk", desc: "Text split into 500-word overlapping chunks" },
  { icon: "🧠", title: "3. Embed", desc: "Each chunk embedded into 384-dim vector" },
  { icon: "🔍", title: "4. Retrieve", desc: "Query finds top-K chunks + matching figures" },
];

const PIPELINE_STEPS = [
  "📄 Extracting text and figures from PDF...",
  "✂️ Chunking words...",
  "🧠 Generating embeddings for chunks...",
  "📊 Generating paper summary...",
];

function diffClass(diff: string): string {
  const d = (diff || "").toLowerCase();
  if (d === "beginner") return "diff-beginner";
  if (d === "intermediate") return "diff-intermediate";
  if (d === "advanced") return "diff-advanced";
  return "diff-unknown";
}

async function postJson(url: string, body: unknown) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

export default function Home() {
  const [status, setStatus] = useState<ServiceStatus | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [processing, setProcessing] = useState(false);
  const [step, setStep] = useState(0); // 1..4 while processing
  const [error, setError] = useState<string | null>(null);
  const [paper, setPaper] = useState<PaperState | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [chatInput, setChatInput] = useState("");
  const [chatBusy, setChatBusy] = useState(false);
  const [tab, setTab] = useState<"chat" | "figures" | "search" | "stats">("chat");
  const [searchQuery, setSearchQuery] = useState("");
  const [searchTopK, setSearchTopK] = useState(5);
  const [searchResults, setSearchResults] = useState<SourceChunk[]>([]);
  const [searchBusy, setSearchBusy] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const chatEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    fetch("/api/status")
      .then((r) => r.json())
      .then((d) => setStatus(d.configured as ServiceStatus))
      .catch(() => setStatus(null));
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, chatBusy]);

  const servicesReady = status ? status.pinecone && status.hf && status.gemini : null;

  async function processPaper() {
    if (!file || processing) return;
    if (file.size > MAX_PDF_BYTES) {
      setError("That PDF is over 4 MB. Vercel request bodies cap at ~4.5 MB, so larger papers can't be uploaded here — please use a smaller PDF.");
      return;
    }
    setError(null);
    setProcessing(true);
    try {
      // Step 1+2: parse + chunk (one short request)
      setStep(1);
      const form = new FormData();
      form.append("file", file);
      form.append("filename", file.name);
      const upRes = await fetch("/api/upload", { method: "POST", body: form });
      const up = await upRes.json().catch(() => ({}));
      if (!upRes.ok) throw new Error(up.error || `Upload failed (${upRes.status})`);

      // Step 3: embed + upsert (its own request — the long step)
      setStep(3);
      const indexed = await postJson("/api/index_paper", {
        paper_id: up.paper_id,
        paper_title: up.title,
        chunks: up.chunks,
      });

      // Step 4: summary
      setStep(4);
      const summed = await postJson("/api/summary", { paper_text: up.summary_text });

      setPaper({
        paper_id: up.paper_id,
        title: up.title,
        filename: up.filename,
        word_count: up.word_count,
        chunk_count: up.chunk_count,
        vectors_upserted: indexed.vectors_upserted,
        summary: summed.summary || {},
        figures: (up.figures || []) as Figure[],
      });
      setMessages([]);
      setTab("chat");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Processing failed.");
    } finally {
      setProcessing(false);
      setStep(0);
    }
  }

  async function askQuestion(question: string) {
    const q = question.trim();
    if (!q || !paper || chatBusy) return;
    setChatInput("");
    setMessages((m) => [...m, { role: "user", content: q }]);
    setChatBusy(true);
    try {
      const data = await postJson("/api/chat", { paper_id: paper.paper_id, question: q });
      const matched = findRelevantFigures(q, paper.figures, 2);
      setMessages((m) => [
        ...m,
        {
          role: "assistant",
          content: data.answer,
          sources: data.sources,
          matchedFigures: matched,
          meta: {
            latency_ms: data.latency_ms,
            tokens_in: data.tokens_in,
            tokens_out: data.tokens_out,
          },
        },
      ]);
    } catch (e) {
      setMessages((m) => [
        ...m,
        {
          role: "assistant",
          content: e instanceof Error ? `Error: ${e.message}` : "Error: could not generate an answer.",
        },
      ]);
    } finally {
      setChatBusy(false);
    }
  }

  async function runSearch() {
    const q = searchQuery.trim();
    if (!q || !paper || searchBusy) return;
    setSearchBusy(true);
    try {
      const data = await postJson("/api/search", {
        paper_id: paper.paper_id,
        query: q,
        top_k: searchTopK,
      });
      setSearchResults(data.results || []);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Search failed.");
      setSearchResults([]);
    } finally {
      setSearchBusy(false);
    }
  }

  function resetAll() {
    setPaper(null);
    setMessages([]);
    setFile(null);
    setError(null);
    setSearchQuery("");
    setSearchResults([]);
    setTab("chat");
  }

  const summary = paper?.summary || {};
  const figures = paper?.figures || [];

  return (
    <div>
      <div className="navbar">
        <div className="nav-logo">
          <span style={{ fontSize: 22 }}>📚</span>
          <span>
            Paper<span style={{ color: "#3b82f6" }}>Mind</span>
          </span>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <span className="nav-pill">RAG · GEMINI 3.5 FLASH-LITE</span>
        </div>
      </div>

      <div style={{ maxWidth: 1100, margin: "0 auto", padding: "0 24px 48px 24px" }}>
        <div style={{ height: 24 }} />

        {servicesReady === false && (
          <div className="alert-info" style={{ marginBottom: 16 }}>
            Some services are not configured yet on this deployment
            {status && (
              <>
                {" — "}
                {!status.pinecone && "Pinecone "}
                {!status.hf && "Hugging Face "}
                {!status.gemini && "Gemini "}
                API key{!status.pinecone && !status.hf && !status.gemini ? "s are" : " is"} missing
                in Vercel environment variables. Uploads and chat will fail until they are added.
              </>
            )}
          </div>
        )}

        {!paper && (
          <>
            <div style={{ textAlign: "center", padding: "28px 0 36px 0" }}>
              <div style={{ fontSize: 12, color: "#3b82f6", fontWeight: 700, letterSpacing: 2.5, textTransform: "uppercase", marginBottom: 14 }}>
                Retrieval Augmented Generation
              </div>
              <h1 style={{ fontSize: 44, fontWeight: 700, color: "#f1f5f9", margin: "0 0 14px 0", lineHeight: 1.15, letterSpacing: -0.8 }}>
                Ask Anything About<br />
                <span style={{ background: "linear-gradient(135deg,#3b82f6,#8b5cf6)", WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent" }}>
                  Any Research Paper
                </span>
              </h1>
              <p style={{ color: "#475569", fontSize: 16, maxWidth: 500, margin: "0 auto", lineHeight: 1.6 }}>
                Upload a PDF → chunks get embedded into Pinecone →
                your questions retrieve the most relevant sections →
                Gemini 3.5 Flash-Lite generates precise answers with figures from the paper.
              </p>
            </div>

            <div style={{ maxWidth: 560, margin: "0 auto" }}>
              <span className="sec-label">📄 Upload Research Paper</span>
              <div className="file-drop" onClick={() => !processing && fileRef.current?.click()}>
                <input
                  ref={fileRef}
                  type="file"
                  accept=".pdf,application/pdf"
                  style={{ display: "none" }}
                  onChange={(e) => {
                    const f = e.target.files?.[0] || null;
                    setFile(f);
                    setError(null);
                  }}
                />
                {file ? (
                  <div style={{ fontSize: 14, color: "#e2e8f0" }}>
                    📄 {file.name} · {(file.size / 1024 / 1024).toFixed(2)} MB
                  </div>
                ) : (
                  <div style={{ fontSize: 14, color: "#64748b" }}>
                    Click to choose a PDF (max 4 MB)
                  </div>
                )}
              </div>

              {file && (
                <div style={{ height: 12 }} />
              )}
              {file && (
                <button className="btn" onClick={processPaper} disabled={processing}>
                  {processing ? "Processing…" : "🚀 Process & Index Paper"}
                </button>
              )}

              {processing && (
                <div className="card" style={{ marginTop: 16 }}>
                  <span className="sec-label">Processing paper…</span>
                  {PIPELINE_STEPS.map((label, i) => (
                    <div key={label} style={{ fontSize: 13, color: step > i + 1 ? "#86efac" : step === i + 1 ? "#e2e8f0" : "#334155", padding: "4px 0" }}>
                      {step > i + 1 ? "✅" : step === i + 1 ? "⏳" : "·"} {label}
                    </div>
                  ))}
                  <div style={{ fontSize: 12, color: "#475569", marginTop: 8 }}>
                    Embedding and indexing run as a separate step — a large paper can take a minute.
                  </div>
                </div>
              )}

              {error && (
                <div className="alert-error" style={{ marginTop: 16 }}>{error}</div>
              )}
            </div>

            <div style={{ height: 40 }} />
            <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 12 }}>
              {FLOW_STEPS.map((s) => (
                <div key={s.title} className="card" style={{ textAlign: "center", padding: 20 }}>
                  <div style={{ fontSize: 28, marginBottom: 8 }}>{s.icon}</div>
                  <div style={{ fontWeight: 600, color: "#e2e8f0", fontSize: 14, marginBottom: 6 }}>{s.title}</div>
                  <div style={{ color: "#334155", fontSize: 12, lineHeight: 1.5 }}>{s.desc}</div>
                </div>
              ))}
            </div>
          </>
        )}

        {paper && (
          <>
            <div style={{ display: "flex", gap: 16, alignItems: "flex-start", justifyContent: "space-between", flexWrap: "wrap" }}>
              <div style={{ padding: "4px 0 12px 0", flex: 1, minWidth: 260 }}>
                <div style={{ fontSize: 20, fontWeight: 700, color: "#f1f5f9", marginBottom: 2 }}>
                  {paper.title.slice(0, 80)}
                </div>
                <div style={{ fontSize: 12, color: "#334155" }}>
                  {paper.filename} · {paper.word_count.toLocaleString()} words · {paper.chunk_count} chunks · {paper.vectors_upserted} vectors ·{" "}
                  <span style={{ color: "#3b82f6" }}>{figures.length} figures extracted</span>
                </div>
              </div>
              <button className="btn btn-secondary" onClick={resetAll}>➕ Add Another Paper</button>
            </div>

            {summary.one_liner && (
              <div style={{ display: "grid", gridTemplateColumns: "3fr 2fr", gap: 16 }}>
                <div className="card-glow" style={{ marginBottom: 16 }}>
                  <span className="sec-label">Paper Overview</span>
                  <div style={{ fontSize: 15, color: "#cbd5e1", fontWeight: 500, marginBottom: 12, lineHeight: 1.5 }}>
                    {summary.one_liner}
                  </div>
                  <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 10 }}>
                    <span className={diffClass(summary.difficulty || "")}>{summary.difficulty || "Unknown"}</span>
                    {summary.field && (
                      <span style={{ color: "#60a5fa", fontSize: 12, padding: "2px 10px", background: "#0d1a2e", borderRadius: 6, border: "1px solid #1e3a5f" }}>
                        {summary.field}
                      </span>
                    )}
                  </div>
                  {summary.problem && (
                    <div style={{ fontSize: 13, color: "#64748b", marginBottom: 6 }}>
                      <strong style={{ color: "#94a3b8" }}>Problem:</strong> {summary.problem}
                    </div>
                  )}
                  {summary.approach && (
                    <div style={{ fontSize: 13, color: "#64748b" }}>
                      <strong style={{ color: "#94a3b8" }}>Approach:</strong> {summary.approach}
                    </div>
                  )}
                </div>
                <div>
                  {(summary.key_findings || []).length > 0 && (
                    <>
                      <span className="sec-label">Key Findings</span>
                      {(summary.key_findings || []).slice(0, 3).map((f, i) => (
                        <div key={i} className="finding-item">→ {f}</div>
                      ))}
                    </>
                  )}
                  {(summary.keywords || []).length > 0 && (
                    <div style={{ marginTop: 10 }}>
                      {(summary.keywords || []).map((k, i) => (
                        <span key={i} className="kw-tag">{k}</span>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            )}

            <hr />

            <div className="tab-list">
              <button className={`tab-btn ${tab === "chat" ? "active" : ""}`} onClick={() => setTab("chat")}>💬 Ask Questions</button>
              <button className={`tab-btn ${tab === "figures" ? "active" : ""}`} onClick={() => setTab("figures")}>🖼 Figures ({figures.length})</button>
              <button className={`tab-btn ${tab === "search" ? "active" : ""}`} onClick={() => setTab("search")}>🔍 Semantic Search</button>
              <button className={`tab-btn ${tab === "stats" ? "active" : ""}`} onClick={() => setTab("stats")}>📊 RAG Stats</button>
            </div>

            {tab === "chat" && (
              <div>
                {messages.length === 0 && (
                  <>
                    <span className="sec-label">💡 Try these questions</span>
                    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
                      {SUGGESTIONS.map((q) => (
                        <button
                          key={q}
                          onClick={() => askQuestion(q)}
                          disabled={chatBusy}
                          style={{ background: "#080c18", border: "1px solid #1a2540", borderRadius: 8, padding: "9px 14px", margin: "3px 0", fontSize: 12, color: "#475569", cursor: "pointer", textAlign: "left", fontFamily: "'DM Sans', sans-serif" }}
                        >
                          💬 {q}
                        </button>
                      ))}
                    </div>
                    <div style={{ height: 16 }} />
                  </>
                )}

                {messages.map((msg, i) => (
                  <div key={i} className={`chat-msg ${msg.role === "user" ? "user" : ""}`}>
                    <div style={{ fontSize: 11, color: "#334155", marginBottom: 6 }}>
                      {msg.role === "user" ? "🧑‍💻 You" : "📚 PaperMind"}
                    </div>
                    <div style={{ fontSize: 14, lineHeight: 1.7, whiteSpace: "pre-wrap" }}>{msg.content}</div>
                    {msg.role === "assistant" && (msg.matchedFigures || []).length > 0 && (
                      <>
                        <div className="fig-match-banner">📌 Related Figures from Paper</div>
                        <div style={{ display: "grid", gridTemplateColumns: `repeat(${msg.matchedFigures!.length}, 1fr)`, gap: 12 }}>
                          {msg.matchedFigures!.map((fig) => (
                            <div key={fig.fig_number}>
                              <div style={{ fontSize: 12, color: "#94a3b8", marginBottom: 4 }}>
                                {fig.fig_label}{fig.caption ? ` — ${fig.caption}` : ""}
                              </div>
                              {/* eslint-disable-next-line @next/next/no-img-element */}
                              <img src={`data:image/png;base64,${fig.image_base64}`} alt={fig.fig_label} style={{ borderRadius: 8 }} />
                            </div>
                          ))}
                        </div>
                      </>
                    )}
                    {msg.role === "assistant" && msg.sources && (
                      <details className="sources">
                        <summary>📎 {msg.sources.length} source chunks retrieved</summary>
                        {msg.sources.map((src, j) => (
                          <div key={j} className="source-chunk">
                            <span className="score-badge">score: {src.score}</span>
                            {"  "}chunk #{src.chunk_index}<br /><br />
                            {src.text.slice(0, 300)}...
                          </div>
                        ))}
                      </details>
                    )}
                    {msg.role === "assistant" && msg.meta && (
                      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 12, marginTop: 10 }}>
                        <div className="metric-card"><div className="metric-label">Latency</div><div className="metric-value">{msg.meta.latency_ms.toFixed(0)}ms</div></div>
                        <div className="metric-card"><div className="metric-label">Tokens</div><div className="metric-value">{msg.meta.tokens_in}→{msg.meta.tokens_out}</div></div>
                        <div className="metric-card"><div className="metric-label">Sources</div><div className="metric-value">{(msg.sources || []).length}</div></div>
                      </div>
                    )}
                  </div>
                ))}
                {chatBusy && (
                  <div className="chat-msg">
                    <div style={{ fontSize: 13, color: "#64748b" }}>Retrieving relevant sections and generating an answer…</div>
                  </div>
                )}
                <div ref={chatEndRef} />

                <div className="chat-input-wrap" style={{ marginTop: 12 }}>
                  <input
                    value={chatInput}
                    onChange={(e) => setChatInput(e.target.value)}
                    onKeyDown={(e) => { if (e.key === "Enter") askQuestion(chatInput); }}
                    placeholder="Ask anything about this paper..."
                    disabled={chatBusy}
                  />
                  <button className="btn btn-secondary" onClick={() => askQuestion(chatInput)} disabled={chatBusy || !chatInput.trim()}>
                    Send
                  </button>
                </div>
                {messages.length > 0 && (
                  <div style={{ marginTop: 12 }}>
                    <button className="btn btn-secondary" onClick={() => setMessages([])}>🗑 Clear Chat</button>
                  </div>
                )}
              </div>
            )}

            {tab === "figures" && (
              <div>
                {figures.length === 0 ? (
                  <div style={{ textAlign: "center", padding: 48, color: "#334155" }}>
                    <div style={{ fontSize: 32, marginBottom: 8 }}>🖼</div>
                    <div style={{ fontSize: 14 }}>No figures found in this paper.</div>
                    <div style={{ fontSize: 12, marginTop: 6, color: "#1e2d4a" }}>
                      Some PDFs store images in formats that can&apos;t be extracted.
                    </div>
                  </div>
                ) : (
                  <>
                    <div style={{ padding: "8px 0 12px 0", fontSize: 13, color: "#475569" }}>
                      {figures.length} figures extracted · Search or browse all
                    </div>
                    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14 }}>
                      {figures.map((fig) => (
                        <div key={fig.fig_number} className="fig-card">
                          <div className="fig-label">{fig.fig_label} · Page {fig.page}</div>
                          <div className="fig-caption">{fig.caption || "No caption detected"}</div>
                          {/* eslint-disable-next-line @next/next/no-img-element */}
                          <img src={`data:image/png;base64,${fig.image_base64}`} alt={fig.fig_label} style={{ borderRadius: 8 }} />
                        </div>
                      ))}
                    </div>
                  </>
                )}
              </div>
            )}

            {tab === "search" && (
              <div>
                <div style={{ height: 8 }} />
                <span className="sec-label">Search paper chunks by semantic similarity</span>
                <div style={{ display: "flex", gap: 12 }}>
                  <input
                    className="input"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    onKeyDown={(e) => { if (e.key === "Enter") runSearch(); }}
                    placeholder="e.g. attention mechanism, loss function, dataset..."
                  />
                  <select className="select" style={{ width: 120 }} value={searchTopK} onChange={(e) => setSearchTopK(Number(e.target.value))}>
                    {[3, 5, 8, 10].map((k) => (
                      <option key={k} value={k}>Top {k}</option>
                    ))}
                  </select>
                  <button className="btn btn-secondary" onClick={runSearch} disabled={searchBusy || !searchQuery.trim()}>
                    {searchBusy ? "Searching…" : "Search"}
                  </button>
                </div>
                {searchResults.length > 0 && (
                  <div style={{ fontSize: 12, color: "#334155", margin: "10px 0" }}>
                    Found {searchResults.length} chunks
                  </div>
                )}
                {searchResults.map((r) => (
                  <details key={r.chunk_index} className="sources" open>
                    <summary>
                      Chunk #{r.chunk_index} — Score: {r.score} ({Math.round(r.score * 100)}% match)
                    </summary>
                    <div className="progress-bar" style={{ margin: "6px 0" }}>
                      <div className="progress-fill" style={{ width: `${Math.round(r.score * 100)}%` }} />
                    </div>
                    <div className="source-chunk">{r.text}</div>
                  </details>
                ))}
              </div>
            )}

            {tab === "stats" && (
              <div>
                <div style={{ height: 8 }} />
                <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 12 }}>
                  <div className="metric-card"><div className="metric-label">Papers Indexed</div><div className="metric-value">1</div></div>
                  <div className="metric-card"><div className="metric-label">Total Chunks</div><div className="metric-value">{paper.chunk_count}</div></div>
                  <div className="metric-card"><div className="metric-label">Vectors in Pinecone</div><div className="metric-value">{paper.vectors_upserted}</div></div>
                  <div className="metric-card"><div className="metric-label">Figures Extracted</div><div className="metric-value">{figures.length}</div></div>
                </div>
                <div style={{ height: 16 }} />
                <span className="sec-label">Architecture</span>
                <div className="card" style={{ fontFamily: "'DM Mono', monospace", fontSize: 12, color: "#475569", lineHeight: 2 }}>
                  PDF Upload → PyMuPDF text + figure extraction<br />
                  → Chunk (500 words, 100 overlap)<br />
                  → HF Inference API · all-MiniLM-L6-v2 (384 dimensions)<br />
                  → Pinecone upsert (cosine similarity index)<br />
                  ────────────────────────────────────<br />
                  Query → embed → Pinecone top-K search<br />
                  → Retrieved chunks + keyword-matched figures<br />
                  → Gemini 3.5 Flash-Lite → grounded answer + figures shown
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
