import { useState, useRef, useEffect, useCallback } from "react";

// ─── Simple In-Memory Vector Store ─────────────────────────────────────────

function cosineSimilarity(a, b) {
  let dot = 0, ma = 0, mb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; ma += a[i] ** 2; mb += b[i] ** 2; }
  return dot / (Math.sqrt(ma) * Math.sqrt(mb) + 1e-10);
}

class VectorStore {
  constructor() { this.chunks = []; }
  add(text, embedding, meta = {}) { this.chunks.push({ text, embedding, meta }); }
  query(queryEmbedding, topK = 4) {
    return this.chunks
      .map(c => ({ ...c, score: cosineSimilarity(queryEmbedding, c.embedding) }))
      .sort((a, b) => b.score - a.score)
      .slice(0, topK);
  }
  clear() { this.chunks = []; }
}

// ─── Text Chunking ──────────────────────────────────────────────────────────

function chunkText(text, maxChars = 600, overlap = 80) {
  const sentences = text.split(/(?<=[.!?])\s+/);
  const chunks = [];
  let current = "";
  for (const s of sentences) {
    if ((current + s).length > maxChars && current.length > 0) {
      chunks.push(current.trim());
      current = current.slice(-overlap) + " " + s;
    } else {
      current += (current ? " " : "") + s;
    }
  }
  if (current.trim()) chunks.push(current.trim());
  return chunks.filter(c => c.length > 20);
}

function parseResumeSections(text) {
  const sections = { Experience: [], Projects: [], Education: [], Skills: [], Raw: text };
  const lines = text.split("\n");
  let current = "Raw";
  const headers = {
    experience: "Experience", work: "Experience", employment: "Experience",
    project: "Projects", education: "Education", skill: "Skills", technology: "Skills",
  };
  for (const line of lines) {
    const lower = line.toLowerCase().trim();
    for (const [key, sec] of Object.entries(headers)) {
      if (lower.includes(key) && line.trim().length < 40) { current = sec; break; }
    }
    if (sections[current] !== undefined) sections[current].push(line);
  }
  return sections;
}

// ─── Anthropic API helpers ──────────────────────────────────────────────────

async function callClaude(messages, system = "", tools = null) {
  const body = { model: "claude-sonnet-4-20250514", max_tokens: 1000, messages };
  if (system) body.system = system;
  if (tools) body.tools = tools;
  const res = await fetch("https://api.anthropic.com/v1/messages", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`API error ${res.status}`);
  const data = await res.json();
  return data.content.find(b => b.type === "text")?.text || "";
}

async function getEmbedding(text) {
  // Lightweight pseudo-embedding via term frequency vector (no embeddings API needed)
  // Uses TF on a fixed 200-word vocabulary derived from common resume terms
  const words = text.toLowerCase().replace(/[^a-z0-9\s]/g, "").split(/\s+/);
  const freq = {};
  words.forEach(w => { freq[w] = (freq[w] || 0) + 1; });
  // Build a 256-dim hashed vector
  const vec = new Float32Array(256);
  for (const [w, cnt] of Object.entries(freq)) {
    let h = 5381;
    for (let i = 0; i < w.length; i++) h = ((h << 5) + h) ^ w.charCodeAt(i);
    vec[Math.abs(h) % 256] += cnt;
    h = ((h << 5) + h) ^ 42;
    vec[Math.abs(h) % 256] += cnt * 0.5;
  }
  // L2 normalize
  const norm = Math.sqrt(vec.reduce((s, v) => s + v * v, 0)) + 1e-10;
  return vec.map(v => v / norm);
}

// ─── File Parsing ───────────────────────────────────────────────────────────

async function extractTextFromFile(file) {
  if (file.type === "application/pdf" || file.name.endsWith(".pdf")) {
    return extractPDF(file);
  }
  if (file.name.endsWith(".docx")) {
    return extractDOCX(file);
  }
  // plain text fallback
  return new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = e => res(e.target.result);
    r.onerror = rej;
    r.readAsText(file);
  });
}

async function extractPDF(file) {
  // Use pdf.js from CDN
  return new Promise((resolve, reject) => {
    const script = document.getElementById("pdfjs-script");
    const doExtract = () => {
      const pdfjsLib = window["pdfjs-dist/build/pdf"];
      if (!pdfjsLib) { reject(new Error("PDF.js not loaded")); return; }
      pdfjsLib.GlobalWorkerOptions.workerSrc =
        "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";
      const reader = new FileReader();
      reader.onload = async e => {
        try {
          const pdf = await pdfjsLib.getDocument({ data: e.target.result }).promise;
          let text = "";
          for (let i = 1; i <= pdf.numPages; i++) {
            const page = await pdf.getPage(i);
            const content = await page.getTextContent();
            text += content.items.map(item => item.str).join(" ") + "\n";
          }
          resolve(text);
        } catch (err) { reject(err); }
      };
      reader.readAsArrayBuffer(file);
    };
    if (window["pdfjs-dist/build/pdf"]) { doExtract(); return; }
    const s = document.createElement("script");
    s.id = "pdfjs-script";
    s.src = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.min.js";
    s.onload = doExtract;
    s.onerror = () => reject(new Error("Failed to load PDF.js"));
    document.head.appendChild(s);
  });
}

async function extractDOCX(file) {
  return new Promise((resolve, reject) => {
    const doExtract = () => {
      const reader = new FileReader();
      reader.onload = async e => {
        try {
          const result = await window.mammoth.extractRawText({ arrayBuffer: e.target.result });
          resolve(result.value);
        } catch (err) { reject(err); }
      };
      reader.readAsArrayBuffer(file);
    };
    if (window.mammoth) { doExtract(); return; }
    const s = document.createElement("script");
    s.src = "https://cdnjs.cloudflare.com/ajax/libs/mammoth/1.6.0/mammoth.browser.min.js";
    s.onload = doExtract;
    s.onerror = () => reject(new Error("Failed to load mammoth.js"));
    document.head.appendChild(s);
  });
}

// ─── Interview Questions ────────────────────────────────────────────────────

const INTERVIEW_QUESTIONS = [
  "Tell me about yourself — your background and what you bring to the table.",
  "Describe your most challenging project and how you handled it.",
  "What are your key technical strengths, and where do you see room for growth?",
  "Walk me through a situation where you had to learn something quickly.",
  "Why should we hire you, and what sets you apart from other candidates?",
];

// ─── Main App ───────────────────────────────────────────────────────────────

const store = new VectorStore();

export default function App() {
  const [phase, setPhase] = useState("upload"); // upload | processing | chat
  const [resumeText, setResumeText] = useState("");
  const [sections, setSections] = useState({});
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [processingStatus, setProcessingStatus] = useState("");
  const [mockMode, setMockMode] = useState(false);
  const [mockQIndex, setMockQIndex] = useState(0);
  const [dragOver, setDragOver] = useState(false);
  const [fileName, setFileName] = useState("");
  const [error, setError] = useState("");
  const bottomRef = useRef(null);
  const fileInputRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const processResume = useCallback(async (text) => {
    store.clear();
    const chunks = chunkText(text);
    setProcessingStatus(`Indexing ${chunks.length} chunks…`);
    for (let i = 0; i < chunks.length; i++) {
      const emb = await getEmbedding(chunks[i]);
      store.add(chunks[i], emb, { index: i });
      if (i % 5 === 0) setProcessingStatus(`Indexing… ${Math.round((i / chunks.length) * 100)}%`);
    }
    const parsed = parseResumeSections(text);
    setSections(parsed);
    setResumeText(text);
    setProcessingStatus("Ready!");
    setTimeout(() => {
      setPhase("chat");
      setMessages([{
        role: "assistant",
        content: "Hello! I'm ready to represent the candidate in this resume. You can ask me anything about their background, experience, or skills — or switch to Mock Interview Mode to simulate a real interview.",
      }]);
    }, 600);
  }, []);

  const handleFile = useCallback(async (file) => {
    if (!file) return;
    const allowed = ["application/pdf", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"];
    if (!allowed.includes(file.type) && !file.name.endsWith(".docx") && !file.name.endsWith(".pdf") && !file.name.endsWith(".txt")) {
      setError("Please upload a PDF, DOCX, or TXT file.");
      return;
    }
    setError("");
    setFileName(file.name);
    setPhase("processing");
    setProcessingStatus("Extracting text…");
    try {
      const text = await extractTextFromFile(file);
      if (!text || text.trim().length < 50) throw new Error("Could not extract text. Try a different file.");
      await processResume(text);
    } catch (e) {
      setError(e.message || "Failed to process file.");
      setPhase("upload");
    }
  }, [processResume]);

  const handleDrop = useCallback(e => {
    e.preventDefault(); setDragOver(false);
    handleFile(e.dataTransfer.files[0]);
  }, [handleFile]);

  const retrieveContext = useCallback(async (query) => {
    const emb = await getEmbedding(query);
    const results = store.query(emb, 4);
    return results.map(r => r.text).join("\n\n---\n\n");
  }, []);

  const sendMessage = useCallback(async (userMsg) => {
    if (!userMsg.trim() || loading) return;
    const newMessages = [...messages, { role: "user", content: userMsg }];
    setMessages(newMessages);
    setInput("");
    setLoading(true);
    try {
      const context = await retrieveContext(userMsg);
      const systemPrompt = `You are an AI representation of a job candidate. You must ONLY use the provided resume context below. Do not invent experience, skills, or information not present. Answer as if you are in a job interview — be concise, professional, and confident. If information is not in the resume, say "That's not mentioned in my resume." Never make up facts.

RESUME CONTEXT:
${context}`;
      const apiMessages = newMessages.map(m => ({ role: m.role, content: m.content }));
      const reply = await callClaude(apiMessages, systemPrompt);
      setMessages(prev => [...prev, { role: "assistant", content: reply }]);

      if (mockMode) {
        // Auto-generate feedback after answer
        const feedback = await callClaude([
          { role: "user", content: `Interview question: "${userMsg}"\nCandidate answer: "${reply}"\n\nProvide brief feedback (2-3 sentences) on: clarity, technical depth, and one improvement suggestion. Be constructive and concise.` }
        ], "You are an expert interview coach. Be brief, specific, and encouraging.");
        setMessages(prev => [...prev, { role: "feedback", content: feedback }]);

        const next = mockQIndex + 1;
        if (next < INTERVIEW_QUESTIONS.length) {
          setTimeout(() => {
            setMockQIndex(next);
            setMessages(prev => [...prev, { role: "interviewer", content: INTERVIEW_QUESTIONS[next] }]);
          }, 1000);
        } else {
          setTimeout(() => {
            setMessages(prev => [...prev, { role: "interviewer", content: "That concludes our mock interview! Great work going through all the questions. You can review the feedback above or start a new session." }]);
            setMockMode(false);
          }, 1000);
        }
      }
    } catch (e) {
      setMessages(prev => [...prev, { role: "assistant", content: `Error: ${e.message}` }]);
    }
    setLoading(false);
  }, [messages, loading, mockMode, mockQIndex, retrieveContext]);

  const startMockInterview = useCallback(() => {
    setMockMode(true);
    setMockQIndex(0);
    setMessages(prev => [
      ...prev,
      { role: "interviewer", content: "Welcome to Mock Interview Mode! I'll ask you a series of interview questions, and after each answer I'll provide feedback. Let's begin." },
      { role: "interviewer", content: INTERVIEW_QUESTIONS[0] },
    ]);
  }, []);

  const stopMockInterview = useCallback(() => {
    setMockMode(false);
    setMessages(prev => [...prev, { role: "assistant", content: "Mock Interview Mode ended. Feel free to ask me anything else about the candidate's resume." }]);
  }, []);

  const resetApp = () => {
    store.clear();
    setPhase("upload");
    setMessages([]);
    setResumeText("");
    setSections({});
    setFileName("");
    setMockMode(false);
    setMockQIndex(0);
    setError("");
  };

  // ── Upload Screen ──
  if (phase === "upload") return (
    <div style={{ minHeight: 520, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", padding: "2rem 1rem" }}>
      <h2 style={{ sr: "only", position: "absolute", left: -9999 }}>Resume That Talks Back – Upload</h2>
      <div style={{ textAlign: "center", marginBottom: "2rem" }}>
        <div style={{ display: "inline-flex", alignItems: "center", justifyContent: "center", width: 56, height: 56, borderRadius: "50%", background: "var(--color-background-secondary)", marginBottom: "1rem" }}>
          <i className="ti ti-file-cv" style={{ fontSize: 28, color: "var(--color-text-secondary)" }} aria-hidden="true" />
        </div>
        <h1 style={{ fontSize: 22, fontWeight: 500, margin: "0 0 0.5rem", color: "var(--color-text-primary)" }}>Resume That Talks Back</h1>
        <p style={{ fontSize: 15, color: "var(--color-text-secondary)", margin: 0 }}>Upload a resume to start an AI-powered interview simulation</p>
      </div>

      <div
        onDrop={handleDrop}
        onDragOver={e => { e.preventDefault(); setDragOver(true); }}
        onDragLeave={() => setDragOver(false)}
        onClick={() => fileInputRef.current?.click()}
        style={{
          width: "100%", maxWidth: 420, border: `1.5px dashed ${dragOver ? "var(--color-border-info)" : "var(--color-border-secondary)"}`,
          borderRadius: "var(--border-radius-lg)", padding: "2.5rem 1.5rem", textAlign: "center", cursor: "pointer",
          background: dragOver ? "var(--color-background-info)" : "var(--color-background-secondary)",
          transition: "all 0.15s",
        }}
      >
        <i className="ti ti-cloud-upload" style={{ fontSize: 32, color: "var(--color-text-secondary)", marginBottom: 12, display: "block" }} aria-hidden="true" />
        <p style={{ fontSize: 15, fontWeight: 500, color: "var(--color-text-primary)", margin: "0 0 4px" }}>Drop your resume here</p>
        <p style={{ fontSize: 13, color: "var(--color-text-secondary)", margin: 0 }}>PDF, DOCX, or TXT — click to browse</p>
        <input ref={fileInputRef} type="file" accept=".pdf,.docx,.txt" style={{ display: "none" }} onChange={e => handleFile(e.target.files[0])} />
      </div>

      {error && (
        <div style={{ marginTop: "1rem", padding: "0.75rem 1rem", borderRadius: "var(--border-radius-md)", background: "var(--color-background-danger)", color: "var(--color-text-danger)", fontSize: 14, maxWidth: 420, width: "100%" }}>
          <i className="ti ti-alert-circle" style={{ fontSize: 15, verticalAlign: -2, marginRight: 6 }} aria-hidden="true" />{error}
        </div>
      )}

      <p style={{ marginTop: "1.5rem", fontSize: 12, color: "var(--color-text-tertiary)", textAlign: "center", maxWidth: 360 }}>
        Text is processed locally in your browser. The Anthropic API is used only for AI responses.
      </p>
    </div>
  );

  // ── Processing Screen ──
  if (phase === "processing") return (
    <div style={{ minHeight: 400, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", padding: "2rem", textAlign: "center" }}>
      <div style={{ width: 48, height: 48, borderRadius: "50%", border: "2px solid var(--color-border-secondary)", borderTopColor: "var(--color-text-primary)", animation: "spin 0.8s linear infinite", marginBottom: "1.5rem" }} />
      <style>{`@keyframes spin { to { transform: rotate(360deg); } }`}</style>
      <p style={{ fontSize: 15, fontWeight: 500, color: "var(--color-text-primary)", margin: "0 0 4px" }}>{fileName}</p>
      <p style={{ fontSize: 14, color: "var(--color-text-secondary)", margin: 0 }}>{processingStatus}</p>
    </div>
  );

  // ── Chat Screen ──
  const sectionKeys = Object.keys(sections).filter(k => k !== "Raw" && sections[k].length > 0);

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100%", minHeight: 560 }}>
      <h2 style={{ position: "absolute", left: -9999 }}>Resume interview chat</h2>

      {/* Header */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", padding: "0.75rem 1rem", borderBottom: "0.5px solid var(--color-border-tertiary)" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <div style={{ width: 32, height: 32, borderRadius: "50%", background: "var(--color-background-secondary)", display: "flex", alignItems: "center", justifyContent: "center" }}>
            <i className="ti ti-user" style={{ fontSize: 16, color: "var(--color-text-secondary)" }} aria-hidden="true" />
          </div>
          <div>
            <p style={{ margin: 0, fontSize: 14, fontWeight: 500, color: "var(--color-text-primary)" }}>AI Candidate</p>
            <p style={{ margin: 0, fontSize: 12, color: "var(--color-text-secondary)" }}>{fileName}</p>
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          {!mockMode ? (
            <button onClick={startMockInterview} style={{ fontSize: 12, padding: "5px 10px", borderRadius: "var(--border-radius-md)", cursor: "pointer" }}>
              <i className="ti ti-player-play" style={{ fontSize: 13, verticalAlign: -1, marginRight: 4 }} aria-hidden="true" />Mock interview
            </button>
          ) : (
            <button onClick={stopMockInterview} style={{ fontSize: 12, padding: "5px 10px", borderRadius: "var(--border-radius-md)", cursor: "pointer", background: "var(--color-background-warning)", borderColor: "var(--color-border-warning)", color: "var(--color-text-warning)" }}>
              <i className="ti ti-player-stop" style={{ fontSize: 13, verticalAlign: -1, marginRight: 4 }} aria-hidden="true" />Stop mock
            </button>
          )}
          <button onClick={resetApp} style={{ fontSize: 12, padding: "5px 10px", borderRadius: "var(--border-radius-md)", cursor: "pointer" }} title="Upload new resume">
            <i className="ti ti-refresh" style={{ fontSize: 13, verticalAlign: -1, marginRight: 4 }} aria-hidden="true" />New resume
          </button>
        </div>
      </div>

      {/* Section pills */}
      {sectionKeys.length > 0 && (
        <div style={{ padding: "0.5rem 1rem", display: "flex", gap: 6, flexWrap: "wrap", borderBottom: "0.5px solid var(--color-border-tertiary)" }}>
          {sectionKeys.map(k => (
            <span key={k} onClick={() => sendMessage(`Tell me about the candidate's ${k.toLowerCase()}.`)}
              style={{ fontSize: 11, padding: "3px 8px", borderRadius: 999, background: "var(--color-background-secondary)", border: "0.5px solid var(--color-border-tertiary)", cursor: "pointer", color: "var(--color-text-secondary)", userSelect: "none" }}>
              {k}
            </span>
          ))}
        </div>
      )}

      {/* Messages */}
      <div style={{ flex: 1, overflowY: "auto", padding: "1rem", display: "flex", flexDirection: "column", gap: "0.75rem" }}>
        {messages.map((msg, i) => (
          <MessageBubble key={i} msg={msg} />
        ))}
        {loading && (
          <div style={{ display: "flex", gap: 8, alignItems: "center", padding: "0.5rem 0" }}>
            <div style={{ width: 28, height: 28, borderRadius: "50%", background: "var(--color-background-secondary)", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0 }}>
              <i className="ti ti-user" style={{ fontSize: 13, color: "var(--color-text-secondary)" }} aria-hidden="true" />
            </div>
            <div style={{ padding: "0.6rem 0.9rem", borderRadius: "var(--border-radius-lg)", background: "var(--color-background-secondary)", border: "0.5px solid var(--color-border-tertiary)" }}>
              <TypingDots />
            </div>
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      {/* Input */}
      <div style={{ padding: "0.75rem 1rem", borderTop: "0.5px solid var(--color-border-tertiary)", display: "flex", gap: 8 }}>
        <input
          value={input}
          onChange={e => setInput(e.target.value)}
          onKeyDown={e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(input); } }}
          placeholder={mockMode ? "Type your answer…" : "Ask about the candidate's experience, skills, projects…"}
          style={{ flex: 1, fontSize: 14, borderRadius: "var(--border-radius-md)" }}
          disabled={loading}
        />
        <button onClick={() => sendMessage(input)} disabled={loading || !input.trim()} style={{ padding: "0 14px", borderRadius: "var(--border-radius-md)", cursor: "pointer", flexShrink: 0 }} aria-label="Send">
          <i className="ti ti-send" style={{ fontSize: 16, verticalAlign: -1 }} aria-hidden="true" />
        </button>
      </div>

      {/* Quick prompts */}
      {!mockMode && messages.length < 3 && (
        <div style={{ padding: "0 1rem 0.75rem", display: "flex", gap: 6, flexWrap: "wrap" }}>
          {["What's your most recent role?", "What are your core skills?", "Tell me about your education."].map(q => (
            <button key={q} onClick={() => sendMessage(q)} style={{ fontSize: 12, padding: "5px 10px", borderRadius: 999, cursor: "pointer" }}>{q}</button>
          ))}
        </div>
      )}
    </div>
  );
}

function MessageBubble({ msg }) {
  const isUser = msg.role === "user";
  const isFeedback = msg.role === "feedback";
  const isInterviewer = msg.role === "interviewer";

  if (isFeedback) return (
    <div style={{ padding: "0.6rem 0.9rem", borderRadius: "var(--border-radius-md)", background: "var(--color-background-success)", border: "0.5px solid var(--color-border-success)", fontSize: 13, color: "var(--color-text-success)", marginLeft: 36 }}>
      <p style={{ margin: "0 0 2px", fontSize: 11, fontWeight: 500, textTransform: "uppercase", letterSpacing: "0.05em" }}>
        <i className="ti ti-star" style={{ fontSize: 12, verticalAlign: -1, marginRight: 4 }} aria-hidden="true" />Feedback
      </p>
      {msg.content}
    </div>
  );

  if (isInterviewer) return (
    <div style={{ display: "flex", gap: 8, alignItems: "flex-start" }}>
      <div style={{ width: 28, height: 28, borderRadius: "50%", background: "var(--color-background-info)", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0 }}>
        <i className="ti ti-briefcase" style={{ fontSize: 13, color: "var(--color-text-info)" }} aria-hidden="true" />
      </div>
      <div style={{ padding: "0.6rem 0.9rem", borderRadius: "var(--border-radius-lg)", background: "var(--color-background-info)", border: "0.5px solid var(--color-border-info)", fontSize: 14, color: "var(--color-text-primary)", maxWidth: "80%" }}>
        {msg.content}
      </div>
    </div>
  );

  if (isUser) return (
    <div style={{ display: "flex", justifyContent: "flex-end" }}>
      <div style={{ padding: "0.6rem 0.9rem", borderRadius: "var(--border-radius-lg)", background: "var(--color-background-primary)", border: "0.5px solid var(--color-border-secondary)", fontSize: 14, color: "var(--color-text-primary)", maxWidth: "80%" }}>
        {msg.content}
      </div>
    </div>
  );

  return (
    <div style={{ display: "flex", gap: 8, alignItems: "flex-start" }}>
      <div style={{ width: 28, height: 28, borderRadius: "50%", background: "var(--color-background-secondary)", display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0 }}>
        <i className="ti ti-user" style={{ fontSize: 13, color: "var(--color-text-secondary)" }} aria-hidden="true" />
      </div>
      <div style={{ padding: "0.6rem 0.9rem", borderRadius: "var(--border-radius-lg)", background: "var(--color-background-secondary)", border: "0.5px solid var(--color-border-tertiary)", fontSize: 14, color: "var(--color-text-primary)", maxWidth: "80%", lineHeight: 1.6 }}>
        {msg.content.split("\n").map((line, i) => <span key={i}>{line}{i < msg.content.split("\n").length - 1 && <br />}</span>)}
      </div>
    </div>
  );
}

function TypingDots() {
  return (
    <div style={{ display: "flex", gap: 4, alignItems: "center", height: 16 }}>
      <style>{`.td{width:6px;height:6px;border-radius:50%;background:var(--color-text-tertiary);animation:blink 1.2s infinite}.td:nth-child(2){animation-delay:.2s}.td:nth-child(3){animation-delay:.4s}@keyframes blink{0%,80%,100%{opacity:.3}40%{opacity:1}}`}</style>
      <div className="td" /><div className="td" /><div className="td" />
    </div>
  );
}
