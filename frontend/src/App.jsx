import React, { useEffect, useRef, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE || "/api";
const GRAPH_NODES = [
  "INTAKE",
  "CLARIFY",
  "PATHWAY",
  "REQUIREMENTS",
  "MISSING_CHECK",
  "CASE_FILE",
  "REFUSE",
  "ESCALATE"
];

export default function App() {
  const [session, setSession] = useState(null);
  const [sessionMeta, setSessionMeta] = useState(null);
  const [inputText, setInputText] = useState("");
  const [language, setLanguage] = useState("hi-IN");
  const [loading, setLoading] = useState(false);
  const [recording, setRecording] = useState(false);
  const [error, setError] = useState("");
  const mediaRecorderRef = useRef(null);
  const chunksRef = useRef([]);

  async function startNewSession() {
    setError("");
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/session`, { method: "POST" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const meta = await res.json();
      setSessionMeta(meta);
      const stateRes = await fetch(`${API_BASE}/session/${meta.session_id}`);
      setSession(await stateRes.json());
    } catch (err) {
      setError(`Failed to start session: ${err.message}`);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    startNewSession();
  }, []);

  async function sendText(e) {
    e.preventDefault();
    if (!session || !inputText.trim()) return;
    setLoading(true);
    setError("");
    try {
      const res = await fetch(`${API_BASE}/turn/text`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: session.session_id,
          text: inputText.trim(),
          language
        })
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setSession(data.state);
      setInputText("");
    } catch (err) {
      setError(`Turn failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  }

  async function uploadAudioBlob(blob, filename) {
    if (!session) return;
    setLoading(true);
    setError("");
    try {
      const form = new FormData();
      form.append("session_id", session.session_id);
      form.append("language_hint", language);
      form.append("file", blob, filename);
      const res = await fetch(`${API_BASE}/turn/audio`, { method: "POST", body: form });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setSession(data.state);
    } catch (err) {
      setError(`Audio upload failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  }

  async function toggleRecording() {
    if (recording) {
      mediaRecorderRef.current?.stop();
      setRecording(false);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream);
      chunksRef.current = [];
      mr.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunksRef.current.push(ev.data);
      };
      mr.onstop = () => {
        const blob = new Blob(chunksRef.current, { type: "audio/webm" });
        stream.getTracks().forEach((t) => t.stop());
        uploadAudioBlob(blob, "mic_utterance.webm");
      };
      mediaRecorderRef.current = mr;
      mr.start();
      setRecording(true);
    } catch (err) {
      setError(`Microphone unavailable: ${err.message}`);
    }
  }

  const caseFile = session?.case_file_json;
  const citations = caseFile?.cited_sources || session?.retrieved_citations || [];

  return (
    <div className="layout">
      <header className="topbar">
        <div>
          <h1>NaviGen — Voice-First Citizen Service Navigator</h1>
        </div>
        <div className="row">
          {sessionMeta?.is_synthetic_fixture && (
            <span className="badge warn">SYNTHETIC FIXTURE (REPLACE PACK)</span>
          )}
          <span className="badge">{sessionMeta?.journey_id || "loading"}</span>
          <button className="secondary" onClick={startNewSession} disabled={loading}>
            New Session
          </button>
        </div>
      </header>

      <main className="grid">
        <section className="panel">
          <h2>Conversation</h2>
          {error && <div className="card status-missing">{error}</div>}
          {session?.awaiting_transcript_confirmation && (
            <div className="card status-conditional">
              Low STT confidence detected. Please confirm or correct the transcript below.
            </div>
          )}
          <div className="messages">
            {(session?.messages || []).map((m, idx) => (
              <div key={idx} className={`msg ${m.role}`}>
                <strong>{m.role === "user" ? "Citizen" : "Navigator"}: </strong>
                {m.content}
              </div>
            ))}
          </div>
          <form className="controls" onSubmit={sendText}>
            <div className="row">
              <select value={language} onChange={(e) => setLanguage(e.target.value)}>
                <option value="hi-IN">Hindi / Hinglish (hi-IN)</option>
                <option value="kn-IN">Kannada / Kanglish (kn-IN)</option>
                <option value="en-IN">English (en-IN)</option>
              </select>
              <button type="button" className="secondary" onClick={toggleRecording} disabled={loading}>
                {recording ? "Stop Mic" : "Record Voice"}
              </button>
              <label className="badge" style={{ cursor: "pointer" }}>
                Upload Audio
                <input
                  type="file"
                  accept="audio/*"
                  style={{ display: "none" }}
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) uploadAudioBlob(f, f.name);
                  }}
                />
              </label>
            </div>
            <div className="row">
              <input
                type="text"
                placeholder="Type or speak (Hindi / Kannada / English)..."
                value={inputText}
                onChange={(e) => setInputText(e.target.value)}
                disabled={loading || Boolean(session?.terminal_outcome)}
              />
              <button type="submit" disabled={loading || Boolean(session?.terminal_outcome)}>
                Send
              </button>
            </div>
          </form>
        </section>

        <section className="panel">
          <h2>Live State & Sources</h2>
          <div className="state-chain">
            {GRAPH_NODES.map((node) => (
              <span
                key={node}
                className={`state-pill ${session?.current_node === node ? "active" : ""}`}
              >
                {node}
              </span>
            ))}
          </div>
          <div className="card">
            <strong>Session:</strong> {session?.session_id || "-"}
            <br />
            <strong>Outcome:</strong> {session?.terminal_outcome || "in_progress"}
            <br />
            <strong>Facts Collected:</strong>
            <pre>{JSON.stringify(session?.facts || {}, null, 2)}</pre>
          </div>

          <h2>Approved Pack Citations</h2>
          {citations.length === 0 && <div className="card">No sources retrieved yet.</div>}
          {citations.map((c, idx) => (
            <div key={idx} className="card">
              <strong>
                {c.section_id} (Page {c.page})
              </strong>{" "}
              — {c.doc_id}
              <div>{c.quote}</div>
            </div>
          ))}
        </section>

        <section className="panel">
          <h2>Service-Readiness Case File</h2>
          {!caseFile && (
            <div className="card">
              Case file will be generated once required facts are collected or the session escalates/refuses.
            </div>
          )}
          {caseFile && (
            <>
              <div className="card">
                <strong>Disclaimer:</strong> {caseFile.disclaimer}
              </div>
              <div className="card">
                <strong>Pathway:</strong> {caseFile.pathway_name} ({caseFile.pathway_id})
                <br />
                <strong>Confidence:</strong> {caseFile.confidence}
                <br />
                <strong>Next Action:</strong> {caseFile.next_action}
              </div>
              {caseFile.referral && (
                <div className="card status-unresolved">
                  <strong>Human Referral ({caseFile.referral.reason_code}):</strong>{" "}
                  {caseFile.referral.summary}
                </div>
              )}
              <div>
                <strong>Requirements</strong>
                {caseFile.requirement_statuses.map((r) => (
                  <div key={r.requirement_id} className="card" style={{ marginTop: 6 }}>
                    <span className={`status-tag status-${r.status}`}>{r.status}</span> —{" "}
                    {r.label}
                    <div>{r.reason}</div>
                  </div>
                ))}
              </div>
              <div>
                <strong>Document Checklist</strong>
                {caseFile.document_checklist.map((d) => (
                  <div key={d.document_id} className="card" style={{ marginTop: 6 }}>
                    <span className={`status-tag status-${d.status}`}>{d.status}</span> —{" "}
                    {d.name} ({d.document_id})
                  </div>
                ))}
              </div>
              <pre>{JSON.stringify(caseFile, null, 2)}</pre>
            </>
          )}
        </section>
      </main>
    </div>
  );
}
