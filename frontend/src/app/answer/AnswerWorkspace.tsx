"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import { apiClient } from "../../lib/api/client";
import type { WireAnswer } from "../../lib/api/contract.generated";
import { modeLabels } from "../search/search-state";
import { abstentionMessages, answerErrorMessages, createAnswerController, formatOptionalMs, initialAnswerDraft, type AnswerDraft, type AnswerState } from "./answer-state";

const modes = [
  { value: "hybrid", label: "Hybrid", description: "Lexical + semantic" },
  { value: "bm25", label: "BM25", description: "Keyword matching" },
  { value: "dense", label: "Dense", description: "Semantic matching" },
] as const;

function ResponseDetails({ data, elapsedMs }: { data: WireAnswer; elapsedMs: number }) {
  return (
    <aside className="ehs-answer-panel ehs-answer-diagnostics" aria-label="Answer diagnostics">
      <h3>Response diagnostics</h3>
      <dl>
        <dt>Provider</dt><dd>{data.provider}</dd>
        <dt>Model</dt><dd>{data.model ?? "Not reported"}</dd>
        <dt>Provider called</dt><dd>{data.provider_called ? "Yes" : "No"}</dd>
        <dt>Retrieved evidence count</dt><dd>{data.retrieved_count}</dd>
        <dt>Selected evidence count</dt><dd>{data.selected_count}</dd>
        <dt>Estimated prompt tokens</dt><dd>{data.estimated_prompt_tokens ?? "Not reported"}</dd>
        <dt>Browser HTTP round trip</dt><dd>{formatOptionalMs(elapsedMs)}</dd>
        <dt>Backend service</dt><dd>{formatOptionalMs(data.service_ms)}</dd>
        <dt>Provider time</dt><dd>{formatOptionalMs(data.provider_ms)}</dd>
      </dl>
      <p className="ehs-diagnostic-note">Reported timings for this response, not a repeated latency benchmark.</p>
      <details className="ehs-details ehs-answer-index">
        <summary>Index and corpus fingerprint</summary>
        <dl><dt>Index</dt><dd>{data.index_id}</dd><dt>Corpus fingerprint SHA-256</dt><dd>{data.corpus_fingerprint_sha256}</dd></dl>
      </details>
    </aside>
  );
}

export default function AnswerWorkspace() {
  const [draft, setDraft] = useState<AnswerDraft>(initialAnswerDraft);
  const [state, setState] = useState<AnswerState>({ kind: "idle" });
  const controller = useRef<ReturnType<typeof createAnswerController> | null>(null);
  const queryInput = useRef<HTMLTextAreaElement>(null);
  const kInput = useRef<HTMLInputElement>(null);
  const modeInput = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const instance = createAnswerController(apiClient.answer, setState);
    controller.current = instance;
    return () => { instance.dispose(); controller.current = null; };
  }, []);
  useEffect(() => {
    if (state.kind !== "invalid") return;
    if (state.field === "query") queryInput.current?.focus();
    if (state.field === "k") kInput.current?.focus();
    if (state.field === "mode") modeInput.current?.focus();
  }, [state]);
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void controller.current?.submit(draft);
  }
  const loading = state.kind === "loading";
  const count = Array.from(draft.query).length;
  const invalid = state.kind === "invalid" ? state.field : null;
  const request = "request" in state ? state.request : null;
  return (
    <div className="ehs-shell">
      <div className="ehs-intro"><h1>Ask your document index</h1><p>Request an evidence-grounded answer from the configured RAG backend.</p></div>
      <form className="ehs-form" onSubmit={submit} noValidate aria-label="Ask a question">
        <div className="ehs-field-head"><label htmlFor="answer-query">Question</label><span id="answer-count" className={count > 4096 ? "ehs-count ehs-invalid" : "ehs-count"}>{count.toLocaleString("en-US")} / 4,096</span></div>
        <textarea id="answer-query" ref={queryInput} rows={3} value={draft.query} onChange={(e) => setDraft((old) => ({ ...old, query: e.target.value }))} placeholder="Ask a question about the indexed documents…" aria-describedby={`answer-count${invalid === "query" ? " answer-error" : ""}`} aria-invalid={invalid === "query"} required />
        <div className="ehs-controls">
          <fieldset className="ehs-mode" aria-describedby={invalid === "mode" ? "answer-error" : undefined}>
            <legend>Retrieval mode</legend>
            <div className="ehs-mode-options">{modes.map((mode, index) => <label className="ehs-mode-option" key={mode.value}>
              <input ref={index === 0 ? modeInput : undefined} type="radio" name="answer-mode" value={mode.value} checked={draft.mode === mode.value} onChange={() => setDraft((old) => ({ ...old, mode: mode.value }))} />
              <span className="ehs-mode-label">{mode.label}<small>{mode.description}</small></span>
            </label>)}</div>
          </fieldset>
          <div className="ehs-k"><label htmlFor="answer-k">Top K</label><input ref={kInput} id="answer-k" type="number" min={1} max={50} step={1} inputMode="numeric" required value={draft.k} onChange={(e) => setDraft((old) => ({ ...old, k: e.target.value }))} aria-invalid={invalid === "k"} aria-describedby={`answer-k-help${invalid === "k" ? " answer-error" : ""}`} /><small id="answer-k-help">1–50 results</small></div>
          <div className="ehs-actions"><button type="submit" className="ehs-primary" disabled={loading}>{loading ? "Asking…" : "Ask question"}</button>{loading && <button type="button" className="ehs-secondary" onClick={() => controller.current?.cancel()}>Cancel</button>}</div>
        </div>
        {state.kind === "invalid" && <p className="ehs-error" id="answer-error" role="alert">{state.message}</p>}
      </form>
      <section className="ehs-results-area" aria-labelledby="answer-results-heading" aria-busy={loading}>
        <div className="ehs-results-title"><h2 id="answer-results-heading">Answer results</h2></div>
        {request && <p className="ehs-request-label">Question: <strong>{request.query}</strong> · {modeLabels[request.mode]} · Top {request.k}</p>}
        <div aria-live="polite" role="status" className="ehs-status" aria-atomic="true">
          {state.kind === "idle" && "Submit a question to request an answer."}
          {state.kind === "invalid" && "Request not sent."}
          {loading && "Retrieving evidence and requesting an answer…"}
          {state.kind === "cancelled" && "Browser request cancelled. The backend may still be processing it."}
          {state.kind === "answered" && "The backend returned an answer."}
          {state.kind === "abstained" && "The backend abstained from answering."}
        </div>
        {loading && <div className="ehs-progress" aria-hidden="true"><span /></div>}
        {state.kind === "error" && <div className="ehs-error ehs-error-panel" role="alert"><strong>Answer request unsuccessful</strong><p>{answerErrorMessages[state.code]}</p>{state.httpStatus !== null && <small>HTTP status: {state.httpStatus}</small>}</div>}
        {(state.kind === "answered" || state.kind === "abstained") && <div className="ehs-answer-layout">
          <div className="ehs-answer-main">
            {state.kind === "answered" ? <>
              <article className="ehs-answer-panel"><h3>Grounded answer</h3><p className="ehs-diagnostic-note">Backend-generated answer; citation relevance and faithfulness are not independently established by this view.</p><p className="ehs-answer-text">{state.data.answer}</p></article>
              <section className="ehs-answer-panel" aria-label="Returned citations">
                <h3>Returned citations ({state.data.citations.length})</h3>
                <ul className="ehs-answer-citations">{state.data.citations.map((citation, index) => <li key={`${citation.evidence_id}:${index}`}><strong>{citation.evidence_id} · {citation.title?.trim() || "Untitled document"}</strong><small>{citation.source?.trim() || "Source not provided"} · Retrieval rank {citation.rank}</small><small>Document: {citation.doc_id}</small></li>)}</ul>
              </section>
            </> : <article className="ehs-answer-panel ehs-answer-abstain"><h3>Abstained — no answer returned</h3><p>{abstentionMessages[state.data.reason]}</p><p className="ehs-diagnostic-note">Reason: {state.data.reason}</p></article>}
          </div>
          <ResponseDetails data={state.data} elapsedMs={state.elapsedMs} />
        </div>}
      </section>
    </div>
  );
}
