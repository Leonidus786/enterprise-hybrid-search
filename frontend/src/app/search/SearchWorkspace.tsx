"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import { apiClient } from "../../lib/api/client";
import type { Components } from "../../lib/api/contract.generated";
import { createSearchController, errorMessages, initialDraft, modeLabels, previewText, type SearchDraft, type SearchState } from "./search-state";

type Hit = Components["SearchHit"];
const modes = [
  { value: "hybrid", label: "Hybrid", description: "Lexical + semantic" },
  { value: "bm25", label: "BM25", description: "Keyword matching" },
  { value: "dense", label: "Dense", description: "Semantic matching" },
] as const;

function milliseconds(value: number) { return `${value.toFixed(2)} ms`; }
function ResultCard({ hit }: { hit: Hit }) {
  const excerpt = previewText(hit.text);
  return (
    <article className="ehs-result">
      <div className="ehs-result-head">
        <span className="ehs-rank" aria-label={`Rank ${hit.rank}`}>#{hit.rank}</span>
        <div className="ehs-result-name">
          <h3>{hit.title?.trim() || "Untitled document"}</h3>
          <p>{hit.source?.trim() || "Source not provided"}</p>
        </div>
      </div>
      <p className="ehs-excerpt">{excerpt || "No text returned."}</p>
      {excerpt !== hit.text && <details className="ehs-details"><summary>Full returned text</summary><p className="ehs-fulltext">{hit.text}</p></details>}
      <details className="ehs-details ehs-provenance">
        <summary>Document identity &amp; provenance</summary>
        <dl>
          <dt>Document ID</dt><dd>{hit.doc_id}</dd>
          <dt>Chunk ID</dt><dd>{hit.chunk_id}</dd>
          <dt>Content SHA-256</dt><dd>{hit.content_sha256}</dd>
          <dt>Chunk revision SHA-256</dt><dd>{hit.chunk_revision_sha256}</dd>
          <dt>Document revision SHA-256</dt><dd>{hit.document_revision_sha256 ?? "Not provided"}</dd>
        </dl>
      </details>
    </article>
  );
}

export default function SearchWorkspace() {
  const [draft, setDraft] = useState<SearchDraft>(initialDraft);
  const [state, setState] = useState<SearchState>({ kind: "idle" });
  const controller = useRef<ReturnType<typeof createSearchController> | null>(null);
  const queryInput = useRef<HTMLTextAreaElement>(null);
  const kInput = useRef<HTMLInputElement>(null);
  const modeInput = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const instance = createSearchController(apiClient.search, setState);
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
  const queryCount = Array.from(draft.query).length;
  const invalidField = state.kind === "invalid" ? state.field : null;
  const request = "request" in state ? state.request : null;
  return (
    <div className="ehs-shell">
      <div className="ehs-intro">
        <div><h1>Search your document index</h1><p>Find relevant evidence using lexical, semantic, or hybrid retrieval.</p></div>
      </div>
      <form className="ehs-form" onSubmit={submit} noValidate aria-label="Document search">
        <div className="ehs-field-head"><label htmlFor="search-query">Search query</label><span id="query-count" className={queryCount > 4096 ? "ehs-count ehs-invalid" : "ehs-count"}>{queryCount.toLocaleString("en-US")} / 4,096</span></div>
        <textarea id="search-query" ref={queryInput} rows={3} value={draft.query} onChange={(e) => setDraft((old) => ({ ...old, query: e.target.value }))} placeholder="Enter a question, phrase or keywords…" aria-describedby={`query-count${invalidField === "query" ? " search-error" : ""}`} aria-invalid={invalidField === "query"} required />
        <div className="ehs-controls">
          <fieldset className="ehs-mode" aria-describedby={invalidField === "mode" ? "search-error" : undefined}>
            <legend>Retrieval mode</legend>
            <div className="ehs-mode-options">{modes.map((mode, index) => <label className="ehs-mode-option" key={mode.value}>
              <input ref={index === 0 ? modeInput : undefined} type="radio" name="retrieval-mode" value={mode.value} checked={draft.mode === mode.value} onChange={() => setDraft((old) => ({ ...old, mode: mode.value }))} />
              <span className="ehs-mode-label">{mode.label}<small>{mode.description}</small></span>
            </label>)}</div>
          </fieldset>
          <div className="ehs-k"><label htmlFor="top-k">Top K</label><input ref={kInput} id="top-k" type="number" min={1} max={50} step={1} inputMode="numeric" value={draft.k} onChange={(e) => setDraft((old) => ({ ...old, k: e.target.value }))} aria-invalid={invalidField === "k"} aria-describedby={`k-help${invalidField === "k" ? " search-error" : ""}`} required /><small id="k-help">1–50 results</small></div>
          <div className="ehs-actions"><button type="submit" className="ehs-primary">{loading ? "Search again" : "Search"}</button>{loading && <button className="ehs-secondary" type="button" onClick={() => controller.current?.cancel()}>Cancel</button>}</div>
        </div>
        {state.kind === "invalid" && <p className="ehs-error" id="search-error" role="alert">{state.message}</p>}
      </form>
      <section className="ehs-results-area" aria-labelledby="results-heading" aria-busy={loading}>
        <div className="ehs-results-title"><h2 id="results-heading">Search results</h2>{state.kind === "success" && <span>{state.data.hits.length} returned</span>}</div>
        {request && <p className="ehs-request-label">Query: <strong>{request.query}</strong> · {modeLabels[request.mode]} · Top {request.k}</p>}
        <div aria-live="polite" role="status" className="ehs-status" aria-atomic="true">
          {state.kind === "idle" && "Enter a query to retrieve documents from the configured backend."}
          {state.kind === "invalid" && "Search not sent."}
          {loading && "Retrieving documents…"}
          {state.kind === "cancelled" && "Search cancelled. No results displayed."}
          {state.kind === "success" && (state.data.hits.length ? `${state.data.hits.length} ranked results returned.` : "No matching documents returned.")}
        </div>
        {state.kind === "error" && <div className="ehs-error ehs-error-panel" role="alert"><strong>Search unsuccessful</strong><p>{errorMessages[state.code]}</p>{state.httpStatus !== null && <small>HTTP status: {state.httpStatus}</small>}</div>}
        {loading && <div className="ehs-progress" aria-hidden="true"><span /></div>}
        {state.kind === "success" && <div className="ehs-result-layout">
          <div className="ehs-result-list">
            {state.data.hits.length === 0 ? <div className="ehs-empty"><h3>No results</h3><p>Try a different query or retrieval mode.</p></div> : state.data.hits.map((hit, position) => <ResultCard key={`${hit.rank}:${hit.chunk_id}:${position}`} hit={hit} />)}
          </div>
          <aside className="ehs-diagnostics" aria-label="Search diagnostics">
            <h3>Response diagnostics</h3>
            <dl className="ehs-timings">
              <dt>Browser HTTP round trip</dt><dd>{milliseconds(state.elapsedMs)}</dd>
              <dt>Backend service</dt><dd>{milliseconds(state.data.service_ms)}</dd>
              <dt>Retrieval</dt><dd>{milliseconds(state.data.retrieval_ms)}</dd>
              <dt>Reranking</dt><dd>{milliseconds(state.data.rerank_ms)}</dd>
            </dl>
            <p className="ehs-diagnostic-note">Timings are for this request, not a latency benchmark.</p>
            <div className="ehs-index"><h4>Index</h4><p>{state.data.index_id}</p><details className="ehs-details"><summary>Corpus fingerprint</summary><p className="ehs-hash">{state.data.corpus_fingerprint_sha256}</p></details></div>
          </aside>
        </div>}
      </section>
    </div>
  );
}
