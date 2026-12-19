"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import { apiClient } from "../../lib/api/client";
import type { Components } from "../../lib/api/contract.generated";
import { errorMessages, modeLabels, previewText } from "../search/search-state";
import { compareModes, createCompareController, initialCompareDraft, summarizeDocuments, type CompareDraft, type CompareState } from "./compare-state";

type Hit = Components["SearchHit"];
type Comparison = Extract<CompareState, { kind: "success" }>;
function ms(value: number) { return `${value.toFixed(2)} ms`; }
const descriptions = { bm25: "Keyword matching", dense: "Semantic matching", hybrid: "Lexical + semantic" };

function CompareHit({ hit }: { hit: Hit }) {
  const excerpt = previewText(hit.text, 220);
  return (
    <article className="ehs-result ehs-compare-hit">
      <div className="ehs-result-head">
        <span className="ehs-rank" aria-label={`Rank ${hit.rank}`}>#{hit.rank}</span>
        <div className="ehs-result-name"><h4>{hit.title?.trim() || "Untitled document"}</h4><p>{hit.source?.trim() || "Source not provided"}</p></div>
      </div>
      <p className="ehs-excerpt">{excerpt || "No text returned."}</p>
      {excerpt !== hit.text && <details className="ehs-details"><summary>Full returned text</summary><p className="ehs-fulltext">{hit.text}</p></details>}
      <details className="ehs-details ehs-provenance"><summary>Document identity &amp; provenance</summary>
        <dl><dt>Document ID</dt><dd>{hit.doc_id}</dd><dt>Chunk ID</dt><dd>{hit.chunk_id}</dd><dt>Content SHA-256</dt><dd>{hit.content_sha256}</dd><dt>Chunk revision SHA-256</dt><dd>{hit.chunk_revision_sha256}</dd><dt>Document revision SHA-256</dt><dd>{hit.document_revision_sha256 ?? "Not provided"}</dd></dl>
      </details>
    </article>
  );
}

function ComparisonResults({ state }: { state: Comparison }) {
  const [filter, setFilter] = useState<"all" | "shared" | "exclusive">("all");
  const results = state.data.results;
  const summary = summarizeDocuments(results);
  const reference = state.request.modes[0];
  const rows = summary.rows.filter((row) => filter === "all" || (filter === "shared" ? row.modeCount === results.length : row.modeCount === 1));
  return (
    <div className="ehs-compare-output">
      <div className="ehs-compare-summary">
        <div><span>Unique documents</span><strong>{summary.union}</strong></div>
        <div><span>In every selected mode</span><strong>{summary.sharedAll}</strong></div>
        <div><span>In only one mode</span><strong>{summary.exclusive}</strong></div>
        <div><span>Browser HTTP round trip</span><strong>{ms(state.elapsedMs)}</strong></div>
      </div>
      <section className="ehs-compare-panel" aria-label="Document overlap">
        <h3>Document overlap &amp; ranks</h3>
        <p className="ehs-diagnostic-note">Each document ID is counted once. Ranks are the best returned chunk rank per mode. A dash means the document was not returned. Overlap is not a relevance or accuracy metric.</p>
        <div className="ehs-compare-filters" aria-label="Document overlap filter">
          <button type="button" aria-pressed={filter === "all"} onClick={() => setFilter("all")}>All ({summary.union})</button>
          <button type="button" aria-pressed={filter === "shared"} onClick={() => setFilter("shared")}>In every mode ({summary.sharedAll})</button>
          <button type="button" aria-pressed={filter === "exclusive"} onClick={() => setFilter("exclusive")}>In only one ({summary.exclusive})</button>
        </div>
        <p className="ehs-diagnostic-note">Rank changes in parentheses are relative to {modeLabels[reference]} when both modes returned the document. Negative = earlier rank; positive = later rank.</p>
        <div className="ehs-compare-table-wrap" tabIndex={0} role="region" aria-label="Scrollable document rank table">
          <table className="ehs-compare-table">
            <thead><tr><th scope="col">Document</th>{state.request.modes.map((mode) => <th key={mode} scope="col">{modeLabels[mode]}</th>)}</tr></thead>
            <tbody>{rows.map((row) => <tr key={row.docId}><th scope="row"><span>{row.title?.trim() || "Untitled document"}</span><small>ID: {row.docId}</small></th>
              {state.request.modes.map((mode) => {
                const rank = row.ranks[mode];
                const base = row.ranks[reference];
                const delta = mode !== reference && rank !== undefined && base !== undefined ? rank - base : null;
                return <td key={mode}>{rank === undefined ? "—" : `#${rank}`}{delta !== null && <small>({delta > 0 ? "+" : ""}{delta})</small>}</td>;
              })}</tr>)}
              {!rows.length && <tr><td colSpan={state.request.modes.length + 1}>No documents in this selection.</td></tr>}
            </tbody>
          </table>
        </div>
        <details className="ehs-details"><summary>Index and corpus fingerprint</summary><p className="ehs-hash">{results[0].index_id}</p><p className="ehs-hash">{results[0].corpus_fingerprint_sha256}</p></details>
      </section>
      <section aria-label="Ranked mode results">
        <h3 className="ehs-compare-heading">Results by mode</h3>
        <p className="ehs-diagnostic-note">Per-mode backend timings are reported fields for this request, not a repeated latency benchmark. Do not sum them to estimate browser time.</p>
        <div className="ehs-compare-columns" data-count={results.length}>
          {state.request.modes.map((mode) => {
            const result = results.find((item) => item.mode === mode);
            if (!result) return null; // semantic guard rejects this before rendering
            return (
              <section key={mode} className="ehs-compare-column" aria-label={`${modeLabels[mode]} results`}>
                <div className="ehs-compare-mode-head">
                  <h3>{modeLabels[mode]}</h3>
                  <p>{result.hits.length} ranked hits · {summary.counts[mode] ?? 0} unique documents</p>
                  <dl className="ehs-timings"><dt>Backend service</dt><dd>{ms(result.service_ms)}</dd><dt>Retrieval</dt><dd>{ms(result.retrieval_ms)}</dd><dt>Reranking</dt><dd>{ms(result.rerank_ms)}</dd></dl>
                </div>
                {result.hits.length ? result.hits.map((hit) => <CompareHit key={hit.chunk_id} hit={hit} />) : <div className="ehs-empty"><p>No matching documents returned.</p></div>}
              </section>
            );
          })}
        </div>
      </section>
    </div>
  );
}

export default function CompareWorkspace() {
  const [draft, setDraft] = useState<CompareDraft>(initialCompareDraft);
  const [state, setState] = useState<CompareState>({ kind: "idle" });
  const controller = useRef<ReturnType<typeof createCompareController> | null>(null);
  const queryInput = useRef<HTMLTextAreaElement>(null);
  const kInput = useRef<HTMLInputElement>(null);
  const modeInput = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const instance = createCompareController(apiClient.compare, setState);
    controller.current = instance;
    return () => { instance.dispose(); controller.current = null; };
  }, []);
  useEffect(() => {
    if (state.kind !== "invalid") return;
    if (state.field === "query") queryInput.current?.focus();
    if (state.field === "k") kInput.current?.focus();
    if (state.field === "modes") modeInput.current?.focus();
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
      <div className="ehs-intro"><h1>Compare retrieval modes</h1><p>Inspect ranked results for the same query across two or three retrieval strategies.</p></div>
      <form className="ehs-form" onSubmit={submit} noValidate aria-label="Retrieval comparison">
        <div className="ehs-field-head"><label htmlFor="compare-query">Search query</label><span id="compare-count" className={count > 4096 ? "ehs-count ehs-invalid" : "ehs-count"}>{count.toLocaleString("en-US")} / 4,096</span></div>
        <textarea id="compare-query" ref={queryInput} rows={3} required value={draft.query} onChange={(e) => setDraft((old) => ({ ...old, query: e.target.value }))} placeholder="Enter a question, phrase or keywords…" aria-invalid={invalid === "query"} aria-describedby={`compare-count${invalid === "query" ? " compare-error" : ""}`} />
        <div className="ehs-controls">
          <fieldset className="ehs-mode" aria-describedby={`compare-mode-help${invalid === "modes" ? " compare-error" : ""}`}>
            <legend>Retrieval modes</legend>
            <div className="ehs-mode-options">{compareModes.map((mode, index) => <label className="ehs-mode-option" key={mode}>
              <input ref={index === 0 ? modeInput : undefined} type="checkbox" name="comparison-mode" value={mode} checked={draft.modes.includes(mode)} onChange={(event) => { const checked = event.target.checked; setDraft((old) => ({ ...old, modes: compareModes.filter((item) => item === mode ? checked : old.modes.includes(item)) })); }} />
              <span className="ehs-mode-label">{modeLabels[mode]}<small>{descriptions[mode]}</small></span>
            </label>)}</div>
            <small id="compare-mode-help">Select 2–3 modes; requires a neural-enabled backend.</small>
          </fieldset>
          <div className="ehs-k"><label htmlFor="compare-k">Top K</label><input id="compare-k" ref={kInput} type="number" min={1} max={50} step={1} inputMode="numeric" required value={draft.k} onChange={(e) => setDraft((old) => ({ ...old, k: e.target.value }))} aria-invalid={invalid === "k"} aria-describedby={`compare-k-help${invalid === "k" ? " compare-error" : ""}`} /><small id="compare-k-help">1–50 per mode</small></div>
          <div className="ehs-actions"><button type="submit" className="ehs-primary">{loading ? "Compare again" : "Compare"}</button>{loading && <button type="button" className="ehs-secondary" onClick={() => controller.current?.cancel()}>Cancel</button>}</div>
        </div>
        {state.kind === "invalid" && <p className="ehs-error" id="compare-error" role="alert">{state.message}</p>}
      </form>
      <section className="ehs-results-area" aria-labelledby="compare-results-heading" aria-busy={loading}>
        <div className="ehs-results-title"><h2 id="compare-results-heading">Comparison results</h2></div>
        {request && <p className="ehs-request-label">Query: <strong>{request.query}</strong> · {request.modes.map((mode) => modeLabels[mode]).join(" / ")} · Top {request.k} per mode</p>}
        <div className="ehs-status" aria-live="polite" role="status" aria-atomic="true">
          {state.kind === "idle" && "Submit a query to compare the selected modes."}
          {state.kind === "invalid" && "Comparison not sent."}
          {loading && "Retrieving and comparing documents…"}
          {state.kind === "cancelled" && "Comparison cancelled. No results displayed."}
          {state.kind === "success" && `${state.data.results.length} mode results returned.`}
        </div>
        {loading && <div className="ehs-progress" aria-hidden="true"><span /></div>}
        {state.kind === "error" && <div className="ehs-error ehs-error-panel" role="alert"><strong>Comparison unsuccessful</strong><p>{errorMessages[state.code]}</p>{state.httpStatus !== null && <small>HTTP status: {state.httpStatus}</small>}</div>}
        {state.kind === "success" && <ComparisonResults state={state} />}
      </section>
    </div>
  );
}
