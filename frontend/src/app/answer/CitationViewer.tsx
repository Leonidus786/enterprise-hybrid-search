import type { Components } from "../../lib/api/contract.generated";
import { citationEntries, type QuoteStatus } from "./citation-view";

const quoteNotes: Record<QuoteStatus, string> = {
  not_provided: "No quote was supplied by the backend.",
  empty: "The backend returned an empty or whitespace-only quote.",
  exact: "The quote appears verbatim in the returned evidence text.",
  not_exact: "The quote is not an exact substring of the returned evidence text.",
};

export default function CitationViewer({ citations }: { citations: readonly Components["AnswerCitation"][] }) {
  return (
    <section className="ehs-answer-panel" aria-label="Returned citations">
      <h3>Returned citations ({citations.length})</h3>
      <p className="ehs-diagnostic-note">Expand a citation to inspect its returned quote, evidence text and provenance. Text matching alone does not establish factual support or faithfulness.</p>
      <ul className="ehs-answer-citations">
        {citationEntries(citations).map(({ key, citation, title, source, quoteStatus }) => (
          <li key={key}>
            <details className="ehs-citation">
              <summary>
                <strong>{citation.evidence_id} · {title}</strong>
                <small>{source} · Retrieval rank {citation.rank}</small>
                <small>Document: {citation.doc_id}</small>
              </summary>
              <div className="ehs-citation-body">
                <h4>Returned quote</h4>
                <p className="ehs-citation-note" data-quote-status={quoteStatus}>{quoteNotes[quoteStatus]}</p>
                {citation.quote !== null && quoteStatus !== "empty" && <blockquote className="ehs-citation-quote">{citation.quote}</blockquote>}
                <h4>Full returned evidence text</h4>
                <p className="ehs-citation-text">{citation.text.trim() ? citation.text : "No evidence text returned."}</p>
                <h4>Document and chunk provenance</h4>
                <dl className="ehs-citation-provenance">
                  <dt>Evidence ID</dt><dd>{citation.evidence_id}</dd>
                  <dt>Document ID</dt><dd>{citation.doc_id}</dd>
                  <dt>Chunk ID</dt><dd>{citation.chunk_id}</dd>
                  <dt>Retrieval rank</dt><dd>{citation.rank}</dd>
                  <dt>Source</dt><dd>{source}</dd>
                  <dt>Content SHA-256</dt><dd className="ehs-citation-hash">{citation.content_sha256}</dd>
                  <dt>Chunk revision SHA-256</dt><dd className="ehs-citation-hash">{citation.chunk_revision_sha256}</dd>
                  <dt>Document revision SHA-256</dt><dd className="ehs-citation-hash">{citation.document_revision_sha256 ?? "Not provided"}</dd>
                </dl>
                <p className="ehs-diagnostic-note">Identity and revision fields are reported by the backend, not independently recomputed by this view.</p>
              </div>
            </details>
          </li>
        ))}
      </ul>
    </section>
  );
}
