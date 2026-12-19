import assert from "node:assert/strict";
import test from "node:test";
import { citationQuoteStatus, citationEntries } from "../src/app/answer/citation-view.ts";

// Synthetic contract-shaped fixtures, not model or scientific outputs.
const citation = (overrides = {}) => ({
  rank: 1, evidence_id: "E1", doc_id: "doc-1", chunk_id: "doc-1#0",
  title: "Synthetic title", source: "Synthetic corpus",
  text: "First line.\n🧪 Second line.",
  quote: "🧪 Second line.",
  content_sha256: "a".repeat(64), chunk_revision_sha256: "b".repeat(64),
  document_revision_sha256: "c".repeat(64), ...overrides,
});

test("null quote is unavailable, not an exact match", () => {
  assert.equal(citationQuoteStatus(citation({ quote: null })), "not_provided");
});
test("empty and whitespace-only quotes are not matched", () => {
  for (const quote of ["", "  ", "\n\t"]) assert.equal(citationQuoteStatus(citation({ quote })), "empty");
});
test("literal Unicode quote contained in evidence is an exact text match", () => {
  assert.equal(citationQuoteStatus(citation()), "exact");
});
test("case and whitespace differences are not silently normalized", () => {
  for (const quote of ["second line.", "First line. 🧪 Second line.", "🧪 Second  line."]) {
    assert.equal(citationQuoteStatus(citation({ quote })), "not_exact");
  }
});
test("nonempty quote with no returned text is not an exact match", () => {
  assert.equal(citationQuoteStatus(citation({ text: "" })), "not_exact");
});
test("a quote equal to the complete returned text matches", () => {
  assert.equal(citationQuoteStatus(citation({ quote: "First line.\n🧪 Second line." })), "exact");
});
test("duplicate evidence IDs and chunk IDs remain separate in response order", () => {
  const first = Object.freeze(citation({ rank: 4, quote: null }));
  const second = Object.freeze(citation({ rank: 1, quote: "First line." }));
  const third = Object.freeze(citation({ evidence_id: "E2", doc_id: "doc-2", chunk_id: "doc-2#0" }));
  const source = Object.freeze([first, second, third]);
  const entries = citationEntries(source);
  assert.equal(entries.length, 3);
  assert.equal(new Set(entries.map(entry => entry.key)).size, 3);
  assert.equal(entries[0].citation, first);
  assert.equal(entries[1].citation, second);
  assert.equal(entries[2].citation, third);
});
test("nullable and whitespace-only title and source use explicit fallbacks", () => {
  for (const missing of [null, "", "   "]) {
    const [entry] = citationEntries([citation({ title: missing, source: missing })]);
    assert.ok(entry, "Expected entry for supplied citation");
    assert.equal(entry.title, "Untitled document");
    assert.equal(entry.source, "Source not provided");
  }
});
test("evidence text, quote, rank, document identity and revision fields are preserved verbatim", () => {
  const original = Object.freeze(citation({
    title: "  Original title  ", source: "  corpus  ", evidence_id: "__proto__",
    text: "<script>not executable</script>\n& 🧪", quote: "<script>not executable</script>",
    document_revision_sha256: null,
  }));
  const [entry] = citationEntries([original]);
  assert.ok(entry, "Expected entry for supplied citation");
  assert.equal(entry.citation, original);
  assert.equal(entry.title, "Original title");
  assert.equal(entry.source, "corpus");
  assert.equal(entry.quoteStatus, "exact");
  assert.equal(entry.citation.text, "<script>not executable</script>\n& 🧪");
  assert.equal(entry.citation.document_revision_sha256, null);
});
test("empty citation collection adds no invented entries", () => {
  assert.deepEqual(citationEntries([]), []);
});
