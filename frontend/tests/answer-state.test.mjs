import assert from "node:assert/strict";
import test from "node:test";
import { abstentionMessages, answerErrorMessages, createAnswerController, formatOptionalMs, initialAnswerDraft, matchesAnswerRequest, validateAnswerDraft } from "../src/app/answer/answer-state.ts";

// Synthetic contract-level replies. No model call, factual accuracy or latency claim.
const draft = (overrides = {}) => ({ ...initialAnswerDraft, query: "question", ...overrides });
const req = { query: "question", mode: "hybrid", k: 10 };
const metadata = { mode: "hybrid", k: 10, index_id: "test-index", corpus_fingerprint_sha256: "test", provider: "test", model: null, provider_called: true, retrieved_count: 2, selected_count: 1, estimated_prompt_tokens: 100, provider_ms: 4, service_ms: 10 };
const citation = { rank: 2, doc_id: "doc", chunk_id: "doc#0", evidence_id: "E1", title: null, source: null, text: "Synthetic evidence.", quote: null, content_sha256: "test", chunk_revision_sha256: "test", document_revision_sha256: null };
const answered = (overrides = {}) => ({ ...metadata, status: "answer", answer: "Synthetic answer.", citations: [{ ...citation }], ...overrides });
const abstained = (reason, overrides = {}) => ({ ...metadata, status: "abstain", reason, ...overrides });
const success = (data, elapsedMs = 15) => ({ ok: true, data, elapsedMs });
const failure = (code, httpStatus = null) => ({ ok: false, code, httpStatus, elapsedMs: 1 });
function harness() {
  const calls = [], states = [];
  const controller = createAnswerController((request, { signal }) => new Promise((resolve, reject) => calls.push({ request, signal, resolve, reject })), (state) => states.push(state));
  return { ...controller, calls, states, latest: () => states.at(-1) };
}

test("default request and trimmed question", () => {
  assert.deepEqual(validateAnswerDraft(draft({ query: "  question  " })), { ok: true, request: req });
});
test("all allowed retrieval modes and top K boundaries", () => {
  for (const mode of ["bm25", "dense", "hybrid"]) for (const k of ["1", "50"]) assert.equal(validateAnswerDraft(draft({ mode, k })).ok, true);
});
test("empty and whitespace-only questions rejected", () => {
  for (const query of ["", "  \t\n"]) assert.equal(validateAnswerDraft(draft({ query })).field, "query");
});
test("4096 Unicode code points accepted and 4097 rejected", () => {
  assert.equal(validateAnswerDraft(draft({ query: "🧪".repeat(4096) })).ok, true);
  for (const query of ["🧪".repeat(4097), "a".repeat(4096) + " "]) assert.equal(validateAnswerDraft(draft({ query })).field, "query");
});
test("lone high and low surrogates rejected", () => {
  for (const query of ["a\ud800", "\udc00"]) assert.equal(validateAnswerDraft(draft({ query })).field, "query");
});
test("invalid mode rejected", () => {
  assert.equal(validateAnswerDraft(draft({ mode: "unknown" })).field, "mode");
});
test("invalid K rejected without exponent or fractional coercion", () => {
  for (const k of ["", "0", "51", "1.5", "1e1", "-1", "NaN", "Infinity", " 10 "]) assert.equal(validateAnswerDraft(draft({ k })).field, "k");
});
test("answered and all three abstention reasons accepted", () => {
  assert.equal(matchesAnswerRequest(req, answered()), true);
  for (const reason of Object.keys(abstentionMessages)) assert.equal(matchesAnswerRequest(req, abstained(reason)), true);
});
test("mode, k, index and corpus identity mismatches rejected", () => {
  for (const overrides of [{ mode: "dense" }, { k: 11 }, { index_id: " " }, { corpus_fingerprint_sha256: "" }]) {
    assert.equal(matchesAnswerRequest(req, answered(overrides)), false);
    assert.equal(matchesAnswerRequest(req, abstained("insufficient_evidence", overrides)), false);
  }
});
test("blank answer and missing citations rejected", () => {
  for (const overrides of [{ answer: " " }, { citations: [] }]) assert.equal(matchesAnswerRequest(req, answered(overrides)), false);
});
test("blank citation evidence, doc and chunk identities rejected", () => {
  for (const field of ["evidence_id", "doc_id", "chunk_id"]) assert.equal(matchesAnswerRequest(req, answered({ citations: [{ ...citation, [field]: " " }] })), false);
});
test("nullable quotes and repeated evidence references preserved", () => {
  const data = answered({ citations: [citation, { ...citation, quote: "Synthetic evidence." }] });
  assert.equal(matchesAnswerRequest(req, data), true);
  assert.equal(data.citations[0].quote, null);
});
test("unknown and prototype-name abstention reasons rejected", () => {
  for (const reason of ["unexpected", "toString", "__proto__"]) assert.equal(matchesAnswerRequest(req, abstained(reason)), false);
});
test("nullable timings are not represented as zero", () => {
  assert.equal(formatOptionalMs(null), "Not reported");
  assert.equal(formatOptionalMs(0), "0.00 ms");
  assert.equal(formatOptionalMs(10.123), "10.12 ms");
});
test("valid question sends exactly one request and returns unchanged answer", async () => {
  const h = harness(); const p = h.submit(draft());
  assert.deepEqual(h.calls[0].request, req); assert.equal(h.latest().kind, "loading");
  const data = answered(); h.calls[0].resolve(success(data)); await p;
  assert.equal(h.calls.length, 1); assert.equal(h.latest().kind, "answered"); assert.equal(h.latest().data, data); assert.equal(h.latest().elapsedMs, 15);
});
test("abstention remains distinct from error and answered states", async () => {
  for (const reason of Object.keys(abstentionMessages)) {
    const h = harness(); const p = h.submit(draft()); const data = abstained(reason);
    h.calls[0].resolve(success(data)); await p;
    assert.equal(h.latest().kind, "abstained"); assert.equal(h.latest().data, data); assert.equal("answer" in h.latest().data, false);
  }
});
test("invalid draft sends no request", async () => {
  const h = harness(); await h.submit(draft({ query: "" }));
  assert.equal(h.calls.length, 0); assert.equal(h.latest().kind, "invalid");
});
test("semantic mismatch fails closed without displaying payload", async () => {
  const h = harness(); const p = h.submit(draft());
  h.calls[0].resolve(success(answered({ k: 11 }))); await p;
  assert.deepEqual(h.latest(), { kind: "error", request: req, code: "invalid_response", httpStatus: null });
});
test("all safe client errors and abort mapped without automatic retry", async () => {
  for (const code of Object.keys(answerErrorMessages)) {
    const h = harness(); const p = h.submit(draft()); h.calls[0].resolve(failure(code, code === "unavailable" ? 503 : null)); await p;
    assert.equal(h.latest().kind, code === "aborted" ? "cancelled" : "error");
    if (code !== "aborted") assert.equal(h.latest().code, code);
    assert.equal(h.calls.length, 1);
  }
});
test("unexpected exception sanitized", async () => {
  const h = harness(); const p = h.submit(draft());
  h.calls[0].reject(new Error("private internal details")); await p;
  assert.equal(h.latest().code, "network_error"); assert.equal(JSON.stringify(h.latest()).includes("private"), false);
});
test("superseding request aborts old request and ignores stale success", async () => {
  const h = harness(); const a = h.submit(draft()); const b = h.submit(draft({ query: "new" }));
  assert.equal(h.calls[0].signal.aborted, true);
  h.calls[1].resolve(success(abstained("insufficient_evidence"))); await b;
  const latest = h.latest(); h.calls[0].resolve(success(answered())); await a; assert.equal(h.latest(), latest); assert.equal(latest.request.query, "new");
});
test("stale rejection cannot overwrite current loading", async () => {
  const h = harness(); const a = h.submit(draft()); const b = h.submit(draft({ query: "new" }));
  h.calls[0].reject(new Error("stale")); await a; assert.equal(h.latest().kind, "loading");
  h.calls[1].resolve(success(answered())); await b; assert.equal(h.latest().kind, "answered");
});
test("invalid resubmission clears previous answer request and rejects late result", async () => {
  const h = harness(); const p = h.submit(draft()); await h.submit(draft({ k: "51" }));
  assert.equal(h.calls[0].signal.aborted, true); const latest = h.latest();
  h.calls[0].resolve(success(answered())); await p; assert.equal(h.latest(), latest); assert.equal(latest.kind, "invalid");
});
test("cancel is immediate, idempotent and ignores late reply", async () => {
  const h = harness(); const p = h.submit(draft()); h.cancel();
  const latest = h.latest(); assert.equal(latest.kind, "cancelled"); assert.equal(h.calls[0].signal.aborted, true);
  h.cancel(); h.calls[0].resolve(success(answered())); await p; assert.equal(h.latest(), latest);
});
test("disposal aborts active request and never publishes late state", async () => {
  const h = harness(); h.cancel(); assert.equal(h.states.length, 0);
  const p = h.submit(draft()); const latest = h.latest(); h.dispose(); assert.equal(h.calls[0].signal.aborted, true);
  h.calls[0].resolve(success(answered())); await p; await h.submit(draft({ query: "new" }));
  assert.equal(h.latest(), latest); assert.equal(h.calls.length, 1);
});
test("manual resubmission after upstream timeout can recover", async () => {
  const h = harness(); const a = h.submit(draft()); h.calls[0].resolve(failure("upstream_timeout", 504)); await a;
  assert.equal(h.latest().httpStatus, 504); assert.equal(h.calls.length, 1);
  const b = h.submit(draft()); h.calls[1].resolve(success(answered())); await b;
  assert.equal(h.latest().kind, "answered"); assert.equal(h.calls.length, 2);
});
