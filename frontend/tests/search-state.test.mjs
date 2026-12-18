import assert from "node:assert/strict";
import test from "node:test";
import { createSearchController, initialDraft, validateDraft, previewText, errorMessages } from "../src/app/search/search-state.ts";

// Synthetic test replies exercise UI state only. No real retrieval claims.
const draft = (overrides = {}) => ({ ...initialDraft, query: "evidence", ...overrides });
const data = (request, overrides = {}) => ({ mode: request.mode, k: request.k, index_id: "TEST_INDEX", corpus_fingerprint_sha256: "test", hits: [], retrieval_ms: 1, rerank_ms: 0, service_ms: 2, ...overrides });
const success = (request, overrides = {}) => ({ ok: true, data: data(request, overrides), elapsedMs: 4 });
function harness() {
  const states = [], calls = [];
  const controller = createSearchController((request, { signal }) => new Promise((resolve, reject) => calls.push({ request, signal, resolve, reject })), (state) => states.push(state));
  return { ...controller, calls, states, latest: () => states.at(-1) };
}

test("default request and explicit normalization", () => {
  assert.deepEqual(validateDraft(draft({ query: "  evidence  " })), { ok: true, request: { query: "evidence", mode: "hybrid", k: 10 } });
});
test("all retrieval modes and boundary top K", () => {
  for (const mode of ["bm25", "dense", "hybrid"]) for (const k of ["1", "50"]) assert.equal(validateDraft(draft({ mode, k })).ok, true);
});
test("blank queries are rejected", () => { for (const query of ["", "   ", "\t\n"]) assert.equal(validateDraft(draft({ query })).ok, false); });
test("4096 Unicode code points accepted, 4097 rejected", () => {
  assert.equal(validateDraft(draft({ query: "🧪".repeat(4096) })).ok, true);
  assert.equal(validateDraft(draft({ query: "🧪".repeat(4097) })).ok, false);
  assert.equal(validateDraft(draft({ query: "a".repeat(4096) + " " })).ok, false);
});
test("lone surrogate is rejected", () => { assert.equal(validateDraft(draft({ query: "a\ud800" })).ok, false); });
test("invalid mode rejected", () => { assert.equal(validateDraft(draft({ mode: "other" })).ok, false); });
test("invalid numeric top K rejected", () => { for (const k of ["", "0", "51", "-1", "1.5", "1e1", "NaN", "Infinity", " 10 "]) assert.equal(validateDraft(draft({ k })).ok, false, k); });
test("invalid request never invokes search", async () => { const h = harness(); await h.submit(draft({ query: "" })); assert.equal(h.calls.length, 0); assert.equal(h.latest().kind, "invalid"); });
test("loading and empty successful response", async () => { const h = harness(); const p = h.submit(draft()); assert.equal(h.latest().kind, "loading"); h.calls[0].resolve(success(h.calls[0].request)); await p; assert.equal(h.latest().kind, "success"); assert.deepEqual(h.latest().data.hits, []); assert.equal(h.latest().elapsedMs, 4); });
test("result payload preserved without sorting or fake scores", async () => { const h = harness(); const p = h.submit(draft()); const hit = (rank, chunk_id) => ({ rank, chunk_id, doc_id: `doc-${chunk_id}`, title: null, source: null, text: "Synthetic test text", content_sha256: "test", chunk_revision_sha256: "test", document_revision_sha256: null }); const hits = [hit(2, "b"), hit(1, "a")]; const response = success(h.calls[0].request, { hits }); h.calls[0].resolve(response); await p; assert.equal(h.latest().data, response.data); });
test("superseded request is aborted and late success ignored", async () => { const h = harness(); const p1 = h.submit(draft({ query: "first" })); const p2 = h.submit(draft({ query: "second" })); assert.equal(h.calls[0].signal.aborted, true); h.calls[1].resolve(success(h.calls[1].request)); await p2; const latest = h.latest(), count = h.states.length; h.calls[0].resolve(success(h.calls[0].request)); await p1; assert.equal(h.latest(), latest); assert.equal(h.states.length, count); assert.equal(latest.request.query, "second"); });
test("stale failure cannot overwrite an active request", async () => { const h = harness(); const p1 = h.submit(draft()); const p2 = h.submit(draft({ query: "new" })); h.calls[0].reject(new Error("stale")); await p1; assert.equal(h.latest().kind, "loading"); h.calls[1].resolve(success(h.calls[1].request)); await p2; assert.equal(h.latest().kind, "success"); });
test("invalid new submit also invalidates previous request", async () => { const h = harness(); const p1 = h.submit(draft()); await h.submit(draft({ k: "0" })); assert.equal(h.calls[0].signal.aborted, true); assert.equal(h.calls.length, 1); h.calls[0].resolve(success(h.calls[0].request)); await p1; assert.equal(h.latest().kind, "invalid"); });
test("cancel aborts immediately and ignores late reply", async () => { const h = harness(); const p = h.submit(draft()); h.cancel(); assert.equal(h.calls[0].signal.aborted, true); assert.equal(h.latest().kind, "cancelled"); h.calls[0].resolve(success(h.calls[0].request)); await p; assert.equal(h.latest().kind, "cancelled"); });
test("cancel while idle does not publish", () => { const h = harness(); h.cancel(); assert.equal(h.states.length, 0); });
test("dispose aborts without publishing and blocks new requests", async () => { const h = harness(); const p = h.submit(draft()); h.dispose(); assert.equal(h.calls[0].signal.aborted, true); h.calls[0].resolve(success(h.calls[0].request)); await p; await h.submit(draft()); h.cancel(); assert.equal(h.states.length, 1); assert.equal(h.calls.length, 1); });
test("all declared client failures become safe states", async () => { for (const code of Object.keys(errorMessages)) { const h = harness(); const p = h.submit(draft()); h.calls[0].resolve({ ok: false, code, httpStatus: null, elapsedMs: 4 }); await p; assert.equal(h.latest().kind, code === "aborted" ? "cancelled" : "error"); if (code !== "aborted") assert.equal(h.latest().code, code); } });
test("unexpected rejection is sanitized", async () => { const h = harness(); const p = h.submit(draft()); h.calls[0].reject(new Error("private upstream details")); await p; assert.equal(h.latest().code, "network_error"); assert.equal(JSON.stringify(h.latest()).includes("private upstream details"), false); });
test("mismatched response mode is rejected", async () => { const h = harness(); const p = h.submit(draft()); h.calls[0].resolve(success(h.calls[0].request, { mode: "bm25" })); await p; assert.equal(h.latest().code, "invalid_response"); });
test("mismatched response k is rejected", async () => { const h = harness(); const p = h.submit(draft()); h.calls[0].resolve(success(h.calls[0].request, { k: 11 })); await p; assert.equal(h.latest().code, "invalid_response"); });
test("preview preserves Unicode boundaries and untrusted markup as text", () => { assert.equal(previewText("a🧪b", 2), "a🧪…"); assert.equal(previewText("<script>not HTML</script>"), "<script>not HTML</script>"); });
