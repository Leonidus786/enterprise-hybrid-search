import assert from "node:assert/strict";
import test from "node:test";
import { createCompareController, initialCompareDraft, validateCompareDraft, matchesCompareRequest, summarizeDocuments } from "../src/app/compare/compare-state.ts";
import { errorMessages } from "../src/app/search/search-state.ts";

// All replies here are synthetic; no real retrieval or latency claims.
const draft = (overrides = {}) => ({ ...initialCompareDraft, query: "evidence", ...overrides });
const request = { query: "evidence", modes: ["bm25", "dense", "hybrid"], k: 10 };
const hit = (rank, doc_id, chunk_id = `${doc_id}#0`) => ({ rank, doc_id, chunk_id, title: doc_id, source: null, text: "Synthetic text", content_sha256: "test", chunk_revision_sha256: "test", document_revision_sha256: null });
const result = (mode, hits = [], overrides = {}) => ({ mode, k: 10, index_id: "test-index", corpus_fingerprint_sha256: "test", hits, retrieval_ms: 1, rerank_ms: 0, service_ms: 2, ...overrides });
const data = (modes = request.modes) => ({ results: modes.map((mode) => result(mode)) });
const success = (req, override) => ({ ok: true, data: override ?? { results: req.modes.map((mode) => result(mode, [], { k: req.k })) }, elapsedMs: 5 });
function harness() {
  const calls = [], states = [];
  const controller = createCompareController((req, { signal }) => new Promise((resolve, reject) => calls.push({ req, signal, resolve, reject })), (state) => states.push(state));
  return { ...controller, calls, states, latest: () => states.at(-1) };
}

test("normalizes query and retains selected mode order", () => {
  assert.deepEqual(validateCompareDraft(draft({ query: "  evidence ", modes: ["hybrid","bm25"] })), { ok: true, request: { query: "evidence", modes: ["hybrid","bm25"], k: 10 } });
});
test("all two-mode and three-mode combinations and top K bounds", () => {
  for (const modes of [["bm25","dense"],["bm25","hybrid"],["dense","hybrid"],request.modes]) for (const k of ["1","50"]) assert.equal(validateCompareDraft(draft({ modes, k })).ok, true);
});
test("reject missing, duplicate, extra and unknown modes", () => {
  for (const modes of [[],["bm25"],["bm25","bm25"],["dense","hybrid","bm25","bm25"],["bm25","unknown"]]) assert.equal(validateCompareDraft(draft({ modes })).field, "modes");
});
test("reject blank and malformed Unicode queries", () => {
  for (const query of ["", " \n\t ", "a\ud800", "\udc00"]) assert.equal(validateCompareDraft(draft({ query })).field, "query");
});
test("Unicode boundary is counted in original draft code points", () => {
  assert.equal(validateCompareDraft(draft({ query: "🧪".repeat(4096) })).ok, true);
  assert.equal(validateCompareDraft(draft({ query: "🧪".repeat(4097) })).ok, false);
  assert.equal(validateCompareDraft(draft({ query: "a".repeat(4096) + " " })).ok, false);
});
test("reject invalid top K without coercing fractional or exponential input", () => {
  for (const k of ["","0","51","1.5","1e1","-1","NaN","Infinity"," 10 "]) assert.equal(validateCompareDraft(draft({ k })).field, "k");
});
test("accepted mode array is independent of draft array", () => {
  const d = draft({ modes: ["bm25","dense"] }); const v = validateCompareDraft(d); d.modes.push("hybrid"); assert.deepEqual(v.request.modes, ["bm25","dense"]);
});
test("exact mode set and empty hits accepted even with different mode order", () => {
  assert.equal(matchesCompareRequest(request, data(["dense","bm25","hybrid"])), true);
});
test("missing, extra, duplicated or unrequested result modes rejected", () => {
  assert.equal(matchesCompareRequest(request, data(["bm25","dense"])), false);
  assert.equal(matchesCompareRequest(request, data(["bm25","dense","hybrid","hybrid"])), false);
  assert.equal(matchesCompareRequest(request, data(["bm25","dense","dense"])), false);
  assert.equal(matchesCompareRequest({ ...request, modes: ["bm25","dense"] }, data(["bm25","hybrid"])), false);
});
test("different k, index or corpus fingerprint fails closed", () => {
  for (const overrides of [{ k: 11 },{ index_id: "different" },{ corpus_fingerprint_sha256: "different" },{ index_id: "" },{ corpus_fingerprint_sha256: "" }]) {
    const response = data(); response.results[1] = result("dense", [], overrides); assert.equal(matchesCompareRequest(request, response), false);
  }
});
test("too many hits, rank discontinuity, duplicate chunks and blank IDs rejected", () => {
  for (const hits of [[hit(2,"a")],[hit(1,"a"),hit(1,"b")],[hit(1,"a"),hit(2,"a")],[hit(1,"")],[hit(1,"a","")],Array.from({length:11},(_,i)=>hit(i+1,`d${i}`))]) {
    const response = data(); response.results[0] = result("bm25", hits); assert.equal(matchesCompareRequest(request,response), false);
  }
});
test("different chunks from the same document are valid", () => {
  const response = data(); response.results[0] = result("bm25", [hit(1,"a","a#0"),hit(2,"a","a#1")]); assert.equal(matchesCompareRequest(request,response), true);
});
test("document overlap uses unique IDs and best available rank without mutating hits", () => {
  const results = [
    result("bm25",[hit(1,"a"),hit(2,"a","a#1"),hit(3,"shared-pair"),hit(4,"only-b")]),
    result("dense",[hit(1,"shared-pair"),hit(2,"a"),hit(3,"only-d")]),
    result("hybrid",[hit(1,"a"),hit(2,"only-h")])
  ];
  const before = JSON.stringify(results); const summary = summarizeDocuments(results);
  assert.deepEqual(summary.counts,{ bm25: 3, dense: 3, hybrid: 2 });
  assert.equal(summary.union, 5); assert.equal(summary.sharedAll, 1); assert.equal(summary.exclusive, 3);
  assert.deepEqual(summary.rows[0].ranks,{ bm25: 1, dense: 2, hybrid: 1 });
  assert.deepEqual(summary.rows[1].ranks,{ bm25: 3, dense: 1 });
  assert.equal(JSON.stringify(results),before);
});
test("two-mode overlap and no-result modes", () => {
  let summary = summarizeDocuments([result("bm25",[hit(1,"a")]), result("dense",[hit(1,"a"),hit(2,"b")])]);
  assert.equal(summary.sharedAll,1); assert.equal(summary.exclusive,1);
  summary = summarizeDocuments([result("bm25",[]),result("dense",[])]);
  assert.deepEqual(summary.rows,[]); assert.equal(summary.union,0); assert.equal(summary.sharedAll,0); assert.equal(summary.exclusive,0);
});
test("document IDs are literal keys, not object properties", () => {
  const summary = summarizeDocuments([result("bm25",[hit(1,"__proto__"),hit(2,"constructor")]),result("dense",[hit(1,"__proto__")])]);
  assert.equal(summary.union,2); assert.equal(summary.sharedAll,1); assert.equal(summary.rows[0].docId,"__proto__");
});
test("valid comparison sends exactly one request and preserves returned payload", async () => {
  const h = harness(); const p = h.submit(draft()); assert.equal(h.calls.length,1); assert.equal(h.latest().kind,"loading");
  const reply = success(h.calls[0].req); h.calls[0].resolve(reply); await p;
  assert.equal(h.latest().kind,"success"); assert.equal(h.latest().data,reply.data); assert.equal(h.latest().elapsedMs,5);
});
test("invalid submission sends no request", async () => { const h = harness(); await h.submit(draft({ modes: ["bm25"] })); assert.equal(h.calls.length,0); assert.equal(h.latest().kind,"invalid"); });
test("semantic mismatch maps to sanitized invalid_response", async () => {
  const h = harness(); const p = h.submit(draft()); h.calls[0].resolve(success(h.calls[0].req,data(["bm25","dense"]))); await p;
  assert.equal(h.latest().kind,"error"); assert.equal(h.latest().code,"invalid_response");
});
test("superseded comparison aborts; stale success ignored", async () => {
  const h = harness(); const first = h.submit(draft()); const second = h.submit(draft({query:"new"})); assert.equal(h.calls[0].signal.aborted,true);
  h.calls[1].resolve(success(h.calls[1].req)); await second; const latest = h.latest();
  h.calls[0].resolve(success(h.calls[0].req)); await first; assert.equal(h.latest(),latest); assert.equal(latest.request.query,"new");
});
test("stale rejected comparison cannot overwrite current loading", async () => {
  const h = harness(); const first = h.submit(draft()); const second = h.submit(draft({query:"new"})); h.calls[0].reject(new Error("stale")); await first; assert.equal(h.latest().kind,"loading"); h.calls[1].resolve(success(h.calls[1].req)); await second; assert.equal(h.latest().kind,"success");
});
test("invalid resubmission aborts active request and ignores late success", async () => { const h = harness(); const p = h.submit(draft()); await h.submit(draft({k:"0"})); assert.equal(h.calls[0].signal.aborted,true); assert.equal(h.calls.length,1); h.calls[0].resolve(success(h.calls[0].req)); await p; assert.equal(h.latest().kind,"invalid"); });
test("cancel aborts immediately and ignores late result", async () => { const h = harness(); const p = h.submit(draft()); h.cancel(); assert.equal(h.calls[0].signal.aborted,true); h.calls[0].resolve(success(h.calls[0].req)); await p; assert.equal(h.latest().kind,"cancelled"); });
test("idle cancel does not publish and dispose blocks submissions", async () => { const h = harness(); h.cancel(); assert.equal(h.states.length,0); const p = h.submit(draft()); h.dispose(); assert.equal(h.calls[0].signal.aborted,true); h.calls[0].resolve(success(h.calls[0].req)); await p; await h.submit(draft()); assert.equal(h.calls.length,1); assert.equal(h.states.length,1); });
test("all client failures map to safe states without retry", async () => {
  for (const code of Object.keys(errorMessages)) { const h = harness(); const p = h.submit(draft()); h.calls[0].resolve({ok:false,code,httpStatus:null,elapsedMs:4}); await p; assert.equal(h.latest().kind,code === "aborted" ? "cancelled":"error"); assert.equal(h.calls.length,1); if (code !== "aborted") assert.equal(h.latest().code,code); }
});
test("unexpected rejection sanitized; no retry", async () => { const h = harness(); const p = h.submit(draft()); h.calls[0].reject(new Error("private upstream data")); await p; assert.equal(h.latest().code,"network_error"); assert.equal(JSON.stringify(h.latest()).includes("private upstream data"),false); assert.equal(h.calls.length,1); });
