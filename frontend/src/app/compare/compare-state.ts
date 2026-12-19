import type { ClientOptions, ClientResult, ClientErrorCode } from "../../lib/api/client";
import type { Components } from "../../lib/api/contract.generated";

export type Mode = Components["SearchResult"]["mode"];
export type CompareDraft = { query: string; modes: string[]; k: string };
export type CompareRequest = { query: string; modes: Mode[]; k: number };
type CompareResult = Components["CompareResult"];
type SearchResult = Components["SearchResult"];
type CompareCall = (request: CompareRequest, options: ClientOptions) => Promise<ClientResult<CompareResult>>;

export const compareModes = ["bm25", "dense", "hybrid"] as const;
export const initialCompareDraft: CompareDraft = { query: "", modes: [...compareModes], k: "10" };
export type CompareState =
  | { kind: "idle" }
  | { kind: "invalid"; field: keyof CompareDraft; message: string }
  | { kind: "loading"; request: CompareRequest }
  | { kind: "cancelled"; request: CompareRequest }
  | { kind: "error"; request: CompareRequest; code: ClientErrorCode; httpStatus: number | null }
  | { kind: "success"; request: CompareRequest; data: CompareResult; elapsedMs: number };
type Validation = { ok: true; request: CompareRequest } | { ok: false; field: keyof CompareDraft; message: string };

function isMode(value: string): value is Mode {
  return value === "bm25" || value === "dense" || value === "hybrid";
}

export function validateCompareDraft(draft: CompareDraft): Validation {
  const query = draft.query.trim();
  if (!query) return { ok: false, field: "query", message: "Enter a comparison query." };
  const points = Array.from(draft.query);
  if (points.length > 4096) return { ok: false, field: "query", message: "Use at most 4,096 Unicode characters." };
  if (points.some((point) => point.length === 1 && point.charCodeAt(0) >= 0xd800 && point.charCodeAt(0) <= 0xdfff)) {
    return { ok: false, field: "query", message: "The query contains an invalid Unicode character." };
  }
  if (draft.modes.length < 2 || draft.modes.length > 3 || !draft.modes.every(isMode) || new Set(draft.modes).size !== draft.modes.length) {
    return { ok: false, field: "modes", message: "Select two or three distinct retrieval modes." };
  }
  const k = Number(draft.k);
  if (!/^[0-9]+$/.test(draft.k) || !Number.isInteger(k) || k < 1 || k > 50) {
    return { ok: false, field: "k", message: "Top K must be a whole number from 1 to 50." };
  }
  return { ok: true, request: { query, modes: draft.modes.filter(isMode), k } };
}

// The API client already checks the JSON schema. These are comparison-specific
// invariants needed before displaying cross-mode ranks and document overlap.
export function matchesCompareRequest(request: CompareRequest, data: CompareResult): boolean {
  if (data.results.length !== request.modes.length) return false;
  const seen = new Set<Mode>();
  const first = data.results[0];
  if (!first || !first.index_id || !first.corpus_fingerprint_sha256) return false;
  for (const result of data.results) {
    if (!request.modes.includes(result.mode) || seen.has(result.mode) || result.k !== request.k ||
        result.index_id !== first.index_id || result.corpus_fingerprint_sha256 !== first.corpus_fingerprint_sha256 ||
        result.hits.length > request.k) return false;
    seen.add(result.mode);
    const chunks = new Set<string>();
    for (let i = 0; i < result.hits.length; i++) {
      const hit = result.hits[i];
      if (hit.rank !== i + 1 || !hit.doc_id || !hit.chunk_id || chunks.has(hit.chunk_id)) return false;
      chunks.add(hit.chunk_id);
    }
  }
  return seen.size === request.modes.length;
}

export type DocumentRow = {
  docId: string;
  title: string | null;
  ranks: Partial<Record<Mode, number>>;
  modeCount: number;
};

// The document ID is the comparison unit; multiple chunks of a document
// contribute once, using the best returned rank in each mode. All original
// chunk hits and their ranks remain unchanged in the response and UI.
export function summarizeDocuments(results: readonly SearchResult[]) {
  const docs = new Map<string, DocumentRow>();
  const counts: Partial<Record<Mode, number>> = {};
  for (const result of results) {
    const seen = new Set<string>();
    for (const hit of result.hits) {
      seen.add(hit.doc_id);
      let row = docs.get(hit.doc_id);
      if (!row) {
        row = { docId: hit.doc_id, title: hit.title, ranks: {}, modeCount: 0 };
        docs.set(hit.doc_id, row);
      }
      if (!row.title && hit.title) row.title = hit.title;
      const old = row.ranks[result.mode];
      if (old === undefined) { row.modeCount++; row.ranks[result.mode] = hit.rank; }
      else row.ranks[result.mode] = Math.min(old, hit.rank);
    }
    counts[result.mode] = seen.size;
  }
  const rows = [...docs.values()];
  return {
    rows,
    counts,
    union: rows.length,
    sharedAll: rows.filter((row) => row.modeCount === results.length).length,
    exclusive: rows.filter((row) => row.modeCount === 1).length,
  };
}

export function createCompareController(compare: CompareCall, publish: (state: CompareState) => void) {
  let active: { controller: AbortController; request: CompareRequest } | undefined;
  let disposed = false;
  function invalidate() {
    const previous = active;
    active = undefined;
    previous?.controller.abort();
    return previous;
  }
  async function submit(draft: CompareDraft) {
    if (disposed) return;
    invalidate();
    const validation = validateCompareDraft(draft);
    if (!validation.ok) { publish({ kind: "invalid", field: validation.field, message: validation.message }); return; }
    const request = validation.request;
    const current = { controller: new AbortController(), request };
    active = current;
    publish({ kind: "loading", request });
    let result: ClientResult<CompareResult>;
    try {
      result = await compare(request, { signal: current.controller.signal });
    } catch {
      result = { ok: false, code: "network_error", httpStatus: null, elapsedMs: 0 };
    }
    if (disposed || active !== current || current.controller.signal.aborted) return;
    active = undefined;
    if (!result.ok) {
      if (result.code === "aborted") publish({ kind: "cancelled", request });
      else publish({ kind: "error", request, code: result.code, httpStatus: result.httpStatus });
    } else if (!matchesCompareRequest(request, result.data)) {
      publish({ kind: "error", request, code: "invalid_response", httpStatus: null });
    } else {
      publish({ kind: "success", request, data: result.data, elapsedMs: result.elapsedMs });
    }
  }
  return {
    submit,
    cancel() {
      if (disposed) return;
      const previous = invalidate();
      if (previous) publish({ kind: "cancelled", request: previous.request });
    },
    dispose() { disposed = true; invalidate(); },
  };
}
