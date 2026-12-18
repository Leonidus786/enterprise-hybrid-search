import type { ClientOptions, ClientResult, ClientErrorCode } from "../../lib/api/client";
import type { Components } from "../../lib/api/contract.generated";

export type SearchMode = NonNullable<Components["SearchRequest"]["mode"]>;
export type SearchDraft = { query: string; mode: string; k: string };
export type SearchRequest = { query: string; mode: SearchMode; k: number };
type SearchResult = Components["SearchResult"];
type SearchCall = (request: SearchRequest, options: ClientOptions) => Promise<ClientResult<SearchResult>>;
export const initialDraft: SearchDraft = { query: "", mode: "hybrid", k: "10" };
export const modeLabels: Record<SearchMode, string> = { bm25: "BM25", dense: "Dense", hybrid: "Hybrid" };
export type SearchState =
  | { kind: "idle" }
  | { kind: "invalid"; field: keyof SearchDraft; message: string }
  | { kind: "loading"; request: SearchRequest }
  | { kind: "cancelled"; request: SearchRequest }
  | { kind: "error"; request: SearchRequest; code: ClientErrorCode; httpStatus: number | null }
  | { kind: "success"; request: SearchRequest; data: SearchResult; elapsedMs: number };
export type Validation = { ok: true; request: SearchRequest } | { ok: false; field: keyof SearchDraft; message: string };

export function validateDraft(draft: SearchDraft): Validation {
  const query = draft.query.trim();
  if (!query) return { ok: false, field: "query", message: "Enter a search query." };
  const points = Array.from(draft.query);
  if (points.length > 4096) return { ok: false, field: "query", message: "Use at most 4,096 Unicode characters." };
  if (points.some((point) => point.length === 1 && point.charCodeAt(0) >= 0xd800 && point.charCodeAt(0) <= 0xdfff)) {
    return { ok: false, field: "query", message: "The query contains an invalid Unicode character." };
  }
  if (draft.mode !== "bm25" && draft.mode !== "dense" && draft.mode !== "hybrid") {
    return { ok: false, field: "mode", message: "Select a supported retrieval mode." };
  }
  const k = Number(draft.k);
  if (!/^[0-9]+$/.test(draft.k) || !Number.isInteger(k) || k < 1 || k > 50) {
    return { ok: false, field: "k", message: "Top K must be a whole number from 1 to 50." };
  }
  return { ok: true, request: { query, mode: draft.mode, k } };
}

export const errorMessages: Record<ClientErrorCode, string> = {
  invalid_request: "The backend rejected the request. Check your query and settings.",
  aborted: "The request was cancelled.",
  timeout: "The search timed out. Try again when the service is available.",
  network_error: "Could not reach the search service. Check your local connection.",
  invalid_response: "The service returned an unexpected response. Results were not displayed.",
  forbidden: "The request was blocked by the local service boundary.",
  unauthorized: "The server could not authenticate to the backend.",
  too_large: "The request exceeds the allowed size.",
  unavailable: "The retrieval service is busy or not ready. Try again later.",
  upstream_timeout: "The backend exceeded its service deadline.",
  http_error: "The search service returned an error.",
};

// A new submission invalidates the previous request before starting another.
// Abort is cooperative; identity checks protect the UI even if a caller ignores it.
export function createSearchController(search: SearchCall, publish: (state: SearchState) => void) {
  let active: { controller: AbortController; request: SearchRequest } | undefined;
  let disposed = false;
  function invalidate() {
    const previous = active;
    active = undefined;
    previous?.controller.abort();
    return previous;
  }
  async function submit(draft: SearchDraft) {
    if (disposed) return;
    invalidate();
    const validation = validateDraft(draft);
    if (!validation.ok) {
      publish({ kind: "invalid", field: validation.field, message: validation.message });
      return;
    }
    const request = validation.request;
    const current = { controller: new AbortController(), request };
    active = current;
    publish({ kind: "loading", request });
    let result: ClientResult<SearchResult>;
    try {
      result = await search(request, { signal: current.controller.signal });
    } catch {
      result = { ok: false, code: "network_error", httpStatus: null, elapsedMs: 0 };
    }
    if (disposed || active !== current || current.controller.signal.aborted) return;
    active = undefined;
    if (!result.ok) {
      if (result.code === "aborted") publish({ kind: "cancelled", request });
      else publish({ kind: "error", request, code: result.code, httpStatus: result.httpStatus });
    } else if (result.data.mode !== request.mode || result.data.k !== request.k) {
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

export function previewText(text: string, limit = 420): string {
  const points = Array.from(text);
  return points.length <= limit ? text : points.slice(0, limit).join("") + "…";
}
