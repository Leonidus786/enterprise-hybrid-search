import type { ClientErrorCode, ClientOptions, ClientResult } from "../../lib/api/client";
import type { Components, WireAnswer } from "../../lib/api/contract.generated";

export type AnswerMode = NonNullable<Components["AnswerRequest"]["mode"]>;
export type AnswerDraft = { query: string; mode: string; k: string };
export type AnswerRequest = { query: string; mode: AnswerMode; k: number };
type Answered = Extract<WireAnswer, { status: "answer" }>;
type Abstained = Extract<WireAnswer, { status: "abstain" }>;
type AnswerCall = (request: AnswerRequest, options: ClientOptions) => Promise<ClientResult<WireAnswer>>;
type Validation = { ok: true; request: AnswerRequest } | { ok: false; field: keyof AnswerDraft; message: string };
export const initialAnswerDraft: AnswerDraft = { query: "", mode: "hybrid", k: "10" };

export type AnswerState =
  | { kind: "idle" }
  | { kind: "invalid"; field: keyof AnswerDraft; message: string }
  | { kind: "loading"; request: AnswerRequest }
  | { kind: "cancelled"; request: AnswerRequest }
  | { kind: "error"; request: AnswerRequest; code: ClientErrorCode; httpStatus: number | null }
  | { kind: "answered"; request: AnswerRequest; data: Answered; elapsedMs: number }
  | { kind: "abstained"; request: AnswerRequest; data: Abstained; elapsedMs: number };

export function validateAnswerDraft(draft: AnswerDraft): Validation {
  const query = draft.query.trim();
  if (!query) return { ok: false, field: "query", message: "Enter a question." };
  const points = Array.from(draft.query);
  if (points.length > 4096) return { ok: false, field: "query", message: "Use at most 4,096 Unicode characters." };
  if (points.some((point) => point.length === 1 && point.charCodeAt(0) >= 0xd800 && point.charCodeAt(0) <= 0xdfff)) {
    return { ok: false, field: "query", message: "The question contains an invalid Unicode character." };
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

export const abstentionMessages: Record<Components["AbstentionReason"], string> = {
  no_retrieved_evidence: "No evidence was retrieved for this question.",
  no_evidence_within_token_budget: "No evidence could be included within the configured token budget.",
  insufficient_evidence: "The system found insufficient evidence to provide an answer.",
};

export const answerErrorMessages: Record<ClientErrorCode, string> = {
  invalid_request: "The backend rejected the request. Check your question and settings.",
  aborted: "The request was cancelled.",
  timeout: "The answer request timed out. The backend might still be processing the request.",
  network_error: "Could not reach the answer service. Check your local connection.",
  invalid_response: "The service returned an unexpected response. No answer or citations were displayed.",
  forbidden: "The request was blocked by the local service boundary.",
  unauthorized: "The server could not authenticate to the backend.",
  too_large: "The request exceeds the allowed size.",
  unavailable: "The answer service is busy, unavailable or not ready. Try again later.",
  upstream_timeout: "The backend exceeded its service deadline.",
  http_error: "The answer service returned an error.",
};

// The typed API client validates the wire schema. This guard adds request
// association and minimal display integrity. It is NOT a faithfulness evaluator.
export function matchesAnswerRequest(request: AnswerRequest, data: WireAnswer): boolean {
  if (data.mode !== request.mode || data.k !== request.k ||
      !data.index_id.trim() || !data.corpus_fingerprint_sha256.trim()) return false;
  if (data.status === "answer") {
    return !!data.answer.trim() && data.citations.length > 0 &&
      data.citations.every((citation) => citation.evidence_id.trim() && citation.doc_id.trim() && citation.chunk_id.trim());
  }
  return data.status === "abstain" && Object.prototype.hasOwnProperty.call(abstentionMessages, data.reason);
}

export function createAnswerController(answer: AnswerCall, publish: (state: AnswerState) => void) {
  let active: { controller: AbortController; request: AnswerRequest } | undefined;
  let disposed = false;
  function invalidate() {
    const previous = active;
    active = undefined;
    previous?.controller.abort();
    return previous;
  }
  async function submit(draft: AnswerDraft) {
    if (disposed) return;
    invalidate();
    const validation = validateAnswerDraft(draft);
    if (!validation.ok) { publish({ kind: "invalid", field: validation.field, message: validation.message }); return; }
    const request = validation.request;
    const current = { controller: new AbortController(), request };
    active = current;
    publish({ kind: "loading", request });
    let result: ClientResult<WireAnswer>;
    try {
      result = await answer(request, { signal: current.controller.signal });
    } catch {
      result = { ok: false, code: "network_error", httpStatus: null, elapsedMs: 0 };
    }
    if (disposed || active !== current || current.controller.signal.aborted) return;
    active = undefined;
    if (!result.ok) {
      if (result.code === "aborted") publish({ kind: "cancelled", request });
      else publish({ kind: "error", request, code: result.code, httpStatus: result.httpStatus });
    } else if (!matchesAnswerRequest(request, result.data)) {
      publish({ kind: "error", request, code: "invalid_response", httpStatus: null });
    } else if (result.data.status === "answer") {
      publish({ kind: "answered", request, data: result.data, elapsedMs: result.elapsedMs });
    } else {
      publish({ kind: "abstained", request, data: result.data, elapsedMs: result.elapsedMs });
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

export function formatOptionalMs(value: number | null): string {
  return value === null ? "Not reported" : `${value.toFixed(2)} ms`;
}
