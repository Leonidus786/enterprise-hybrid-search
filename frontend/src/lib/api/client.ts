// Browser-safe, same-origin client. No server imports, credentials or arbitrary URLs.
import type { ApiPath, Components, RequestBody, WireAnswer } from "./contract.generated";
import { validateAnswer, validateRequest, validateComponent } from "./validation";

type Successes = { "/health": Components["HealthResponse"]; "/ready": Components["RetrievalReady"]; "/v1/search": Components["SearchResult"]; "/v1/compare": Components["CompareResult"]; "/v1/answer": WireAnswer };
export type ClientErrorCode = "invalid_request" | "aborted" | "timeout" | "network_error" | "invalid_response" | "forbidden" | "unauthorized" | "too_large" | "unavailable" | "upstream_timeout" | "http_error";
export type ClientResult<T> = { ok: true; data: T; elapsedMs: number } | { ok: false; code: ClientErrorCode; httpStatus: number | null; elapsedMs: number };
export type ClientOptions = { signal?: AbortSignal };
const routes = { "/health": "/api/ehs/health", "/ready": "/api/ehs/ready", "/v1/search": "/api/ehs/search", "/v1/compare": "/api/ehs/compare", "/v1/answer": "/api/ehs/answer" } as const;
const validators = {
  "/health": (v: unknown) => validateComponent("HealthResponse", v),
  "/ready": (v: unknown) => validateComponent("RetrievalReady", v),
  "/v1/search": (v: unknown) => validateComponent("SearchResult", v),
  "/v1/compare": (v: unknown) => validateComponent("CompareResult", v),
  "/v1/answer": validateAnswer,
};
const MAX_BYTES = 8 * 1024 * 1024;
function httpCode(status: number): ClientErrorCode {
  switch (status) {
    case 401: return "unauthorized";
    case 403: return "forbidden";
    case 413: return "too_large";
    case 422: return "invalid_request";
    case 503: return "unavailable";
    case 504: return "upstream_timeout";
    default: return "http_error";
  }
}
async function readJson(response: Response): Promise<unknown> {
  if (response.headers.get("content-type")?.split(";", 1)[0].trim().toLowerCase() !== "application/json" || !response.body) throw new Error("invalid_response");
  const declared = response.headers.get("content-length");
  if (declared !== null && (!/^\d+$/.test(declared) || Number(declared) > MAX_BYTES)) throw new Error("invalid_response");
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let total = 0, text = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > MAX_BYTES) throw new Error("invalid_response");
      text += decoder.decode(value, { stream: true });
    }
    return JSON.parse(text + decoder.decode()) as unknown;
  } catch (error) { void reader.cancel().catch(() => undefined); throw error; }
  finally { reader.releaseLock(); }
}
export function createApiClient(fetcher: typeof fetch = fetch) {
  async function call<P extends ApiPath>(path: P, body: RequestBody<P>, options: ClientOptions = {}): Promise<ClientResult<Successes[P]>> {
    const start = performance.now();
    const elapsed = () => Math.max(0, performance.now() - start);
    const fail = (code: ClientErrorCode, httpStatus: number | null = null): ClientResult<Successes[P]> => ({ ok: false, code, httpStatus, elapsedMs: elapsed() });
    if (options.signal?.aborted) return fail("aborted");
    if (!validateRequest(path, body).ok) return fail("invalid_request");
    const controller = new AbortController();
    let timedOut = false;
    const abort = () => controller.abort();
    options.signal?.addEventListener("abort", abort, { once: true });
    if (options.signal?.aborted) controller.abort();
    const timer = setTimeout(() => { timedOut = true; controller.abort(); }, path === "/v1/answer" ? 115000 : 50000);
    let status: number | null = null;
    try {
      const payload = body === undefined ? undefined : JSON.stringify(body);
      if (payload !== undefined && new TextEncoder().encode(payload).byteLength > 65536) return fail("too_large");
      const response = await fetcher(routes[path], { method: payload === undefined ? "GET" : "POST", ...(payload === undefined ? {} : { body: payload, headers: { "Content-Type": "application/json" } }), cache: "no-store", credentials: "omit", redirect: "error", signal: controller.signal });
      status = response.status;
      if (controller.signal.aborted) { if (response.body) void response.body.cancel().catch(() => undefined); return fail(timedOut ? "timeout" : "aborted", status); }
      if (status !== 200) { if (response.body) void response.body.cancel().catch(() => undefined); return fail(httpCode(status), status); }
      let value: unknown;
      try { value = await readJson(response); }
      catch { if (response.body && !response.body.locked) void response.body.cancel().catch(() => undefined); return fail(timedOut ? "timeout" : options.signal?.aborted ? "aborted" : "invalid_response", status); }
      if (controller.signal.aborted) return fail(timedOut ? "timeout" : "aborted", status);
      const validated = validators[path](value);
      if (!validated.ok) return fail("invalid_response", status);
      // The validator map has exactly the same keys and corresponding types as Successes.
      return { ok: true, data: validated.value as Successes[P], elapsedMs: elapsed() };
    } catch { return fail(timedOut ? "timeout" : options.signal?.aborted ? "aborted" : "network_error", status); }
    finally { clearTimeout(timer); options.signal?.removeEventListener("abort", abort); }
  }
  return {
    health: (o?: ClientOptions) => call("/health", undefined, o),
    ready: (o?: ClientOptions) => call("/ready", undefined, o),
    search: (body: Components["SearchRequest"], o?: ClientOptions) => call("/v1/search", body, o),
    compare: (body: Components["CompareRequest"], o?: ClientOptions) => call("/v1/compare", body, o),
    answer: (body: Components["AnswerRequest"], o?: ClientOptions) => call("/v1/answer", body, o),
  };
}
export const apiClient = createApiClient();
