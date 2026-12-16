// Local-demo transport core. Import ONLY from a server-only adapter (next batch).
// No browser route or environment lookup is implemented here.
import { operations } from "../contract.generated";
import type { ApiPath, RequestBody, ResponseBody, ResponseStatus, WireAnswer } from "../contract.generated";
import { isApiPath, validateRequest, validateResponse } from "../validation";

export const MAX_REQUEST_BYTES = 65536;
export const MAX_RESPONSE_BYTES = 8 * 1024 * 1024;
const TIMEOUT_MS: Record<ApiPath, number> = {
  "/health": 30000, "/ready": 30000, "/v1/search": 30000,
  "/v1/compare": 30000, "/v1/answer": 95000,
};
export type Config = Readonly<{ origin: string; apiKey: string }>;
export function parseLocalConfig(origin: unknown, apiKey: unknown): Config | null {
  // Intentionally only a literal IPv4 loopback address, no DNS, path, query or credentials.
  if (typeof origin !== "string" || origin.trim() !== origin || !/^http:\/\/127\.0\.0\.1:[1-9][0-9]{0,4}\/?$/.test(origin)) return null;
  const port = Number(origin.split(":")[2].replace(/\/$/, ""));
  if (port > 65535) return null;
  if (typeof apiKey !== "string" || apiKey.trim() !== apiKey || !/^[A-Za-z0-9._~-]{32,128}$/.test(apiKey)) return null;
  return Object.freeze({ origin: origin.replace(/\/$/, ""), apiKey });
}
type Success<P extends ApiPath> = P extends "/v1/answer" ? WireAnswer : ResponseBody<P, Extract<200, ResponseStatus<P>>>;
export type TransportResult<P extends ApiPath> =
  | { kind: "success"; status: 200; data: Success<P> }
  | { kind: "upstream_error"; status: number; readinessReason?: "lifespan_not_started" | "backend_not_configured" | "backend_initialization_failed" }
  | { kind: "failure"; code: "config" | "route" | "request" | "request_too_large" | "aborted" | "timeout" | "network" | "redirect" | "response_type" | "response_too_large" | "response_invalid" };
class TooLarge extends Error {}
function discard(response: Response) { if (response.body) void response.body.cancel().catch(() => undefined); }
async function readJson(response: Response): Promise<unknown> {
  const length = response.headers.get("content-length");
  if (length !== null && Number(length) > MAX_RESPONSE_BYTES) { discard(response); throw new TooLarge(); }
  if (!response.body) throw new Error("missing body");
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let total = 0;
  let text = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > MAX_RESPONSE_BYTES) throw new TooLarge();
      text += decoder.decode(value, { stream: true });
    }
    text += decoder.decode();
    return JSON.parse(text) as unknown;
  } catch (error) {
    void reader.cancel().catch(() => undefined);
    throw error;
  } finally { reader.releaseLock(); }
}

export async function callBackend<P extends ApiPath>(
  config: Config, path: P, body: RequestBody<P>, signal?: AbortSignal,
  // Dependency injection for isolated tests; route adapter must never supply user-controlled fetch.
  fetcher: typeof fetch = fetch,
): Promise<TransportResult<P>> {
  if (!isApiPath(path)) return { kind: "failure", code: "route" };
  // Validate again at the network boundary, even if a caller bypasses TypeScript.
  let checked: Config | null;
  try { checked = parseLocalConfig(config.origin, config.apiKey); } catch { checked = null; }
  if (!checked) return { kind: "failure", code: "config" };
  const request = validateRequest(path, body);
  if (!request.ok) return { kind: "failure", code: "request" };
  const op = operations[path];
  let serialized: string | undefined;
  if (op.method === "POST") {
    try { serialized = JSON.stringify(request.value); } catch { return { kind: "failure", code: "request" }; }
    if (serialized === undefined) return { kind: "failure", code: "request" };
    if (new TextEncoder().encode(serialized).byteLength > MAX_REQUEST_BYTES) return { kind: "failure", code: "request_too_large" };
  }
  if (signal?.aborted) return { kind: "failure", code: "aborted" };
  const controller = new AbortController();
  let timedOut = false;
  const abort = () => controller.abort();
  signal?.addEventListener("abort", abort, { once: true });
  const timer = setTimeout(() => { timedOut = true; controller.abort(); }, TIMEOUT_MS[path]);
  const aborted = (): TransportResult<P> => ({ kind: "failure", code: timedOut ? "timeout" : "aborted" });
  try {
    const headers = new Headers({ Accept: "application/json" });
    if (op.authenticated) headers.set("Authorization", `Bearer ${checked.apiKey}`);
    if (op.method === "POST") headers.set("Content-Type", "application/json");
    let response: Response;
    try {
      response = await fetcher(checked.origin + path, {
        method: op.method, headers, body: serialized, redirect: "manual", cache: "no-store",
        credentials: "omit", signal: controller.signal,
      });
    } catch { return controller.signal.aborted ? aborted() : { kind: "failure", code: "network" }; }
    if (controller.signal.aborted) { discard(response); return aborted(); }
    if (response.status >= 300 && response.status < 400) { discard(response); return { kind: "failure", code: "redirect" }; }
    if (!Object.prototype.hasOwnProperty.call(op.responses, String(response.status))) { discard(response); return { kind: "failure", code: "response_invalid" }; }
    if (response.headers.get("content-type")?.split(";", 1)[0].trim().toLowerCase() !== "application/json") {
      discard(response); return { kind: "failure", code: "response_type" };
    }
    let value: unknown;
    try { value = await readJson(response); } catch (error) {
      if (controller.signal.aborted) return aborted();
      return { kind: "failure", code: error instanceof TooLarge ? "response_too_large" : "response_invalid" };
    }
    if (controller.signal.aborted) return aborted();
    const validated = validateResponse(path, response.status as ResponseStatus<P>, value);
    if (!validated.ok) return { kind: "failure", code: "response_invalid" };
    if (response.status === 200) return { kind: "success", status: 200, data: validated.value as Success<P> };
    // Do not forward arbitrary upstream detail/ctx/input (can contain secrets or user input).
    if (path === "/ready" && response.status === 503) {
      const reason = (validated.value as { reason: "lifespan_not_started" | "backend_not_configured" | "backend_initialization_failed" }).reason;
      return { kind: "upstream_error", status: 503, readinessReason: reason };
    }
    return { kind: "upstream_error", status: response.status };
  } finally { clearTimeout(timer); signal?.removeEventListener("abort", abort); }
}
