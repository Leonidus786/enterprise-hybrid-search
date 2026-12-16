// Local-only BFF boundary. No environment access or framework dependencies here.
import { operations } from "../contract.generated";
import type { ApiPath, RequestBody } from "../contract.generated";
import { isApiPath, validateRequest } from "../validation";
import { callBackend, MAX_REQUEST_BYTES, parseLocalConfig } from "./transport-core";
import type { Config, TransportResult } from "./transport-core";

export type BffConfig = Readonly<{ frontendOrigin: string; backend: Config }>;
export function parseBffConfig(frontendOrigin: unknown, backendOrigin: unknown, key: unknown): BffConfig | null {
  if (typeof frontendOrigin !== "string" || frontendOrigin.trim() !== frontendOrigin || !/^http:\/\/127\.0\.0\.1:[1-9][0-9]{0,4}$/.test(frontendOrigin)) return null;
  const port = Number(frontendOrigin.split(":")[2]);
  if (port > 65535 || port === 80) return null; // explicit non-default port avoids browser origin normalization
  const backend = parseLocalConfig(backendOrigin, key);
  if (!backend || new URL(backend.origin).origin === frontendOrigin) return null;
  return Object.freeze({ frontendOrigin, backend });
}
const BODY_TIMEOUT_MS = 10000;
class BodyFailure extends Error {
  constructor(readonly status: number, readonly code: string) { super(code); }
}
function json(data: unknown, status: number): Response {
  return Response.json(data, { status, headers: {
    "Cache-Control": "no-store, private", "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer", "Cross-Origin-Resource-Policy": "same-origin",
  } });
}
function error(status: number, code: string, extra: Record<string, unknown> = {}): Response {
  return json({ error: { code, ...extra } }, status);
}
function cancelBody(req: Request) { if (req.body && !req.body.locked) void req.body.cancel().catch(() => undefined); }
async function readBody(req: Request): Promise<unknown> {
  const length = req.headers.get("content-length");
  if (length !== null && !/^[0-9]+$/.test(length)) throw new BodyFailure(400, "invalid_framing");
  if (length !== null && Number(length) > MAX_REQUEST_BYTES) throw new BodyFailure(413, "body_too_large");
  if (!req.body) throw new BodyFailure(400, "invalid_json");
  if (req.signal.aborted) throw new BodyFailure(408, "request_aborted");
  const reader = req.body.getReader();
  let timer: ReturnType<typeof setTimeout> | undefined;
  let onAbort: (() => void) | undefined;
  const stopped = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new BodyFailure(408, "body_timeout")), BODY_TIMEOUT_MS);
    onAbort = () => reject(new BodyFailure(408, "request_aborted"));
    req.signal.addEventListener("abort", onAbort, { once: true });
  });
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let text = ""; let total = 0;
  try {
    for (;;) {
      const { done, value } = await Promise.race([reader.read(), stopped]);
      if (done) break;
      total += value.byteLength;
      if (total > MAX_REQUEST_BYTES) throw new BodyFailure(413, "body_too_large");
      text += decoder.decode(value, { stream: true });
    }
    if (length !== null && Number(length) !== total) throw new BodyFailure(400, "invalid_framing");
    return JSON.parse(text + decoder.decode()) as unknown;
  } catch (e) {
    void reader.cancel().catch(() => undefined);
    if (e instanceof BodyFailure) throw e;
    throw new BodyFailure(400, "invalid_json");
  } finally {
    clearTimeout(timer);
    if (onAbort) req.signal.removeEventListener("abort", onAbort);
    reader.releaseLock();
  }
}
function safeResult<P extends ApiPath>(result: TransportResult<P>, key: string): Response {
  if (result.kind === "success") {
    // A trusted upstream is expected not to return the service credential. Fail closed if it does.
    if (JSON.stringify(result.data).includes(key)) return error(502, "upstream_response_invalid");
    return json(result.data, 200);
  }
  if (result.kind === "upstream_error") {
    return error(result.status, "upstream_error", { upstream_status: result.status, ...(result.readinessReason ? { readiness_reason: result.readinessReason } : {}) });
  }
  switch (result.code) {
    case "config": return error(503, "backend_not_configured");
    case "route": return error(404, "route_not_allowed");
    case "request": return error(422, "invalid_request");
    case "request_too_large": return error(413, "body_too_large");
    case "aborted": return error(408, "request_aborted");
    case "timeout": return error(504, "upstream_timeout");
    default: return error(502, "upstream_" + result.code);
  }
}
export async function handleBff<P extends ApiPath>(req: Request, path: P, config: BffConfig | null, fetcher: typeof fetch = fetch): Promise<Response> {
  const reject = (status: number, code: string) => { cancelBody(req); return error(status, code); };
  if (!isApiPath(path)) return reject(404, "route_not_allowed");
  const checked = config && parseBffConfig(config.frontendOrigin, config.backend.origin, config.backend.apiKey);
  if (!checked) return reject(503, "backend_not_configured");
  const host = new URL(checked.frontendOrigin).host;
  // Do not derive trusted origin from attacker-supplied Host or forwarded headers.
  const origin = req.headers.get("origin");
  const forwardedHost = req.headers.get("x-forwarded-host");
  const site = req.headers.get("sec-fetch-site");
  if (req.headers.get("host") !== host || (forwardedHost !== null && forwardedHost !== host) ||
      (origin !== null && origin !== checked.frontendOrigin) || (site !== null && site !== "same-origin" && site !== "none")) {
    return reject(403, "origin_not_allowed");
  }
  const url = new URL(req.url);
  if (url.pathname !== "/api/ehs" + path.replace(/^\/v1/, "") || url.search) return reject(400, "invalid_route_url");
  if (req.method !== operations[path].method) return reject(405, "method_not_allowed");
  if (req.method === "POST" && origin !== checked.frontendOrigin) return reject(403, "origin_required");
  const encoding = req.headers.get("content-encoding");
  if (encoding !== null && encoding.toLowerCase() !== "identity") return reject(415, "unsupported_encoding");
  let body: unknown = undefined;
  if (req.method === "POST") {
    if (req.headers.get("content-type")?.split(";", 1)[0].trim().toLowerCase() !== "application/json") return reject(415, "unsupported_content_type");
    try { body = await readBody(req); }
    catch (e) { return e instanceof BodyFailure ? reject(e.status, e.code) : reject(400, "invalid_json"); }
  } else if (req.body) return reject(400, "unexpected_body");
  const validated = validateRequest(path, body);
  if (!validated.ok) return reject(422, "invalid_request");
  try {
    return safeResult(await callBackend(checked.backend, path, validated.value as RequestBody<P>, req.signal, fetcher), checked.backend.apiKey);
  } catch { return error(502, "upstream_failure"); }
}
