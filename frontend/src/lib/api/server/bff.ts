import "server-only";
import type { ApiPath } from "../contract.generated";
import { handleBff, parseBffConfig } from "./bff-core";

// Read only at request time. Never export credentials or import this adapter in a Client Component.
export function route<P extends ApiPath>(request: Request, path: P): Promise<Response> {
  return handleBff(request, path, parseBffConfig(
    process.env.EHS_BFF_FRONTEND_ORIGIN,
    process.env.EHS_BFF_BACKEND_ORIGIN,
    process.env.EHS_BFF_API_KEY,
  ));
}
