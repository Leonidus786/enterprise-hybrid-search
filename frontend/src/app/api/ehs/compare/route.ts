import { route } from "@/lib/api/server/bff";

export async function POST(request: Request): Promise<Response> {
  return route(request, "/v1/compare");
}
