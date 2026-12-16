import { connection } from "next/server";
import { route } from "@/lib/api/server/bff";

export async function GET(request: Request): Promise<Response> {
  await connection();
  return route(request, "/health");
}
