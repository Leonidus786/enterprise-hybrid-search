import { operations, schemas } from "./contract.generated";
import type { ApiPath, Components, RequestBody, ResponseBody, ResponseStatus, WireAnswer } from "./contract.generated";

// Deliberately limited to the frozen OpenAPI schema vocabulary. No coercion,
// defaults, mutation, remote references or arbitrary schema input.
type Schema = {
  readonly title?: string;
  readonly description?: string;
  readonly default?: unknown;
  readonly $ref?: string;
  readonly type?: string;
  readonly enum?: readonly unknown[];
  readonly const?: unknown;
  readonly properties?: Readonly<Record<string, Schema>>;
  readonly required?: readonly string[];
  readonly additionalProperties?: boolean;
  readonly anyOf?: readonly Schema[];
  readonly oneOf?: readonly Schema[];
  readonly items?: Schema;
  readonly minItems?: number;
  readonly maxItems?: number;
  readonly minLength?: number;
  readonly maxLength?: number;
  readonly minimum?: number;
  readonly maximum?: number;
  readonly discriminator?: { readonly propertyName: string; readonly mapping: Readonly<Record<string, string>> };
};
export type Validation<T> = { ok: true; value: T } | { ok: false; issue: string };
const own = (o: object, k: string) => Object.prototype.hasOwnProperty.call(o, k);
function isObject(v: unknown): v is Record<string, unknown> {
  if (v === null || typeof v !== "object" || Array.isArray(v)) return false;
  const proto = Object.getPrototypeOf(v);
  return proto === Object.prototype || proto === null;
}
function resolve(ref: string): Schema | undefined {
  const prefix = "#/components/schemas/";
  if (!ref.startsWith(prefix)) return undefined;
  const name = ref.slice(prefix.length);
  return own(schemas, name) ? schemas[name as keyof typeof schemas] : undefined;
}
function check(s: Schema, v: unknown, depth = 0): string | null {
  if (depth > 64) return "depth";
  const next = (child: Schema, val: unknown) => check(child, val, depth + 1);
  if (s.$ref) {
    const target = resolve(s.$ref);
    return target ? next(target, v) : "reference";
  }
  if (own(s, "const") && v !== s.const) return "const";
  if (s.enum && !s.enum.includes(v)) return "enum";
  if (s.discriminator) {
    if (!isObject(v) || !own(v, s.discriminator.propertyName)) return "discriminator";
    const tag = v[s.discriminator.propertyName];
    if (typeof tag !== "string" || !own(s.discriminator.mapping, tag)) return "discriminator";
    const target = resolve(s.discriminator.mapping[tag]);
    if (!target || next(target, v) !== null) return "discriminator_schema";
  }
  if (s.anyOf && !s.anyOf.some(child => next(child, v) === null)) return "anyOf";
  if (s.oneOf && s.oneOf.filter(child => next(child, v) === null).length !== 1) return "oneOf";
  switch (s.type) {
    case "object": {
      if (!isObject(v)) return "object";
      if (s.required?.some(k => !own(v, k))) return "required";
      for (const k of Object.keys(v)) {
        if (s.properties && own(s.properties, k)) {
          const issue = next(s.properties[k], v[k]);
          if (issue) return issue;
        } else if (s.additionalProperties === false) return "additionalProperties";
      }
      break;
    }
    case "array": {
      if (!Array.isArray(v)) return "array";
      if (s.minItems !== undefined && v.length < s.minItems) return "minItems";
      if (s.maxItems !== undefined && v.length > s.maxItems) return "maxItems";
      if (s.items) for (let i = 0; i < v.length; i++) {
        if (!own(v, String(i))) return "array_hole";
        const issue = next(s.items, v[i]);
        if (issue) return issue;
      }
      break;
    }
    case "string": {
      if (typeof v !== "string") return "string";
      const len = Array.from(v).length;
      if (s.minLength !== undefined && len < s.minLength) return "minLength";
      if (s.maxLength !== undefined && len > s.maxLength) return "maxLength";
      break;
    }
    case "integer":
    case "number":
      if (typeof v !== "number" || !Number.isFinite(v)) return "number";
      if (s.type === "integer" && !Number.isInteger(v)) return "integer";
      if (s.minimum !== undefined && v < s.minimum) return "minimum";
      if (s.maximum !== undefined && v > s.maximum) return "maximum";
      break;
    case "boolean": if (typeof v !== "boolean") return "boolean"; break;
    case "null": if (v !== null) return "null"; break;
    case undefined: break;
    default: return "unsupported_type";
  }
  return null;
}
function validated<T>(s: Schema, value: unknown): Validation<T> {
  const issue = check(s, value);
  return issue === null ? { ok: true, value: value as T } : { ok: false, issue };
}
export function isApiPath(path: string): path is ApiPath { return own(operations, path); }
export function validateComponent<N extends keyof Components>(name: N, value: unknown): Validation<Components[N]> {
  if (!own(schemas, name)) return { ok: false, issue: "component" };
  return validated<Components[N]>(schemas[name], value);
}
export function validateRequest<P extends ApiPath>(path: P, value: unknown): Validation<RequestBody<P>> {
  if (!isApiPath(path)) return { ok: false, issue: "route" };
  const s = operations[path].request;
  if (s === null) return value === undefined ? { ok: true, value: value as RequestBody<P> } : { ok: false, issue: "unexpected_body" };
  return validated<RequestBody<P>>(s, value);
}
export function validateResponse<P extends ApiPath, S extends ResponseStatus<P>>(path: P, status: S, value: unknown): Validation<ResponseBody<P, S>> {
  if (!isApiPath(path)) return { ok: false, issue: "route" };
  const map: Readonly<Record<string, Schema>> = operations[path].responses;
  const key = String(status);
  if (!own(map, key)) return { ok: false, issue: "status" };
  return validated<ResponseBody<P, S>>(map[key], value);
}
export function validateAnswer(value: unknown): Validation<WireAnswer> {
  return validated<WireAnswer>(operations["/v1/answer"].responses["200"], value);
}
