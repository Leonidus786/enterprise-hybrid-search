import json, pathlib, hashlib, argparse, sys
parser=argparse.ArgumentParser(description="Generate types and validation schemas from the frozen OpenAPI artifact.")
parser.add_argument("source",type=pathlib.Path)
parser.add_argument("--check",action="store_true")
args=parser.parse_args()
source=args.source
raw=source.read_bytes()
if hashlib.sha256(raw).hexdigest() != "374b92759bc0fbe254a97f4c712531aa10dae23d0ecec968827644ec7089a9a3":
    sys.exit("OpenAPI baseline hash mismatch")
d=json.loads(raw); root=pathlib.Path(__file__).resolve().parents[1]/"src/lib/api"
components=d['components']['schemas']; paths=d['paths']; digest=hashlib.sha256(raw).hexdigest()
allowed={'$ref','type','enum','const','properties','required','additionalProperties','anyOf','oneOf','items','minItems','maxItems','minLength','maxLength','minimum','maximum','default','title','description','discriminator'}
def inspect(s):
    assert not set(s)-allowed, set(s)-allowed
    if '$ref' in s: assert s['$ref'].startswith('#/components/schemas/') and s['$ref'].split('/')[-1] in components
    for v in s.get('properties',{}).values(): inspect(v)
    for k in ('anyOf','oneOf'):
        for v in s.get(k,[]): inspect(v)
    if 'items' in s: inspect(s['items'])
    if 'additionalProperties' in s: assert isinstance(s['additionalProperties'],bool)
for s in components.values(): inspect(s)
def js(v): return json.dumps(v,ensure_ascii=True)
def typ(s):
    if '$ref' in s: return 'Components['+js(s['$ref'].split('/')[-1])+']'
    if 'const' in s: return js(s['const'])
    if 'enum' in s: return ' | '.join(js(v) for v in s['enum'])
    for k in ('anyOf','oneOf'):
        if k in s: return ' | '.join(typ(v) for v in s[k])
    t=s.get('type')
    if t=='object':
        props=s.get('properties',{}); req=s.get('required',[])
        return '{ '+ ' '.join(js(k)+('' if k in req else '?')+': '+typ(v)+';' for k,v in props.items())+ (' [key: string]: unknown;' if s.get('additionalProperties',True) else '')+' }'
    if t=='array': return 'Array<'+typ(s['items'])+'>'
    return {'string':'string','number':'number','integer':'number','boolean':'boolean','null':'null',None:'unknown'}[t]
operations={}; out=['// Generated from the frozen Phase 6 OpenAPI baseline. Do not edit by hand.',f'export const OPENAPI_SHA256 = {js(digest)};', 'export interface Components {']
for k,s in components.items(): out.append(f'  {k}: {typ(s)};')
out+=['}','export interface Operations {']
for path, methods in paths.items():
    method, op=next(iter(methods.items())); req=op.get('requestBody',{}).get('content',{}).get('application/json',{}).get('schema'); responses={k:v['content']['application/json']['schema'] for k,v in op['responses'].items()};
    for s in [*responses.values(), *([req] if req else [])]: inspect(s)
    operations[path]={'method':method.upper(),'authenticated':bool(op.get('security')),'request':req,'responses':responses}
    out.append(f'  {js(path)}: {{ method: {js(method.upper())}; request: {typ(req) if req else "undefined"}; responses: {{')
    for k,s in responses.items(): out.append(f'    {k}: {typ(s)};')
    out.append('  }; };')
out+=['}','export type ApiPath = keyof Operations;','export type RequestBody<P extends ApiPath> = Operations[P]["request"];','export type ResponseStatus<P extends ApiPath> = keyof Operations[P]["responses"];','export type ResponseBody<P extends ApiPath, S extends ResponseStatus<P>> = Operations[P]["responses"][S];','// Response status is optional in component schemas because Pydantic declares a default.','// The actual discriminated response must include the wire status.','export type WireAnswer = (Components["Answered"] & { status: "answer" }) | (Components["Abstained"] & { status: "abstain" });','export const schemas = '+json.dumps(components,indent=2,ensure_ascii=True)+' as const;','export const operations = '+json.dumps(operations,indent=2,ensure_ascii=True)+' as const;','']
target=root/'contract.generated.ts'
expected='\n'.join(out).encode('utf-8')
if args.check:
    if target.read_bytes().replace(b'\r\n',b'\n') != expected: sys.exit("Generated contract mismatch")
else:
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(expected)
print('Generated', len(components),len(operations),sum(len(v['responses']) for v in operations.values()))
