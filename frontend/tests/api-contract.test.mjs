import assert from 'node:assert/strict';
import { pathToFileURL } from 'node:url';
import { join } from 'node:path';
const dir = process.argv[2];
const { default: c } = await import(pathToFileURL(join(dir, 'contract.generated.js')).href);
const { default: v } = await import(pathToFileURL(join(dir, 'validation.js')).href);
let count = 0;
function test(name, fn) { fn(); count++; console.log('PASS', name); }
const good = (r) => assert.equal(r.ok, true, JSON.stringify(r));
const bad = (r) => assert.equal(r.ok, false);
const ref = (s) => c.schemas[s.$ref.split('/').at(-1)];
function fixture(s) {
  if (s.$ref) return fixture(ref(s));
  if ('const' in s) return s.const;
  if (s.enum) return s.enum[0];
  if (s.anyOf || s.oneOf) return fixture((s.anyOf || s.oneOf)[0]);
  if (s.type === 'object') return Object.fromEntries(Object.entries(s.properties || {}).filter(([k]) => (s.required || []).includes(k) || k === 'status').map(([k, p]) => [k, fixture(p)]));
  if (s.type === 'array') return Array.from({length: s.minItems ?? 0}, () => fixture(s.items));
  if (s.type === 'string') return 'x'.repeat(s.minLength ?? 1);
  if (s.type === 'number' || s.type === 'integer') return s.minimum ?? 0;
  if (s.type === 'boolean') return false;
  return null;
}
for (const [name,s] of Object.entries(c.schemas)) test('component '+name, () => good(v.validateComponent(name, fixture(s))));
for (const [path,op] of Object.entries(c.operations)) {
  test('request '+path, () => good(v.validateRequest(path, op.request ? fixture(op.request) : undefined)));
  for (const [status,s] of Object.entries(op.responses)) test('response '+path+' '+status, () => good(v.validateResponse(path, Number(status), fixture(s))));
}
const request = (body) => v.validateRequest('/v1/search', body);
for (const [name,body] of Object.entries({missing:{}, empty:{query:''}, tooLong:{query:'x'.repeat(4097)}, lowK:{query:'x',k:0}, highK:{query:'x',k:51}, fractionalK:{query:'x',k:1.5}, stringK:{query:'x',k:'2'}, nullK:{query:'x',k:null}, mode:{query:'x',mode:'other'}, extra:{query:'x',doc_id:'x'}, nan:{query:'x',k:NaN}})) test('reject '+name,()=>bad(request(body)));
test('unicode length 4096 code points',()=>good(request({query:'😀'.repeat(4096),k:50,mode:'hybrid'})));
test('unicode length 4097 code points',()=>bad(request({query:'😀'.repeat(4097)})));
test('compare cardinality and enum',()=>{for(const modes of [[],['bm25'],['bm25','dense','hybrid','dense'],['bm25','wrong']]) bad(v.validateRequest('/v1/compare',{query:'x',modes}));});
test('compare all valid modes',()=>good(v.validateRequest('/v1/compare',{query:'x',modes:['bm25','dense','hybrid']})));
test('no coercion or default injection',()=>{const input={query:'x'};const r=request(input);good(r);assert.equal(r.value,input);assert.deepEqual(input,{query:'x'});});
test('route and status allowlist',()=>{bad(v.validateRequest('/evil',{}));bad(v.validateResponse('/health',302,{}));bad(v.validateRequest('/health',{}));assert.equal(v.isApiPath('__proto__'),false);});
const ans=fixture(c.schemas.Answered), abst=fixture(c.schemas.Abstained);
test('answer and abstention discriminated',()=>{good(v.validateAnswer(ans));good(v.validateAnswer(abst));});
test('answer missing status',()=>{const {status,...rest}=ans;void status;bad(v.validateAnswer(rest));});
test('wrong answer status and empty citations',()=>{bad(v.validateAnswer({...ans,status:'abstain'}));bad(v.validateAnswer({...ans,citations:[]}));});
test('abstain rejects answer fields',()=>bad(v.validateAnswer({...abst,answer:'fake'})));
test('abstain reason enum',()=>bad(v.validateAnswer({...abst,reason:'unknown'})));
test('nullable citation fields required',()=>{const cite={...ans.citations[0],quote:null,title:null,source:null,document_revision_sha256:null};good(v.validateComponent('AnswerCitation',cite));const {quote,...rest}=cite;void quote;bad(v.validateComponent('AnswerCitation',rest));});
test('negative and nonfinite timing rejected',()=>{const r=fixture(c.schemas.SearchResult);bad(v.validateResponse('/v1/search',200,{...r,service_ms:-1}));bad(v.validateResponse('/v1/search',200,{...r,service_ms:Infinity}));});
test('no raw score field',()=>bad(v.validateComponent('SearchHit',{...fixture(c.schemas.SearchHit),score:1})));
test('422 declared detail type',()=>{good(v.validateResponse('/v1/search',422,{detail:[{loc:['body','query'],msg:'bad',type:'value_error'}]}));bad(v.validateResponse('/v1/search',422,{detail:'bad'}));});
test('prototype keys not accepted',()=>bad(request(JSON.parse('{"query":"x","__proto__":{}}'))));
console.log('PHASE6B_CONTRACT_TESTS_PASS', count);
