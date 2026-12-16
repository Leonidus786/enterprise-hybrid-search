// Actual Next production-server smoke against synthetic loopback HTTP only.
// Run from frontend after npm run build. Does NOT contact the real backend or LLM.
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { once } from 'node:events';
import { spawn } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
const key='fixture_'+randomBytes(32).toString('hex');
const health={status:'ok',service:'enterprise-hybrid-search'};
const search={mode:'hybrid',index_id:'fixture',corpus_fingerprint_sha256:'fixture',k:10,hits:[],retrieval_ms:1,rerank_ms:0,service_ms:2};
const abstain={status:'abstain',reason:'insufficient_evidence',index_id:'fixture',corpus_fingerprint_sha256:'fixture',mode:'hybrid',k:10,provider:'fixture',model:null,provider_called:false,retrieved_count:0,selected_count:0,estimated_prompt_tokens:null,provider_ms:null,service_ms:1};
let calls=0;let violation=false;
const backend=createServer(async(req,res)=>{
  calls++;
  try {
    const path=req.url;
    if(path==='/health') assert.equal(req.headers.authorization,undefined);
    else assert.equal(req.headers.authorization,'Bearer '+key);
    assert.equal(req.headers.cookie,undefined);
    let body='';for await(const c of req)body+=c;
    let data;
    if(path==='/health'){assert.equal(req.method,'GET');data=health;}
    else if(path==='/ready'){assert.equal(req.method,'GET');data={ready:true,scope:'retrieval',index_id:'fixture',rag_ready:false};}
    else if(path==='/v1/search'){assert.equal(req.method,'POST');const b=JSON.parse(body);assert.equal(b.query,'fixture query');data=search;}
    else if(path==='/v1/compare'){assert.equal(req.method,'POST');assert.deepEqual(JSON.parse(body).modes,['bm25','hybrid']);data={results:[{...search,mode:'bm25'},search]};}
    else if(path==='/v1/answer'){assert.equal(req.method,'POST');assert.equal(JSON.parse(body).query,'fixture query');data=abstain;}
    else throw Error('unexpected route');
    res.writeHead(200,{'content-type':'application/json'});res.end(JSON.stringify(data));
  } catch {violation=true;res.writeHead(500,{'content-type':'application/json'});res.end(JSON.stringify({detail:'fixture failure'}));}
});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
let child;let logs='';let tests=0;
const test=async(n,fn)=>{await fn();tests++;console.log('PASS',n);};
try {
  assert.ok(existsSync('.next/BUILD_ID'),'run npm run build first');
  assert.ok(existsSync('node_modules/next/dist/bin/next'),'Next CLI missing');
  backend.listen(0,'127.0.0.1');await once(backend,'listening');
  const reserve=createServer();reserve.listen(0,'127.0.0.1');await once(reserve,'listening');const port=reserve.address().port;await new Promise(r=>reserve.close(r));
  const origin='http://127.0.0.1:'+port;
  child=spawn(process.execPath,['node_modules/next/dist/bin/next','start','--hostname','127.0.0.1','--port',String(port)],{env:{...process.env,EHS_BFF_FRONTEND_ORIGIN:origin,EHS_BFF_BACKEND_ORIGIN:'http://127.0.0.1:'+backend.address().port,EHS_BFF_API_KEY:key},stdio:['ignore','pipe','pipe'],windowsHide:true});
  child.stdout.on('data',x=>{logs=(logs+x.toString()).slice(-10000)});child.stderr.on('data',x=>{logs=(logs+x.toString()).slice(-10000)});
  let spawnError;child.on('error',e=>{spawnError=e});
  let started=false;for(let i=0;i<100;i++){if(spawnError)throw spawnError;if(child.exitCode!==null)throw Error('Next exited');try{const r=await fetch(origin+'/',{signal:AbortSignal.timeout(1000)});if(r.status===200){await r.text();started=true;break;}}catch{}await sleep(250);}
  assert.ok(started,'Next startup timeout');
  const call=async(path,body,headers={})=>{const r=await fetch(origin+'/api/ehs/'+path,{method:body===undefined?'GET':'POST',headers:{...(body===undefined?{}:{origin,'content-type':'application/json'}),...headers},...(body===undefined?{}:{body:JSON.stringify(body)}),redirect:'manual',signal:AbortSignal.timeout(10000)});const text=await r.text();assert.equal(text.includes(key),false);assert.match(r.headers.get('cache-control')??'',/no-store/);return {status:r.status,data:JSON.parse(text)};};
  await test('Next health route',async()=>assert.deepEqual(await call('health'),{status:200,data:health}));
  await test('Next ready route',async()=>assert.equal((await call('ready')).data.ready,true));
  await test('Next search route',async()=>assert.deepEqual(await call('search',{query:'fixture query'},{authorization:'Bearer bad',cookie:'ignore=1'}),{status:200,data:search}));
  await test('Next compare route',async()=>assert.equal((await call('compare',{query:'fixture query',modes:['bm25','hybrid']})).data.results.length,2));
  await test('Next answer abstention',async()=>assert.deepEqual(await call('answer',{query:'fixture query'}),{status:200,data:abstain}));
  await test('Next invalid request not forwarded',async()=>{const old=calls;assert.equal((await call('search',{query:'x',k:51})).status,422);assert.equal(calls,old);});
  await test('Next foreign origin not forwarded',async()=>{const old=calls;assert.equal((await call('search',{query:'fixture query'},{origin:'http://evil.invalid'})).status,403);assert.equal(calls,old);});
  await test('Next repeated health no cached upstream',async()=>{const old=calls;await call('health');await call('health');assert.equal(calls,old+2);});
  await test('fixture credential and route assertions',()=>assert.equal(violation,false));
  await test('runtime fixture key absent from built static assets',()=>{const root='.next/static';assert.ok(existsSync(root));let files=0;function walk(d){for(const e of readdirSync(d,{withFileTypes:true})){const p=join(d,e.name);if(e.isDirectory())walk(p);else if(e.isFile()){files++;assert.equal(readFileSync(p).includes(Buffer.from(key)),false);}}}walk(root);assert.ok(files>0);});
  console.log('PHASE6B_NEXT_FIXTURE_SMOKE_PASS',tests);
} catch(e){console.error('PHASE6B_NEXT_FIXTURE_SMOKE_FAIL',String(e));console.error(logs.split(key).join('[REDACTED]'));process.exitCode=1;}
finally {if(child&&child.exitCode===null){child.kill();await Promise.race([once(child,'exit'),sleep(3000)]).catch(()=>{});}backend.closeAllConnections();if(backend.listening)await new Promise(r=>backend.close(r));}
