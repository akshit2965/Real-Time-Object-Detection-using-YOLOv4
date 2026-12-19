const {test} = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');

function harness() {
  const timers = new Map();
  const nodes = new Map();
  const requests = [];
  const paints = [];
  let nextTimer = 0;
  const ctx = {drawImage: (...args) => paints.push(args), clearRect(){}, strokeRect(){}, fillRect(){}, fillText(){}, measureText(){return {width:60};}};
  function element(id) {
    return {hidden: true, value: '50', textContent: '', width: 0, height: 0,
      events: {}, classList: {add(){}, remove(){}, toggle(){}},
      addEventListener(type, fn) {this.events[type] = fn;},
      replaceChildren(){}, append(){}, getContext(){return ctx;},
      toBlob(fn){fn(new Blob(['frame'],{type:'image/jpeg'}));},
      readyState: 4, videoWidth:640, videoHeight:480, async play(){}};
  }
  const track = {stopped:false, stop(){this.stopped=true;}, addEventListener(){}};
  const sandbox = {console, Blob, FormData, AbortController, URL, Image: class{},
    document: {getElementById(id){if(!nodes.has(id)) nodes.set(id,element(id)); return nodes.get(id);}, createElement: element, addEventListener(){}},
    navigator:{mediaDevices:{getUserMedia:async()=>({getTracks:()=>[track]})}},
    window:{addEventListener(){}}, performance:{now:()=>0},
    setTimeout(fn, delay){const id=++nextTimer; timers.set(id,{fn,delay}); return id;},
    clearTimeout(id){timers.delete(id);},
    fetch(url, options){return new Promise(resolve=>requests.push({url,options,resolve}));}
  };
  vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync('static/app.js','utf8'),sandbox);
  const flush = async()=>{for(let i=0;i<8;i++)await Promise.resolve();};
  return {nodes,requests,paints,track,timers,flush,
    start:async()=>{await nodes.get('start').events.click(); await flush();},
    stop:()=>nodes.get('stop').events.click(),
    respond:async(status=200)=>{requests.at(-1).resolve({ok:status===200,status,json:async()=>({width:640,height:480,inference_ms:40,detections:[]})}); await flush();}
  };
}

test('live preview is visible during inference, sends compact camera mode, and avoids overlapping requests', async()=>{
  const h=harness(); await h.start();
  assert.equal(h.nodes.get('camera').hidden,false);
  assert.equal(h.requests.length,1);
  assert.equal(h.requests[0].options.body.get('mode'),'camera');
  assert.equal([...h.timers.values()].filter(t=>t.delay===250).length,0);
  const count=h.paints.length;
  await h.respond();
  assert.equal(h.paints.length,count,'response paints boxes, not a stale video frame');
  const next=[...h.timers.values()].find(t=>t.delay===250);
  assert.ok(next); next.fn(); await h.flush();
  assert.equal(h.requests.length,2);
});

test('stop releases camera and ignores an outstanding response', async()=>{
  const h=harness(); await h.start(); h.stop();
  assert.equal(h.track.stopped,true);
  assert.equal(h.nodes.get('camera').hidden,true);
  assert.equal(h.requests[0].options.signal.aborted,true);
  await h.respond();
  assert.equal(h.nodes.get('state').textContent,'Stopped');
  assert.equal(h.timers.size,0);
});

test('busy detector backs off without freezing video', async()=>{
  const h=harness(); await h.start(); await h.respond(503);
  assert.equal(h.nodes.get('camera').hidden,false);
  assert.ok([...h.timers.values()].some(t=>t.delay===1000));
  h.stop();
});
