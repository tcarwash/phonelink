// Headless test of the *actual* Phonelink TTS browser functions.
// Node is lightweight; the server and GPU are intentionally not required.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const src = fs.readFileSync(path.join(__dirname,"../phonelink/web/app.js"),"utf8");
const select = (begin,end) => {
  const start = src.indexOf(begin);
  const finish = src.indexOf(end,start);
  assert(start >= 0 && finish > start,begin);
  return src.slice(start,finish);
};
const implementation =
  select("async function voiceRequestWithTimeout", "async function prepareVoiceTTS")+
  select("async function speakPersonalTts", "async function setupPersonalTtsEngine");

function freshUI(responder){
  const events=[];
  let title="3 · Synthesize personal TTS";
  const button={
    disabled:false,
    set textContent(v){title=v; events.push(["button",v]);},
    get textContent(){return title;},
    attrs:{},
    setAttribute(k,v){this.attrs[k]=v;},
    removeAttribute(k){delete this.attrs[k];},
  };
  const nodes={
    voiceSpeak:button,
    voiceText:{value:"Test of the synthetic radio voice."},
    voiceModelMode:{value:"fine"},
  };
  const state={session:{id:"a".repeat(32)}};
  const voiceState={busy:false,activeJob:null,status:{has_dataset:true,engine:{installed:true}}};
  const context={
    state, voiceState, events,
    byId:(id)=>nodes[id],
    voiceUrl:()=>"/api/voice-tts/session/"+state.session.id,
    voiceMsg:(field,value,kind="normal")=>events.push(["status",value,kind]),
    api:responder,
    setPlayer:(id,url)=>events.push(["player",id,url]),
    show:(id,value)=>events.push(["show",id,value]),
    setTimeout:(fn,ms)=>setTimeout(fn,ms===1600?0:ms),
    clearTimeout,
    AbortController,
    Date,
    Promise,
    Error,
    JSON,
  };
  vm.createContext(context);
  vm.runInContext(implementation,context);
  return {context,events,button,voiceState};
}

async function success(){
  let n=0;
  const replies=[
    {id:"b".repeat(32),status:"queued"},
    {status:"queued",progress:"Queued"},
    {status:"running",progress:"Synthesizing locally"},
    {status:"complete",progress:"Completed",result:{audio_url:"/private.wav",model:"fine-tuned"}},
  ];
  const ui=freshUI(async()=>replies[n++]);
  await ui.context.speakPersonalTts();
  assert.equal(n,4);
  assert.equal(ui.button.disabled,false);
  assert.equal(ui.button.textContent,"3 · Synthesize personal TTS");
  assert.equal(ui.voiceState.busy,false);
  assert.equal(ui.voiceState.activeJob,null);
  assert.equal(ui.button.attrs["aria-busy"],undefined);
  assert(ui.events.some(e=>e[0]==="button" && e[1].startsWith("Generating")));
  assert(ui.events.some(e=>e[0]==="status" && e[1].includes("elapsed")));
  assert(ui.events.some(e=>e[0]==="player" && e[2]==="/private.wav"));
}
async function failure(){
  let n=0;
  const ui=freshUI(async()=>{
    if(n++===0)return {id:"c".repeat(32)};
    throw Error("Backend disconnected");
  });
  await ui.context.speakPersonalTts();
  assert.equal(ui.button.disabled,false);
  assert.equal(ui.voiceState.busy,false);
  assert.equal(ui.button.attrs["aria-busy"],undefined);
  assert(ui.events.some(e=>e[0]==="status" && e[1]==="Backend disconnected" && e[2]==="error"));
}
async function stalledPoll(){
  const ui=freshUI((path,{signal})=>new Promise((resolve,reject)=>{
    signal.addEventListener("abort",()=>{
      const err=Error("aborted");
      err.name="AbortError";
      reject(err);
    },{once:true});
  }));
  await assert.rejects(
    ui.context.voiceRequestWithTimeout("/job/status",{},5),
    /Lost contact with the TTS server/,
  );
  assert.equal(ui.button.disabled,false);
}
async function failedSubmit(){
  const ui=freshUI(async()=>{throw Error("HTTP 500");});
  await ui.context.speakPersonalTts();
  assert.equal(ui.button.disabled,false);
  assert.equal(ui.voiceState.busy,false);
  assert(ui.events.some(e=>e[0]==="status" && e[1]==="HTTP 500" && e[2]==="error"));
}

(async()=>{
  await success();
  await failure();
  await stalledPoll();
  await failedSubmit();
  console.log("Phonelink TTS button recovery tests passed");
})().catch(err=>{console.error(err);process.exitCode=1;});
