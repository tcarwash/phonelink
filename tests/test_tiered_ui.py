"""Lightweight DOM smoke checks for the new guided browser stages.

Node exercises the real browser application in a fake DOM. This verifies
stage transitions and session metadata without requiring microphone access
or a running graphical browser on CI.
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "phonelink" / "web"


def test_all_static_dom_ids_exist():
    js = (WEB / "app.js").read_text()
    html = (WEB / "index.html").read_text()
    direct_ids = set(re.findall(r'byId\("([^"]+)"\)', js))
    dynamic_ids = {tier + "Tier" for tier in ("core", "refine", "advanced")}
    ids = set(re.findall(r'\bid="([^"]+)"', html))
    assert direct_ids | dynamic_ids <= ids


@pytest.mark.skipif(not shutil.which("node"), reason="Node needed for DOM smoke test")
def test_browser_stage_selection(tmp_path):
    js = (WEB / "app.js").read_text()
    enrollment = json.loads((ROOT / "phonelink/data/workbench_enrollment_prompts.json").read_text())
    advanced = json.loads((ROOT / "phonelink/data/workbench_prompts.json").read_text())
    prompts = enrollment + [
        {**p, "tier": "advanced", "title": p["category"], "target_seconds": 25}
        for p in advanced
    ]
    session = {
        "id": "c" * 32,
        "callsign": "AG7SU",
        "created_utc": "2026-11-26T19:00:00+00:00",
        "prompts": [dict(p, text=p["text"].replace("{CALLSIGN}", "AG7SU")) for p in prompts],
        "recordings": [],
        "enrollment": {
            "core_complete": False, "core_longest_kept_seconds": 0,
            "core_minimum_seconds": 50,
            "refinements_kept": 0, "refinements_total": 8,
            "suggested_kept": 0, "suggested_total": 4,
            "advanced_kept": 0, "advanced_total": 68
        },
    }
    harness = r'''
const vm = require('node:vm');
const fs = require('node:fs');
const assert = require('node:assert/strict');
const elements = new Map();
function el() {
  return {
    classList: {toggle(){}, add(){}, remove(){}},
    textContent: '', innerHTML: '', value: 'all',
    style: {}, children: [], setAttribute(){}, removeAttribute(){},
    addEventListener(){}, load(){}, append(...x){this.children.push(...x);},
    replaceChildren(...x){this.children=x;}, disabled:false
  };
}
const get = id => {if(!elements.has(id))elements.set(id,el());return elements.get(id);};
const context = vm.createContext({
  document: {getElementById:get, createElement:el},
  sessionStorage:{getItem(){return null},setItem(){},removeItem(){}},
  Option:class {constructor(name,value){this.name=name;this.value=value}},
  confirm:()=>true,alert:()=>{},console,
  window:{}, Date, URL
});
vm.runInContext(fs.readFileSync(process.argv[2],'utf8'),context);
context.enrollmentSession = JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
vm.runInContext('state.session=enrollmentSession;renderSession();',context);
assert.equal(vm.runInContext('state.tier',context),'core');
assert.equal(vm.runInContext('visiblePrompts().length',context),1);
assert.equal(get('progressCount').textContent,'Core recording needed');
assert.equal(get('categoryField').classList ? true : false, true);
vm.runInContext('setTier("refine")',context);
assert.equal(vm.runInContext('visiblePrompts().length',context),8);
vm.runInContext('setTier("advanced")',context);
assert.equal(vm.runInContext('visiblePrompts().length',context),68);
vm.runInContext('setTier("core")',context);
assert.equal(vm.runInContext('visiblePrompts().length',context),1);
vm.runInContext('state.session.enrollment.core_complete=true;renderProgress()',context);
assert.match(get('progressCount').textContent, /Core recording complete/);
console.log('Tier UI stages: 1 core + 8 refinements + 68 advanced; progress OK');
'''
    session_path = tmp_path / "session.json"
    session_path.write_text(json.dumps(session))
    harness_path = tmp_path / "smoke.js"
    harness_path.write_text(harness)
    proc = subprocess.run(["node", str(harness_path), str(WEB / "app.js"), str(session_path)],
                          cwd=ROOT, capture_output=True, text=True, timeout=10)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "progress OK" in proc.stdout


@pytest.mark.skipif(not shutil.which("node"), reason="Node needed for worklet test")
def test_audio_worklet_flushes_last_partial_chunk(tmp_path):
    harness = r'''
const vm=require('node:vm'),fs=require('node:fs'),assert=require('node:assert/strict');
let WorkerClass;
class Processor {
  constructor(){this.received=[];this.port={
    postMessage:(m)=>this.received.push(m),onmessage:null
  }}
}
const context=vm.createContext({
  AudioWorkletProcessor:Processor,Float32Array,Math,
  registerProcessor:(name,klass)=>{assert.equal(name,'phonelink-recorder');WorkerClass=klass;}
});
vm.runInContext(fs.readFileSync(process.argv[2],'utf8'),context);
const worklet=new WorkerClass();
for(let n=0;n<40;n++) {
  const input=[Float32Array.from({length:128},()=>0.25)];
  const output=[new Float32Array(128).fill(1)];
  assert.equal(worklet.process([input],[output]),true);
  assert.equal(output[0][0],0);
}
const first=worklet.received.filter(x=>x.type==='audio');
assert.equal(first.length,1);
assert.equal(first[0].samples.length,4096);
worklet.port.onmessage({data:{action:'stop'}});
const audios=worklet.received.filter(x=>x.type==='audio');
assert.equal(audios.length,2);
assert.equal(audios[1].samples.length,1024);
assert.equal(worklet.received.at(-1).type,'stopped');
console.log('Worklet sent 4096+1024 samples and stop ACK');
'''
    harness_path = tmp_path / "worklet-test.js"
    harness_path.write_text(harness)
    proc = subprocess.run(
        ["node", str(harness_path), str(WEB / "recorder-worklet.js")],
        cwd=ROOT, capture_output=True, text=True, timeout=10)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "stop ACK" in proc.stdout
