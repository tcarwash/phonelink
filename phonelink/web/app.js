"use strict";
const byId = (id) => document.getElementById(id);
const state = {
  session: null, selected: null, tier: "core", category: "all", capture: null,
  previewBlob: null, previewUrl: null, processing: false
};

function setStatus(text, type="normal") {
  const el = byId("statusMessage");
  el.textContent = text;
  el.className = "status-message " + (type === "normal" ? "" : type);
}
async function api(path, options={}) {
  const res = await fetch(path, {cache:"no-store", ...options});
  let data;
  try { data = await res.json(); }
  catch { throw new Error("Unexpected server response (" + res.status + ")"); }
  if (!res.ok) throw new Error(data.error || "Request failed ("+res.status+")");
  return data;
}
function text(el, content) { byId(el).textContent = String(content); }
function error(ex) { console.error(ex); setStatus(ex.message || String(ex), "error"); }
function show(id, yes) { byId(id).classList.toggle("hidden", !yes); }
function callFromForm() { return byId("callsign").value.trim().toUpperCase(); }
function seconds(s) { return Number(s).toFixed(1) + " s"; }
function isBusy() { return Boolean(state.capture || state.processing); }

function clearPreview() {
  state.previewBlob = null;
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = null;
  byId("previewAudio").removeAttribute("src");
  byId("previewAudio").load();
  show("previewPanel", false);
}
function promptCompleteIds() {
  if (!state.session) return new Set();
  const completed = new Set(state.session.recordings
    .filter((r) => r.status === "keep").map((r) => r.prompt_id));
  if (!state.session.enrollment.core_complete) completed.delete("core-enrollment-01");
  return completed;
}
function visiblePrompts() {
  if (!state.session) return [];
  return state.session.prompts.filter(p => p.tier === state.tier &&
    (state.tier !== "advanced" || state.category === "all" || p.category === state.category))
    .sort((a,b) => state.tier === "refine" ? Number(Boolean(b.suggested)) - Number(Boolean(a.suggested)) : 0);
}
function selectPrompt(promptId) {
  if (isBusy()) {
    setStatus("Finish or stop the current recording before switching prompts.", "error");
    return;
  }
  const p = state.session.prompts.find(x => x.id === promptId);
  if (!p) return;
  if (state.previewBlob && !confirm("Discard your unsaved audio preview and switch prompts?")) return;
  state.selected = p.id;
  clearPreview();
  text("promptText", p.text);
  byId("promptText").classList.toggle("core-script", p.tier === "core");
  text("promptCategory", p.category.toUpperCase());
  text("promptKind", p.tier === "core" ? "3 PARAGRAPHS · CORE" :
       (p.kind === "spontaneous" ? "SPEAK FREELY" : "READ ALOUD"));
  text("promptHint", p.tier === "core"
    ? "Read this once, at a comfortable pace. Natural pauses, accents and mistakes are welcome. You can scroll while recording."
    : p.kind === "spontaneous"
      ? "Use your own words. Natural pauses and filler sounds are valuable."
      : "Read naturally—not too slowly and not like a synthetic voice. Pauses and fillers are fine.");
  text("timingHint", p.tier === "core"
    ? "Three paragraphs, about 174 words. Speak naturally (roughly 60–90 seconds). A kept take ≥ 50 seconds marks the core complete."
    : p.tier === "refine" ? "Optional refinement · roughly 15–25 seconds."
    : "Advanced research prompt · optional.");
  const list = visiblePrompts();
  const i = list.findIndex(x => x.id === p.id);
  text("promptPosition", i >= 0 ? (i+1)+" of "+list.length : "Selected prompt");
  text("durationText", "0.0 s");
  byId("levelFill").style.width = "0%";
  text("levelText", "Ready");
  renderPromptList();
  renderTakes();
  setStatus("Ready to record. Browser microphone permission is requested when you press Record.");
}
function movePrompt(step) {
  const list = visiblePrompts();
  if (!list.length) return;
  if (state.tier === "core" && step > 0) { setTier("refine"); return; }
  let at = list.findIndex(x => x.id === state.selected);
  if (state.tier === "refine" && at === 0 && step < 0) {
    setTier("core"); return;
  }
  if (at < 0) at = 0;
  at = (at + step + list.length) % list.length;
  selectPrompt(list[at].id);
}
function setTier(tier, preferred=null) {
  if (!state.session || isBusy()) return;
  if (state.previewBlob) {
    if (!confirm("Discard your unsaved audio preview?")) return;
    clearPreview();
  }
  state.tier = tier;
  state.category = "all";
  byId("categoryFilter").value = "all";
  show("categoryField", tier === "advanced");
  const descriptions = {
    core: "Just three paragraphs, roughly 60–90 seconds. One kept take of at least 50 seconds completes core collection.",
    refine: "Four suggested short prompts (callsigns, vowels, fillers and expression), plus four optional extras. Each is about 15–25 seconds.",
    advanced: "The original 68 research prompts, all optional. Select a category to narrow the library."
  };
  text("tierDescription", descriptions[tier]);
  for (const key of ["core","refine","advanced"]) {
    const b = byId(key+"Tier");
    b.classList.toggle("active", key===tier);
    b.setAttribute("aria-pressed", key===tier ? "true" : "false");
  }
  const list = visiblePrompts();
  const completed = promptCompleteIds();
  const pick = list.find(p=>p.id===preferred) ||
    list.find(p=>!completed.has(p.id)) || list[0];
  if (pick) selectPrompt(pick.id);
  else renderPromptList();
}
function renderPromptList() {
  const list = byId("promptList");
  list.replaceChildren();
  const done = promptCompleteIds();
  for (const p of visiblePrompts()) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "prompt-item" + (p.id === state.selected ? " selected" : "") +
      (done.has(p.id) ? " completed" : "");
    const meta = document.createElement("span");
    meta.className = "item-meta";
    meta.textContent = (done.has(p.id) ? "✓ COMPLETE • " :
      (p.tier==="core" && state.session.recordings.some(r=>r.prompt_id===p.id)
        ? "SHORT TAKE SAVED • " : "")) + (p.suggested && !done.has(p.id) ? "★ SUGGESTED • " : "") + p.category;
    const summary = document.createElement("span");
    summary.textContent = p.title || p.text.slice(0, 110);
    button.append(meta, summary);
    button.addEventListener("click", () => selectPrompt(p.id));
    list.append(button);
  }
  text("promptTotal", visiblePrompts().length + (visiblePrompts().length===1 ? " prompt" : " prompts"));
}
function renderTakes() {
  const list = byId("takesList");
  list.replaceChildren();
  const takes = (state.session?.recordings || [])
    .filter(r => r.prompt_id === state.selected).reverse();
  text("savedCount", takes.length + " take" + (takes.length === 1 ? "" : "s"));
  if (!takes.length) {
    const p = document.createElement("p");
    p.className = "empty";
    p.textContent = "No takes yet. Record one above.";
    list.append(p);
    return;
  }
  for (const r of takes) {
    const wrap = document.createElement("div");
    wrap.className = "take";
    const meta = document.createElement("div");
    meta.className = "take-meta";
    const status = r.status === "keep" ? "✓ Keep" : "× Rejected";
    const clip = r.clip_fraction > 0.001 ? " • ⚠ Possible clipping" : "";
    meta.textContent = status + " • " + seconds(r.duration_seconds) +
      " • " + r.sample_rate + " Hz • peak " + r.peak_dbfs + " dBFS" + clip;
    const audio = document.createElement("audio");
    audio.controls = true;
    audio.preload = "none";
    audio.src = "/api/recordings/" + r.id + "/audio?variant=source";
    const actions = document.createElement("div");
    actions.className = "take-actions";
    const keep = document.createElement("button");
    keep.className = "secondary keep";
    keep.textContent = "Keep";
    keep.disabled = r.status === "keep";
    keep.addEventListener("click", () => review(r.id, "keep"));
    const reject = document.createElement("button");
    reject.className = "secondary reject";
    reject.textContent = "Reject";
    reject.disabled = r.status === "reject";
    reject.addEventListener("click", () => review(r.id, "reject"));
    const del = document.createElement("button");
    del.className = "secondary delete";
    del.textContent = "Delete permanently";
    del.addEventListener("click", () => deleteTake(r.id));
    actions.append(keep, reject, del);
    wrap.append(meta, audio, actions);
    if (r.notes) {
      const n = document.createElement("div");
      n.className = "take-meta";
      n.textContent = r.notes;
      wrap.append(n);
    }
    list.append(wrap);
  }
}
function renderProgress() {
  if (!state.session) return;
  const stage = state.session.enrollment;
  const kept = state.session.recordings.filter(r=>r.status==="keep").length;
  text("progressCount", stage.core_complete
    ? "✓ Core recording complete"
    : stage.core_longest_kept_seconds > 0
      ? "Core partial: " + seconds(stage.core_longest_kept_seconds) + " kept"
      : "Core recording needed");
  text("takeCount", stage.suggested_kept + " / " + stage.suggested_total +
    " suggested refinements • " + kept + " kept take" + (kept===1?"":"s"));
  byId("progressFill").style.width =
    ((stage.core_complete?50:Math.min(stage.core_longest_kept_seconds/stage.core_minimum_seconds,1)*50)
     + (stage.suggested_total ? stage.suggested_kept/stage.suggested_total*50 : 0)).toFixed(1)+"%";
}
function renderSession() {
  if (!state.session) return;
  const sess = state.session;
  show("setup", false); show("studio", true);
  text("activeCall", sess.callsign);
  text("sessionCreated", "Created " + new Date(sess.created_utc).toLocaleString() + " • locally stored");
  byId("exportZip").href = "/api/session/"+sess.id+"/export";
  const select = byId("categoryFilter");
  const categories = Array.from(new Set(sess.prompts
    .filter(p=>p.tier==="advanced").map(p=>p.category)));
  select.replaceChildren(new Option("All advanced prompts", "all"),
    ...categories.map(c=>new Option(c,c)));
  state.category = "all";
  select.value = "all";
  state.tier = "core";
  setTier(sess.enrollment.core_complete ? "refine" : "core");
  renderProgress();
  sessionStorage.setItem("phonelink-session-id", sess.id);
}
async function loadSession(id) {
  if (isBusy()) return;
  try {
    state.session = await api("/api/session/"+id);
    renderSession();
  } catch(e) {
    sessionStorage.removeItem("phonelink-session-id");
    error(e);
  }
}
async function newSession() {
  const call = callFromForm();
  if (!byId("consent").checked) {
    alert("Please confirm the speaker is authorizing the recording.");
    return;
  }
  try {
    const sess = await api("/api/sessions", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({callsign:call, consent:true, notes:byId("sessionNotes").value.trim()})
    });
    state.session = sess;
    renderSession();
  } catch(e) {
    alert(e.message);
  }
}
async function findSessions() {
  const call = callFromForm();
  try {
    const sessions = await api("/api/sessions?callsign="+encodeURIComponent(call));
    const list = byId("recentSessions");
    list.replaceChildren();
    if (!sessions.length) {
      list.textContent = "No previous local sessions found for this callsign.";
      return;
    }
    for (const s of sessions) {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = "Resume " + new Date(s.created_utc).toLocaleString() +
        " • " + s.takes + " takes (" + (s.kept || 0) + " kept)";
      b.addEventListener("click", () => loadSession(s.id));
      list.append(b);
    }
  } catch(e) {
    byId("recentSessions").textContent = e.message;
  }
}
function drawLevel(chunk, rate, totalSamples) {
  let sum=0, peak=0;
  for (let i=0;i<chunk.length;i++) {
    const x = Math.abs(chunk[i]);
    sum += x*x;
    if (x > peak) peak = x;
  }
  const rms = Math.sqrt(sum/chunk.length);
  const db = 20*Math.log10(Math.max(rms,1e-5));
  const scaled = Math.min(100,Math.max(0,(db+55)*2));
  byId("levelFill").style.width = scaled+"%";
  text("levelText", Math.round(db) + " dBFS" + (peak>=.98 ? " • CLIPPING" : ""));
  text("durationText", seconds(totalSamples/rate));
}
async function beginRecording() {
  if (isBusy() || !state.session) return;
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia ||
      !window.AudioWorkletNode) {
    setStatus("Microphone recording requires a supported browser on localhost or HTTPS.", "error");
    return;
  }
  clearPreview();
  let stream, context;
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio:{
      channelCount:1, echoCancellation:false, noiseSuppression:false,
      autoGainControl:false
    }});
    context = new AudioContext({latencyHint:"interactive"});
    await context.audioWorklet.addModule("/assets/recorder-worklet.js");
    const source = context.createMediaStreamSource(stream);
    const node = new AudioWorkletNode(context, "phonelink-recorder");
    const recording = {stream, context, source, node, chunks:[], total:0,
                       rate:context.sampleRate, stopping:false,
                       limit:state.tier === "core" ? 180 : 90};
    state.capture = recording;
    node.port.onmessage = (event) => {
      if (!state.capture || state.capture !== recording) return;
      if (event.data.type === "stopped") {
        if (recording.resolveStop) recording.resolveStop();
        return;
      }
      if (event.data.type !== "audio") return;
      const chunk = event.data.samples;
      recording.chunks.push(chunk);
      recording.total += chunk.length;
      drawLevel(chunk,recording.rate,recording.total);
      if (recording.total / recording.rate >= recording.limit && !recording.stopping) {
        recording.stopping = true;
        stopRecording();
      }
    };
    source.connect(node);
    node.connect(context.destination); // worklet always writes silence: no feedback
    await context.resume();
    show("recordButton",false);show("stopButton",true);
    setStatus("Recording… Speak naturally. Stop when finished ("+
      recording.limit+"-second maximum).");
    byId("stopButton").classList.add("recording-active");
  } catch(e) {
    if (stream) stream.getTracks().forEach(t=>t.stop());
    if (context) await context.close().catch(()=>{});
    state.capture = null;
    error(new Error("Unable to start microphone: "+(e.message||e)));
  }
}
function encodeWav(chunks, count, rate) {
  const buffer = new ArrayBuffer(44 + count*2);
  const data = new DataView(buffer);
  const ascii = (offset,str) => {for(let i=0;i<str.length;i++)data.setUint8(offset+i,str.charCodeAt(i));};
  ascii(0,"RIFF");data.setUint32(4,36+count*2,true);ascii(8,"WAVE");
  ascii(12,"fmt ");data.setUint32(16,16,true);data.setUint16(20,1,true);
  data.setUint16(22,1,true);data.setUint32(24,rate,true);
  data.setUint32(28,rate*2,true);data.setUint16(32,2,true);data.setUint16(34,16,true);
  ascii(36,"data");data.setUint32(40,count*2,true);
  let offset=44;
  for(const chunk of chunks) for (let i=0;i<chunk.length;i++) {
    const x = Math.max(-1, Math.min(1, chunk[i]));
    data.setInt16(offset, x<0 ? Math.round(x*32768) : Math.round(x*32767), true);
    offset+=2;
  }
  return new Blob([buffer], {type:"audio/wav"});
}
async function stopRecording() {
  const c = state.capture;
  if (!c || c.stoppingUi) return;
  c.stoppingUi = true;
  // Flush the final partial chunk before WAV encoding.
  await new Promise(resolve => {
    c.resolveStop = resolve;
    c.node.port.postMessage({action:"stop"});
    setTimeout(resolve, 500); // hardware disconnect failsafe
  });
  c.stream.getTracks().forEach(t=>t.stop());
  try { c.source.disconnect();c.node.disconnect();await c.context.close(); }
  catch(e) { console.warn("AudioContext closed with warning",e); }
  state.capture = null;
  byId("stopButton").classList.remove("recording-active");
  show("recordButton",true);show("stopButton",false);
  if (c.total < c.rate*.3) {
    setStatus("Recording was too short. Please record at least 0.3 seconds.","error");
    return;
  }
  const blob = encodeWav(c.chunks,c.total,c.rate);
  state.previewBlob=blob;
  state.previewUrl=URL.createObjectURL(blob);
  byId("previewAudio").src=state.previewUrl;
  show("previewPanel",true);
  setStatus(seconds(c.total/c.rate)+" captured. Listen, then save or discard.");
}
async function saveTake() {
  if (!state.previewBlob || !state.session || !state.selected || state.processing) return;
  state.processing=true;byId("saveTake").disabled=true;
  const label=byId("takeNotes").value.trim();
  try {
    const path="/api/session/"+state.session.id+"/recordings?prompt_id="+
      encodeURIComponent(state.selected)+"&notes="+encodeURIComponent(label);
    await api(path,{method:"POST",headers:{"Content-Type":"audio/wav"},body:state.previewBlob});
    const prompt = state.selected;
    state.session = await api("/api/session/"+state.session.id);
    clearPreview();
    byId("takeNotes").value="";
    renderTakes();renderPromptList();renderProgress();
    if (prompt === "core-enrollment-01" && !state.session.enrollment.core_complete)
      setStatus("Saved as a partial core take. A kept take of at least 50 seconds completes the core.", "success");
    else setStatus("Saved lossless recording, with 16 kHz and 8 kHz training copies.", "success");
  } catch(e) { error(e); }
  finally { state.processing=false;byId("saveTake").disabled=false; }
}
async function review(rid,status) {
  try {
    await api("/api/recordings/"+rid+"/review",{
      method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({status})
    });
    state.session=await api("/api/session/"+state.session.id);
    renderTakes();renderPromptList();renderProgress();
    setStatus("Take marked "+status+".");
  } catch(e){error(e);}
}
async function deleteTake(rid) {
  if (!confirm("Permanently delete this recorded take and all three WAV files?")) return;
  try {
    await api("/api/recordings/"+rid,{method:"DELETE"});
    state.session=await api("/api/session/"+state.session.id);
    renderTakes();renderPromptList();renderProgress();
    setStatus("Recording permanently deleted.");
  } catch(e){error(e);}
}
function changeSession() {
  if (isBusy()) {setStatus("Stop recording before changing sessions.","error");return;}
  clearPreview();state.session=null;state.selected=null;
  sessionStorage.removeItem("phonelink-session-id");
  show("setup",true);show("studio",false);
}
byId("createSession").addEventListener("click",newSession);
byId("findSessions").addEventListener("click",findSessions);
byId("recordButton").addEventListener("click",beginRecording);
byId("stopButton").addEventListener("click",stopRecording);
byId("saveTake").addEventListener("click",saveTake);
byId("discardTake").addEventListener("click",()=>{
  clearPreview();setStatus("Preview discarded; nothing was uploaded.");
});
byId("categoryFilter").addEventListener("change",(e)=>{
  if(isBusy()) {e.target.value=state.category;return;}
  state.category=e.target.value;
  const list=visiblePrompts();
  if(list.length) selectPrompt(list[0].id);
  else renderPromptList();
});
for (const tier of ["core", "refine", "advanced"]) {
  byId(tier+"Tier").addEventListener("click",()=>setTier(tier));
}
byId("nextPrompt").addEventListener("click",()=>movePrompt(1));
byId("previousPrompt").addEventListener("click",()=>movePrompt(-1));
byId("changeSession").addEventListener("click",changeSession);
byId("callsign").addEventListener("input",(e)=>{
  e.target.value=e.target.value.toUpperCase();
});
const cached=sessionStorage.getItem("phonelink-session-id");
if(cached && /^[0-9a-f]{32}$/.test(cached)) loadSession(cached);
