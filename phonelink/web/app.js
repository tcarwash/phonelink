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
  show("exportZip", true);
  byId("recordTab").disabled=false;
  byId("trainTab").disabled=false;
  byId("voiceTab").disabled=false;
  setLabMode("record");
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
function ttsOnlyGuest() {
  if(isBusy())return;
  state.session=null;
  clearPreview();
  show("setup",false);show("studio",true);
  show("exportZip",false);
  byId("recordTab").disabled=true;
  byId("trainTab").disabled=true;
  byId("voiceTab").disabled=true;
  text("activeCall","VOICE LAB");
  text("sessionCreated","Synthetic speech demonstration • no recording, callsign or consent required");
  setLabMode("tts");
}
byId("tryTts").addEventListener("click",ttsOnlyGuest);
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

// Local speech model training + TTS codec testing (speaker identity stays in session metadata).
const labState = {mode:"record", models:[], modelId:null, training:false};
const LAB_MODES = ["record","train","tts","voice"];
function labStatus(id, message, type="normal") {
  const element = byId(id);
  element.textContent = String(message);
  element.className = "status-message " + (type==="normal" ? "" : type);
}
function setLabMode(mode) {
  if(!LAB_MODES.includes(mode) || (!state.session && mode!=="tts") || isBusy()) return;
  labState.mode = mode;
  for(const which of LAB_MODES) {
    show(which+"Workspace", mode===which);
    const tab = byId(which+"Tab");
    tab.classList.toggle("active", mode===which);
    tab.setAttribute("aria-pressed", String(mode===which));
  }
  if(mode==="train") {
    renderTrainingData();
    refreshModels().catch(e=>labStatus("trainingStatus",e.message,"error"));
  }
  if(mode==="tts") {
    refreshModels().catch(e=>labStatus("ttsStatus",e.message,"error"));
  }
  if(mode==="voice") {
    refreshVoiceTTS().catch(e=>labStatus("voicePrepareStatus",e.message,"error"));
  }
}
function renderTrainingData() {
  if (!state.session) return;
  const recordings=state.session.recordings.filter(r=>r.status==="keep");
  const duration=recordings.reduce((sum,r)=>sum+Number(r.duration_seconds),0);
  text("trainingDataSummary", recordings.length+" kept take"+(recordings.length===1?"":"s")+
    " • "+seconds(duration)+" total (maximum 10 minutes)");
  byId("startTraining").disabled=!recordings.length || labState.training;
  const opts=byId("auditionRecording");
  const previous=opts.value;
  opts.replaceChildren(...recordings.map(r=>{
    const p=state.session.prompts.find(x=>x.id===r.prompt_id);
    return new Option((p?.title||r.prompt_id)+" • "+seconds(r.duration_seconds),r.id);
  }));
  if(recordings.some(r=>r.id===previous)) opts.value=previous;
  byId("auditionButton").disabled=!recordings.length || !labState.modelId;
}
async function refreshModels(preferred=null) {
  const data=await api("/api/lab/models");
  labState.models=data;
  const current=preferred || labState.modelId || "mixed-lpc64-public";
  const found=data.find(x=>x.id===current) || data[0];
  labState.modelId=found?.id || null;
  for(const id of ["modelSelect","ttsModelSelect"]) {
    const select=byId(id);
    select.replaceChildren(...data.map(m=>new Option(
      (m.scope==="public" ? "OPEN • ":"LOCAL • ")+m.label,m.id
    )));
    if(found)select.value=found.id;
  }
  renderModelMetrics();
  if(state.session)renderTrainingData();
  byId("generateTts").disabled=!found;
  if(!found)labStatus("ttsStatus","No acoustic dictionary found; load or train a model first.","error");
  return data;
}
function renderModelMetrics() {
  const m=labState.models.find(x=>x.id===labState.modelId);
  if(!m) {text("modelMetrics","No acoustic models available.");return;}
  const train=m.training?.lpc_reflection_mse;
  const valid=m.validation?.lpc_reflection_mse;
  const message=[
    m.description||"Experimental LPC acoustic codebook",
    "Type: "+(m.scope==="public"?"open-data base":"locally trained session model")+
       " • "+m.codebook_entries+" spectral units • codebook tag "+m.codebook_tag,
    "Training: "+m.train_clips+" recordings / "+seconds(m.train_audio_seconds)+
      " • LPC feature error "+(train??"n/a"),
    "Validation: "+m.validation_clips+" recordings / "+seconds(m.validation_audio_seconds)+
      " • LPC feature error "+(valid??"n/a"),
    ...(m.validation_new_speaker ? [
      "Unseen speaker validation • LPC error "+m.validation_new_speaker.lpc_reflection_mse
    ] : []),
    m.holdout_method||m.split_note||"No independent speaker held-out score",
    m.scope==="public" ? (m.sources
      ? "Sources: LJ Speech (public domain) + VCTK (CC BY 4.0, University of Edinburgh)."
      : "Source: LJ Speech • public domain.") :
      "Stored privately on this workstation; source audio is not uploaded.",
    "This is NOT a text-to-speech voice model or a trained speaker clone."
  ];
  text("modelMetrics",message.join("\n"));
}
function updateModelSelection(id) {
  if (!labState.models.some(m=>m.id===id))return;
  labState.modelId=id;
  byId("modelSelect").value=id;
  byId("ttsModelSelect").value=id;
  renderModelMetrics();
}
async function startLocalTraining() {
  if(labState.training || !state.session)return;
  labState.training=true;
  byId("startTraining").disabled=true;
  try {
    const job=await api("/api/lab/train",{
      method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({session_id:state.session.id,size:Number(byId("trainSize").value)})
    });
    labStatus("trainingStatus","Training requested. This uses only kept audio on your workstation.");
    const deadline=Date.now()+5*60*1000;
    while(Date.now()<deadline) {
      await new Promise(resolve=>setTimeout(resolve,900));
      const stateNow=await api("/api/lab/jobs/"+job.id);
      labStatus("trainingStatus",stateNow.progress||stateNow.status);
      if(stateNow.status==="complete"){
        await refreshModels(stateNow.result.id);
        labStatus("trainingStatus","Saved local acoustic dictionary. You can now A/B test your recording or text-to-speech.","success");
        return;
      }
      if(stateNow.status==="error")throw new Error(stateNow.error||"Training failed");
    }
    throw new Error("Training status timed out; refresh Train & evaluate to inspect saved models.");
  } catch(e) {
    labStatus("trainingStatus",e.message||String(e),"error");
  } finally {
    labState.training=false;
    renderTrainingData();
  }
}
function setPlayer(id,url) {
  const audio=byId(id);
  audio.src=url;
  audio.load();
}
async function generateTtsTest() {
  if (!labState.modelId)return labStatus("ttsStatus","Choose an acoustic model in Train & evaluate.","error");
  const button=byId("generateTts");button.disabled=true;
  try {
    labStatus("ttsStatus","Generating local synthetic speech and LPC reconstruction…");
    const result=await api("/api/lab/tts",{
      method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({
        text:byId("ttsText").value,voice:byId("ttsVoice").value,
        model_id:labState.modelId,bitrate:Number(byId("ttsBitrate").value)
      })
    });
    setPlayer("ttsReference",result.reference_url);
    setPlayer("ttsDecoded",result.decoded_url);
    show("ttsPlayers",true);
    labStatus("ttsStatus",result.bitrate_bps+" source bps • "+seconds(result.source_duration_s)+
      " • "+result.acoustic_source_bytes+" acoustic bytes. Both samples use generic synthetic TTS; neither is a learned personal voice.","success");
  } catch(e) {
    labStatus("ttsStatus",e.message||String(e),"error");
  } finally {
    button.disabled=false;
  }
}
async function auditionRecordedTake() {
  if(!labState.modelId)return labStatus("auditionStatus","Select an acoustic model first.","error");
  const rid=byId("auditionRecording").value;
  if(!rid)return labStatus("auditionStatus","Record and keep a sample first.","error");
  const button=byId("auditionButton");button.disabled=true;
  try {
    labStatus("auditionStatus","Reconstructing your saved take…");
    const data=await api("/api/lab/audition",{
      method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({
        recording_id:rid,model_id:labState.modelId,
        bitrate:Number(byId("auditionBitrate").value)
      })
    });
    setPlayer("auditionReference",data.reference_url);
    setPlayer("auditionDecoded",data.decoded_url);
    show("auditionPlayer",true);
    labStatus("auditionStatus",data.bitrate_bps+" source bps • "+
      data.acoustic_source_bytes+" coded bytes; compare consonants, pitch and pauses.","success");
  } catch(e) {
    labStatus("auditionStatus",e.message||String(e),"error");
  } finally {
    button.disabled=false;
  }
}
for(const mode of LAB_MODES)byId(mode+"Tab").addEventListener("click",()=>setLabMode(mode));
byId("modelSelect").addEventListener("change",e=>updateModelSelection(e.target.value));
byId("ttsModelSelect").addEventListener("change",e=>updateModelSelection(e.target.value));
byId("startTraining").addEventListener("click",startLocalTraining);
byId("generateTts").addEventListener("click",generateTtsTest);
byId("auditionButton").addEventListener("click",auditionRecordedTake);
byId("openTrainFromTts").addEventListener("click",()=>state.session?setLabMode("train"):changeSession());


// Speaker-conditioned (not codec-codebook) voice TTS studio.
const voiceState = {status:null, manifest:null, activeJob:null, busy:false, lastComparisonStamp:null};
const voiceUrl=() => "/api/voice-tts/session/"+state.session.id;
function voiceMsg(field,message,kind="normal"){
  labStatus(field,message,kind);
}
async function refreshVoiceTTS(){
  if(!state.session)return;
  const data=await api(voiceUrl());
  voiceState.status=data;
  const kept=state.session.recordings.filter(x=>x.status==="keep");
  const duration=kept.reduce((n,x)=>n+x.duration_seconds,0);
  text("voiceDataSummary",kept.length+" approved takes • "+
       seconds(duration)+" of private audio • "+(data.has_dataset?"TTS clips prepared":"TTS clips not prepared"));
  const engine=data.engine;
  text("voiceEngineStatus",engine.installed
    ? (engine.gpu_verified
      ? "F5-TTS GPU runtime verified ("+(engine.torch_version||"PyTorch")+"). Pretrained checkpoint download and generation still need validation. Noncommercial pretrained weights."
      : "F5 checkout and Python environment found, but GPU operation has not been verified. Fine-tuning remains blocked.")
    : "F5-TTS is not installed yet. Run scripts/setup_f5_tts.sh on the workstation before fine-tuning or personal TTS generation. Preparing and correcting transcripts works without it.");
  byId("voicePrepare").disabled=data.has_dataset||voiceState.busy;
  byId("voiceSetup").disabled=engine.installed||voiceState.busy;
  byId("voiceTrain").disabled=!data.has_dataset||!engine.gpu_verified||voiceState.busy;
  byId("voiceExport").disabled=!data.has_dataset||voiceState.busy;
  byId("voiceSpeak").disabled=!data.has_dataset||!engine.installed||voiceState.busy;
  byId("voiceCompareRF").disabled=!data.has_dataset||!data.checkpoint||!engine.installed||voiceState.busy;
  if(data.latest_comparison && data.latest_comparison.generated_utc!==voiceState.lastComparisonStamp){
    renderRFComparison(data.latest_comparison);
  }
  if(data.has_dataset){
    voiceState.manifest=await api(voiceUrl()+"/review");
    renderVoiceReviews();
  } else {
    voiceState.manifest=null;
    byId("voiceReviewList").replaceChildren();
    text("voiceReviewSummary","No clips prepared yet. Start with the preparation button.");
  }
  if(data.checkpoint){
    voiceMsg("voiceTrainStatus","A fine-tuned checkpoint is available. Compare it with the pretrained model.","success");
  }
}
function renderVoiceReviews(){
  const manifest=voiceState.manifest;
  if(!manifest)return;
  const clips=manifest.clips;
  const pending=clips.filter(x=>x.split!=="exclude"&&!x.reviewed);
  const train=clips.filter(x=>x.split==="train"&&x.reviewed);
  const valid=clips.filter(x=>x.split==="validation"&&x.reviewed);
  text("voiceReviewSummary",
      clips.length+" clips • "+pending.length+" need review • "+
      train.length+" training approved • "+valid.length+" validation approved"+
      " • Train/validation assignments apply to an entire original recording.");
  const filter=byId("voiceReviewFilter").value;
  const view=clips.filter(x=>filter==="all"||(filter==="unreviewed"
    ?x.split!=="exclude"&&!x.reviewed:x.split===filter));
  const list=byId("voiceReviewList");list.replaceChildren();
  if(!view.length){
    const p=document.createElement("p");p.className="empty";
    p.textContent="No clips in this filter.";list.append(p);return;
  }
  // Keep DOM light on long recordings; navigation by filters for now.
  for(const clip of view){
    const card=document.createElement("div");card.className="voice-clip";
    const headline=document.createElement("div");headline.className="take-meta";
    headline.textContent=clip.source_prompt_id+" • "+seconds(clip.duration_seconds)+
      " • "+(clip.asr_draft?"ASR suggestion (unverified)":"No transcript")+
      (clip.reviewed?" • ✓ reviewed":"");
    const audio=document.createElement("audio");
    audio.controls=true;audio.preload="none";
    audio.src=voiceUrl()+"/clips/"+clip.id+".wav";
    const label=document.createElement("label");label.className="field";
    const title=document.createElement("span");title.textContent="Exactly what was spoken";
    const edit=document.createElement("textarea");
    edit.value=clip.transcript||"";
    edit.rows=2;edit.maxLength=260;edit.spellcheck=true;
    label.append(title,edit);
    const controls=document.createElement("div");controls.className="voice-clip-controls";
    const split=document.createElement("select");
    for(const key of ["train","validation","exclude"]){
      const o=new Option(key==="train"?"Training":key==="validation"?"Validation (held-out)":"Exclude",key);
      split.add(o);
    }
    split.value=clip.split;
    const check=document.createElement("label");check.className="voice-review-check";
    const approved=document.createElement("input");
    approved.type="checkbox";approved.checked=clip.reviewed;
    check.append(approved,document.createTextNode(" I checked this text against the audio"));
    const save=document.createElement("button");
    save.className="secondary";save.textContent="Save clip review";
    save.addEventListener("click",async ()=>{
      save.disabled=true;
      try{
        if(approved.checked&&!edit.value.trim()){
          throw Error("Enter the actual words or uncheck reviewed.");
        }
        await api(voiceUrl()+"/clips/"+clip.id+"/review",{
          method:"POST",headers:{"Content-Type":"application/json"},
          body:JSON.stringify({
            transcript:edit.value,reviewed:approved.checked,split:split.value
          })
        });
        voiceState.manifest=await api(voiceUrl()+"/review");
        renderVoiceReviews();
        voiceMsg("voicePrepareStatus","Saved review for "+clip.source_prompt_id+".","success");
      }catch(e){voiceMsg("voicePrepareStatus",e.message,"error");save.disabled=false;}
    });
    controls.append(split,check,save);
    card.append(headline,audio,label,controls);
    list.append(card);
  }
}
async function voiceRequestWithTimeout(path,options={},timeoutMs=12000){
  // A hung fetch used to strand voiceState.busy and the disabled TTS button.
  const controller=new AbortController();
  const timer=setTimeout(()=>controller.abort(),timeoutMs);
  try{
    return await api(path,{...options,signal:controller.signal});
  }catch(e){
    if(e.name==="AbortError"){
      throw Error("Lost contact with the TTS server. The job may still be running; refresh to reconnect before requesting another synthesis.");
    }
    throw e;
  }finally{clearTimeout(timer);}
}
async function fetchVoiceJob(jobId,timeoutMs=12000){
  return voiceRequestWithTimeout("/api/voice-tts/jobs/"+jobId,{},timeoutMs);
}
async function pollVoiceJob(jobId,which,deadlineMs=30*60*1000,onProgress=null){
  const started=Date.now();
  while(Date.now()-started<deadlineMs){
    const j=await fetchVoiceJob(jobId);
    const elapsed=Math.floor((Date.now()-started)/1000);
    voiceMsg(which,(j.progress||j.status)+" · "+elapsed+"s elapsed");
    if(onProgress)onProgress(j,elapsed);
    if(j.status==="complete")return j.result;
    if(j.status==="error")throw Error(j.error||"TTS job failed");
    await new Promise(resolve=>setTimeout(resolve,1600));
  }
  throw Error("TTS polling timed out. The server job might still be running; refresh before submitting another job.");
}
async function prepareVoiceTTS(){
  if(!state.session||voiceState.busy)return;
  voiceState.busy=true;byId("voicePrepare").disabled=true;
  try{
    const job=await api(voiceUrl()+"/prepare",{
      method:"POST",headers:{"Content-Type":"application/json"},body:"{}"
    });
    voiceMsg("voicePrepareStatus","Preparing and transcribing speaker audio locally…");
    const result=await pollVoiceJob(job.id,"voicePrepareStatus",40*60*1000);
    await refreshVoiceTTS();
    voiceMsg("voicePrepareStatus",result.clips+" clips prepared. Review every draft transcript before training.","success");
  }catch(e){voiceMsg("voicePrepareStatus",e.message,"error");}
  finally{voiceState.busy=false;await refreshVoiceTTS().catch(()=>{});}
}
async function exportVoiceTTS(){
  if(!state.session)return;
  try{
    const result=await api(voiceUrl()+"/export",{
      method:"POST",headers:{"Content-Type":"application/json"},body:"{}"
    });
    voiceMsg("voiceTrainStatus",result.train_count+" train clips ("+
      seconds(result.train_seconds)+") and "+result.validation_count+
      " held-out clips ("+seconds(result.validation_seconds)+
      ") validated. Training CSV prepared privately.","success");
  }catch(e){voiceMsg("voiceTrainStatus",e.message,"error");}
}
async function startVoiceTraining(){
  if(!state.session||voiceState.busy)return;
  if(!confirm("Train a personal voice on this machine using the reviewed audio? F5 pretrained weights are CC BY-NC (noncommercial). Training uses local compute and may consume significant GPU memory."))return;
  voiceState.busy=true;
  byId("voiceTrain").disabled=true;
  try{
    const job=await api(voiceUrl()+"/finetune",{
      method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({epochs:Number(byId("voiceEpochs").value)})
    });
    voiceMsg("voiceTrainStatus","Fine-tuning F5-TTS on reviewed recordings…");
    await pollVoiceJob(job.id,"voiceTrainStatus",6*60*60*1000);
    voiceMsg("voiceTrainStatus","Personal TTS checkpoint saved. Use the test area below to hear new speech.","success");
  }catch(e){voiceMsg("voiceTrainStatus",e.message,"error");}
  finally{voiceState.busy=false;await refreshVoiceTTS().catch(()=>{});}
}
async function showVoiceTrainingLog(){
  if(!state.session)return;
  try{
    const data=await api(voiceUrl()+"/log");
    byId("voiceTrainLog").textContent=data.log||"No fine-tuning log yet.";
    show("voiceTrainLog",true);
  }catch(e){voiceMsg("voiceTrainStatus",e.message,"error");}
}
async function speakPersonalTts(){
  if(!state.session||voiceState.busy)return;
  const button=byId("voiceSpeak");
  const idleLabel=button.textContent;
  voiceState.busy=true;
  button.disabled=true;
  button.setAttribute("aria-busy","true");
  button.textContent="Queuing synthesis…";
  voiceMsg("voiceSpeakStatus","Submitting TTS request; the first model load can take several minutes.");
  try{
    const task=await voiceRequestWithTimeout(voiceUrl()+"/speak",{
      method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({
        text:byId("voiceText").value,
        finetuned:byId("voiceModelMode").value==="fine",
        pronunciation:byId("voicePronunciation").value
      })
    },15000);
    voiceState.activeJob=task.id;
    voiceMsg("voiceSpeakStatus","Synthesizing locally; model startup can take a couple of minutes.");
    const result=await pollVoiceJob(task.id,"voiceSpeakStatus",20*60*1000,(job,elapsed)=>{
      button.textContent=(job.status==="queued"?"Queued":"Generating")+" · "+elapsed+"s";
    });
    setPlayer("voiceOutputAudio",result.audio_url);
    show("voiceOutputAudio",true);
    voiceMsg("voiceSpeakStatus",
      "Synthesized using "+result.model+" with a reviewed reference clip. Listen critically for similarity and intelligibility.","success");
  }catch(e){voiceMsg("voiceSpeakStatus",e.message,"error");}
  finally{
    voiceState.activeJob=null;
    voiceState.busy=false;
    button.removeAttribute("aria-busy");
    button.textContent=idleLabel;
    button.disabled=!state.session||!voiceState.status?.has_dataset||!voiceState.status?.engine?.installed;
    byId("voiceCompareRF").disabled=!voiceState.status?.checkpoint;
  }
}
function renderRFComparison(report){
  const panel=byId("voiceCompareResults");
  panel.replaceChildren();
  voiceState.lastComparisonStamp=report.generated_utc;
  const intro=document.createElement("p");
  intro.textContent="Synthesized text: "+report.spoken_text+
    ". RFsim uses an approximate FM audio path (UHF mobile profile, seed 42); not K6 hardware.";
  panel.append(intro);
  for(const model of report.models){
    const column=document.createElement("div");
    column.className="voice-compare-model";
    const head=document.createElement("h3");
    head.textContent=model.name==="pretrained"?"Pretrained / reference":"Fine-tuned / reference";
    column.append(head);
    for(const [name,label] of [
      ["clean","Original TTS (no radio channel)"],
      ["strong","RFsim FM · 30 dB SNR"],
      ["challenging","RFsim FM · 12 dB SNR"],
    ]){
      const item=document.createElement("label");
      item.textContent=label;
      const player=document.createElement("audio");
      player.controls=true;
      player.preload="none";
      player.src=model.audio[name];
      item.append(player);
      column.append(item);
    }
    panel.append(column);
  }
}
async function comparePersonalTTSRF(){
  if(!state.session||voiceState.busy)return;
  const button=byId("voiceCompareRF");
  const idleLabel=button.textContent;
  voiceState.busy=true;
  button.disabled=true;
  byId("voiceSpeak").disabled=true;
  button.textContent="Queuing comparison…";
  button.setAttribute("aria-busy","true");
  try{
    const job=await voiceRequestWithTimeout(voiceUrl()+"/compare-rfsim",{
      method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({
        text:byId("voiceText").value,
        pronunciation:byId("voicePronunciation").value,
      }),
    },15000);
    voiceState.activeJob=job.id;
    voiceMsg("voiceCompareStatus","Generating both TTS versions and passing each through RFsim FM. This launches both models and can take several minutes.");
    const result=await pollVoiceJob(job.id,"voiceCompareStatus",40*60*1000,(job,elapsed)=>{
      button.textContent="Comparing · "+elapsed+"s";
    });
    renderRFComparison(result);
    voiceMsg("voiceCompareStatus","A/B test ready. Listen to the two clean samples first, then compare both FM reception conditions.","success");
  }catch(e){voiceMsg("voiceCompareStatus",e.message,"error");}
  finally{
    voiceState.activeJob=null;
    voiceState.busy=false;
    button.removeAttribute("aria-busy");
    button.textContent=idleLabel;
    await refreshVoiceTTS().catch(()=>{});
  }
}
async function setupPersonalTtsEngine(){
  if(!state.session||voiceState.busy)return;
  if(!confirm("Install the optional F5-TTS runtime into an isolated Python environment? This downloads third-party code and dependencies; its pretrained weights are noncommercial."))return;
  voiceState.busy=true;
  byId("voiceSetup").disabled=true;
  try{
    const job=await api(voiceUrl()+"/setup",{
      method:"POST",headers:{"Content-Type":"application/json"},body:"{}"
    });
    voiceMsg("voiceTrainStatus","Installing F5-TTS dependencies. This doesn't send your recordings anywhere.");
    await pollVoiceJob(job.id,"voiceTrainStatus",60*60*1000);
    voiceMsg("voiceTrainStatus","F5-TTS runtime installed; GPU compatibility and model downloads still need verification.","success");
  }catch(e){voiceMsg("voiceTrainStatus",e.message,"error");}
  finally{voiceState.busy=false;await refreshVoiceTTS().catch(()=>{});}
}
byId("voiceSetup").addEventListener("click",setupPersonalTtsEngine);
byId("voicePrepare").addEventListener("click",prepareVoiceTTS);
byId("voiceReload").addEventListener("click",()=>refreshVoiceTTS().catch(e=>voiceMsg("voicePrepareStatus",e.message,"error")));
byId("voiceReviewFilter").addEventListener("change",renderVoiceReviews);
byId("voiceExport").addEventListener("click",exportVoiceTTS);
byId("voiceTrain").addEventListener("click",startVoiceTraining);
byId("voiceLog").addEventListener("click",showVoiceTrainingLog);
byId("voiceSpeak").addEventListener("click",speakPersonalTts);
byId("voiceCompareRF").addEventListener("click",comparePersonalTTSRF);

const cached=sessionStorage.getItem("phonelink-session-id");
if(cached && /^[0-9a-f]{32}$/.test(cached)) loadSession(cached);
