"use strict";
document.addEventListener("DOMContentLoaded",()=>{
 const $=id=>document.getElementById(id);
 const escape=s=>String(s??"").replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
 const pct=x=>Number.isFinite(x)?(x*100).toFixed(1)+"%":"—";
 const num=x=>Number.isFinite(x)?x.toFixed(2):"—";
 let options=null,current=null,result=null,plays=0,completed=0,firstPlay=0,url=null,busy=false;
 const voice=$("ct-voice"),audio=$("ct-audio"),answer=$("ct-answer"),speechlike=$("ct-speechlike");
 const storageKey="cantus-copy-session-v1";
 function error(s){$("ct-error").textContent=s;$("ct-error").hidden=!s}
 async function request(path,body){const r=await fetch(path,body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});const j=await r.json();if(!r.ok)throw Error(j.error||"Request failed");return j}
 function modes(){return [...$("ct-modes").querySelectorAll("input:checked")].map(x=>x.value)}
 function conditions(){return [...$("ct-conditions").querySelectorAll("input:checked")].map(x=>{const [channel,snr]=x.value.split(":");return {channel,snr:snr===undefined?null:Number(snr)}})}
 function estimate(){
   const cells=modes().reduce((n,m)=>n+(m!=="cw20"&&$("ct-spelling").value==="both"?2:1),0)*conditions().length;
   const strategy=$("ct-strategy").value,finite=strategy==="balanced",n=cells*Number($("ct-count").value);
   $("ct-count-label").hidden=!finite;
   $("ct-strategy-help").textContent=finite?"Balanced trials, then reveal all results.":strategy==="random"?"Endless shuffled cycles through your selected pool; pause or score whenever you like.":"Hidden matched comparisons from the research queue, mixed with shuffled random exploration. Pause or score whenever you like.";
   $("ct-estimate").textContent=finite?n+" trials · "+modes().length+" waveforms × "+conditions().length+" conditions":cells+" eligible combinations · no fixed trial limit";
   $("ct-start").disabled=!cells||(finite&&n>(options?.max_trials||120))||busy;
 }

 function channel(r){return r.channel==="clean"?"Clean":({qrm1:"1 tone + noise",qrm3:"3 tones + noise"}[r.channel]||r.channel.toUpperCase())+" "+r.snr+" dB"}
 function spelling(r){return r.spelling==="letters"?"Letters":r.spelling==="morse"?"Morse":"NATO / ITU"}
 function voiceLabel(v){return options?.voices?.find(x=>x.id===v)?.label||v||"—"}
 function mode(m){return options?.modes.find(x=>x.id===m)?.label||m}
 function visible(id){for(const name of ["ct-setup","ct-active","ct-results"])$(name).hidden=name!==id}
 function listDisplay(){$("ct-listens").textContent=plays+" listen"+(plays===1?"":"s")+" · "+completed+" completed";$("ct-play").textContent=plays?"↻ Replay":"▶ Listen";$("ct-submit").disabled=busy||!plays;$("ct-skip").disabled=busy||!plays;saveProgress()}
 function saveProgress(){if(!current)return;try{const draft=JSON.stringify({token:current.token,index:current.index,plays,completed,firstPlay,answer:answer.value,speechlike:speechlike.value});sessionStorage.setItem(storageKey,draft);sessionStorage.setItem(storageKey+":"+current.token,draft)}catch{}}
 function readProgress(token=null){try{return JSON.parse(sessionStorage.getItem(token?storageKey+":"+token:storageKey)||"null")}catch{return null}}
 function removeProgress(token=null,keepDraft=false){try{if(!token||readProgress()?.token===token)sessionStorage.removeItem(storageKey);if(token&&!keepDraft)sessionStorage.removeItem(storageKey+":"+token)}catch{}}
 function stop(){audio.pause();audio.currentTime=0;$("ct-stop").disabled=true}
 function resetAudio(){audio.pause();audio.removeAttribute("src");audio.load();if(url)URL.revokeObjectURL(url);url=null}
 function setBusy(b){busy=b;$("ct-play").disabled=b;$("ct-stop").disabled=b||audio.paused;$("ct-submit").disabled=b||!plays;$("ct-skip").disabled=b||!plays;$("ct-answer").disabled=b;speechlike.disabled=b;$("ct-abandon").disabled=b;$("ct-finish-early").disabled=b;estimate()}
 function showTrial(j,resume=null,autoplay=false){
   if(j.done){finish(j);return}
   resetAudio();current=j;plays=0;completed=0;firstPlay=0;answer.value="";speechlike.value="";
   if(resume?.token===j.token&&resume?.index===j.index){plays=resume.plays;completed=resume.completed;firstPlay=resume.firstPlay;answer.value=resume.answer||"";speechlike.value=resume.speechlike||""}
   const bytes=Uint8Array.from(atob(j.wav_base64),c=>c.charCodeAt(0));url=URL.createObjectURL(new Blob([bytes],{type:"audio/wav"}));audio.src=url;current.wav_base64=null;
   const infinite=j.total===null;
   $("ct-progress-text").textContent=infinite?"Trial "+j.index+" · continuous": "Trial "+j.index+" of "+j.total;
   $("ct-progress-bar").hidden=infinite;
   if(!infinite){$("ct-progress-bar").max=j.total;$("ct-progress-bar").value=j.index-1}
   $("ct-auto-label").hidden=!infinite;
   $("ct-revision").textContent="Revision "+(j.revision||options?.revision||"");$("ct-retry").hidden=true;visible("ct-active");error("");setBusy(false);listDisplay();$("ct-play").focus();if(autoplay&&infinite&&$("ct-autoplay").checked)playClip(true)
 }
 function download(j){const a=document.createElement("a");const blob=URL.createObjectURL(new Blob([JSON.stringify(j,null,2)],{type:"application/json"}));a.href=blob;a.download="cantus-copy-"+j.id+".json";a.click();setTimeout(()=>URL.revokeObjectURL(blob),500)}
 function finish(j){
   result=j;current=null;resetAudio();removeProgress(j.id);visible("ct-results");setBusy(false);
   const n=j.answered??j.results.length,correct=j.results.filter(r=>r.correct).length,first=j.results.filter(r=>r.correct&&r.plays===1).length;
   const stat=(label,v)=>'<div class="stat"><span>'+escape(label)+'</span><strong>'+escape(v)+'</strong></div>';
   $("ct-stats").innerHTML=stat("Trials submitted",j.total===null?String(n):n+"/"+j.total)+stat("Exact callsign copy",correct+"/"+n+" · "+pct(n?correct/n:null))+stat("Correct after one listen",first+"/"+n)+stat("Mean listens",num(n?j.results.reduce((s,r)=>s+r.plays,0)/n:null));
   $("ct-results-title").textContent=j.total===null?"Continuous session results":j.status==="partial"?"Partial session results":"Session results";
   $("ct-summary").innerHTML=j.summary.map(r=>'<tr><td>'+escape(mode(r.mode))+'</td><td>'+escape(spelling(r))+'</td><td>'+escape(channel(r))+'</td><td class="'+(r.accuracy===1?"good":"")+'">'+r.correct+'/'+r.n+' · '+pct(r.accuracy)+'</td><td>'+r.first_play_correct+'/'+r.n+'</td><td>'+pct(r.cer)+'</td><td>'+num(r.mean_plays)+'</td><td>'+num(r.mean_plays_correct)+'</td><td>'+(r.speechlike_n?r.speechlike_count+"/"+r.speechlike_n:"—")+'</td></tr>').join("");
   $("ct-detail").innerHTML=j.results.map(r=>'<tr><td>'+escape(r.call)+'</td><td class="'+(r.correct?"good":"bad")+'">'+escape(r.normalized||"—")+'</td><td>'+escape(mode(r.mode))+'</td><td>'+escape(r.hypothesis_label||"Fixed test")+'</td><td>'+escape(voiceLabel(r.voice))+'</td><td>'+escape(spelling(r))+'</td><td>'+escape(channel(r))+'</td><td>'+r.plays+' / '+r.completed_plays+'</td><td>'+num(r.elapsed_s)+' s</td><td>'+escape(({1:"Mostly tones",2:"Mixed",3:"Mostly speech"})[r.speechlike]||"—")+'</td></tr>').join("");
   const hyps=j.hypothesis_summary||[];
   $("ct-hypothesis-results").hidden=!hyps.length;
   $("ct-hypothesis-body").innerHTML=hyps.flatMap(h=>h.arms.map(r=>'<tr><td>'+escape(h.label)+'</td><td>'+escape(mode(r.mode))+'</td><td>'+escape(spelling(r))+'</td><td>'+escape(channel(r))+'</td><td>'+r.correct+'/'+r.n+'</td><td>'+pct(r.cer)+'</td><td>'+num(r.mean_plays)+'</td></tr>')).join("");
   loadHistory()
 }
 async function resumeSession(id){
   if(current||busy){error("Pause or finish this session first.");return}
   setBusy(true);error("");
   try{showTrial(await request("/api/copy/current",{token:id}),readProgress(id))}
   catch(e){error(e.message);setBusy(false)}
 }
 async function endSession(id){
   if(busy)return;
   if(!confirm("Finish this session early and reveal the results? Only submitted trials will be scored. It cannot be resumed once revealed."))return;
   if(current)stop();
   setBusy(true);error("");
   try{finish(await request("/api/copy/finish",{token:id}))}
   catch(e){error(e.message);setBusy(false)}
 }
 async function loadHistory(){
   try{
     const h=await request("/api/copy/history");
     $("ct-history-body").innerHTML=h.length?h.map(r=>{
       const active=r.status==="active",n=r.answered??r.total;
       const correct=(r.summary||[]).reduce((s,x)=>s+x.correct,0),first=(r.summary||[]).reduce((s,x)=>s+x.first_play_correct,0);
       const action=active?(r.resumable?'<button class="secondary" data-resume="'+escape(r.id)+'">Resume</button> ':'')+'<button class="secondary" data-end="'+escape(r.id)+'">End &amp; score</button>':'<button class="secondary" data-result="'+escape(r.id)+'">View</button>';
       return '<tr><td>'+escape(new Date(r.updated_at||r.finished_at).toLocaleString())+'</td><td>'+escape(active?(r.resumable?"In progress":"Older revision"):r.status==="partial"?"Ended early":"Completed")+'</td><td>'+escape(r.revision)+'</td><td>'+escape(voiceLabel(r.voice))+'</td><td>'+escape(r.power)+'</td><td>'+(r.total===null?n+" · continuous":n+"/"+r.total)+'</td><td>'+(active?"—":correct+'/'+n)+'</td><td>'+(active?"—":first+'/'+n)+'</td><td>'+action+'</td></tr>'
     }).join(""):'<tr><td colspan="9">No sessions yet.</td></tr>';
     for(const b of $("ct-history-body").querySelectorAll("button")){
       b.onclick=async()=>{
         if(current||busy){error("Pause or finish this session before opening another.");return}
         if(b.dataset.resume)return resumeSession(b.dataset.resume);
         if(b.dataset.end)return endSession(b.dataset.end);
         try{finish(await request("/api/copy/result?id="+encodeURIComponent(b.dataset.result)))}catch(e){error(e.message)}
       }
     }
   }catch(e){error("History unavailable: "+e.message)}
 }
 $("ct-start").onclick=async()=>{
  error("");setBusy(true);$("ct-start").textContent="Preparing first clip…";
  try{showTrial(await request("/api/copy/start",{modes:modes(),conditions:conditions(),per_cell:Number($("ct-count").value),strategy:$("ct-strategy").value,power:$("ct-power").value,voice:voice.value,spelling:$("ct-spelling").value}))}
  catch(e){error(e.message);setBusy(false)}finally{$("ct-start").textContent="Start blind session"}
 };
 let playPending=false;
 async function playClip(auto=false){
  if(busy||!current||playPending)return;
  playPending=true;const trial=current;audio.pause();audio.currentTime=0;
  try{
   await audio.play();if(current!==trial){audio.pause();return}
   if(!firstPlay)firstPlay=Date.now();plays++;$("ct-stop").disabled=false;listDisplay();answer.focus()
  }catch(e){if(!auto)error("Playback failed: "+e.message)}
  finally{playPending=false}
 }
 $("ct-play").onclick=()=>playClip();
 $("ct-stop").onclick=stop;
 audio.addEventListener("ended",()=>{completed++;$("ct-stop").disabled=true;listDisplay()});
 answer.oninput=()=>{answer.value=answer.value.toUpperCase();saveProgress()};speechlike.onchange=saveProgress;
 async function advance(skip){
  if(busy||!current||!plays)return;
  stop();setBusy(true);error("");
  try{const j=await request("/api/copy/next",{token:current.token,index:current.index,answer:skip?"":answer.value,speechlike:speechlike.value?Number(speechlike.value):null,plays,completed,elapsed_s:Math.min((Date.now()-firstPlay)/1000,86400)});showTrial(j,null,true)}
  catch(e){error(e.message+" — retry loading the current trial.");$("ct-retry").hidden=false;setBusy(false)}
 }
 $("ct-answer-form").onsubmit=ev=>{ev.preventDefault();advance(false)};
 $("ct-skip").onclick=()=>advance(true);
 $("ct-retry").onclick=async()=>{if(!current)return;setBusy(true);try{showTrial(await request("/api/copy/current",{token:current.token}),readProgress())}catch(e){error(e.message);setBusy(false)}};
 $("ct-abandon").onclick=()=>{if(!current||busy)return;const token=current.token;saveProgress();current=null;resetAudio();removeProgress(token,true);visible("ct-setup");error("");setBusy(false);loadHistory()};
 $("ct-finish-early").onclick=()=>{if(current)endSession(current.token)};
 $("ct-new").onclick=()=>{result=null;visible("ct-setup");error("")};
 $("ct-save").onclick=()=>{if(result)download(result)};
 $("ct-history-refresh").onclick=loadHistory;
 $("ct-count").onchange=estimate;$("ct-strategy").onchange=estimate;
 $("ct-all-modes").onclick=()=>{for(const e of $("ct-modes").querySelectorAll("input"))e.checked=true;estimate()};
 $("ct-zero-focus").onclick=()=>{
   const pool=["cw20","ssb","ssb_ridge","f12_eq","f12_eq_ridge","f12_cue","f12_cue_ridge","f12_mux","f12_mux_ridge","f12_80","f12_80_ridge","f12_eq_stream"];
   for(const e of $("ct-modes").querySelectorAll("input"))e.checked=pool.includes(e.value);
   for(const e of $("ct-conditions").querySelectorAll("input"))e.checked=e.value==="awgn:0";
   $("ct-strategy").value="guided";estimate()
 };
 $("ct-qrm-focus").onclick=()=>{
   const pool=["cw20","ssb","ssb_ridge","f12_eq","f12_eq_ridge","f12_cue","f12_cue_ridge","f12_mux","f12_80"];
   for(const e of $("ct-modes").querySelectorAll("input"))e.checked=pool.includes(e.value);
   for(const e of $("ct-conditions").querySelectorAll("input"))e.checked=["awgn:0","qrm1:0","qrm3:0"].includes(e.value);
   $("ct-strategy").value="guided";estimate()
 };
 $("ct-cancel-focus").onclick=()=>{
   const pool=["cw20","ssb","ssb_cancel","f12_eq","f12_eq_ridge","f12_eq_cancel_only","f12_eq_cancel","f12_80","f12_80_cancel","f12_cue","f12_cue_cancel"];
   for(const e of $("ct-modes").querySelectorAll("input"))e.checked=pool.includes(e.value);
   for(const e of $("ct-conditions").querySelectorAll("input"))e.checked=["qrm1:0","qrm3:0"].includes(e.value);
   $("ct-strategy").value="guided";estimate()
 };
 $("ct-tx-focus").onclick=()=>{
   const pool=["cw20","ssb","ssb_level","f12_eq","f12_80","f12_cue","f12_level","f12_pitch","f12_hybrid"];
   for(const e of $("ct-modes").querySelectorAll("input"))e.checked=pool.includes(e.value);
   for(const e of $("ct-conditions").querySelectorAll("input"))e.checked=["clean","awgn:5","awgn:0","qrm1:0"].includes(e.value);
   $("ct-strategy").value="guided";estimate()
 };
 $("ct-crossover-focus").onclick=()=>{
   const pool=["ssb","ssb_level","f12_eq","f12_level","f12_hybrid"];
   for(const e of $("ct-modes").querySelectorAll("input"))e.checked=pool.includes(e.value);
   for(const e of $("ct-conditions").querySelectorAll("input"))e.checked=["clean","awgn:0","qrm1:0"].includes(e.value);
   $("ct-strategy").value="balanced";$("ct-count").value="2";$("ct-spelling").value="phonetic";estimate()
 };
 $("ct-layer-focus").onclick=()=>{
   const pool=["f12_eq","f12_hybrid","f12_layer10","f12_layer25","f12_layer_peak"];
   for(const e of $("ct-modes").querySelectorAll("input"))e.checked=pool.includes(e.value);
   for(const e of $("ct-conditions").querySelectorAll("input"))e.checked=["clean","awgn:0","qrm1:0"].includes(e.value);
   $("ct-strategy").value="balanced";$("ct-count").value="2";$("ct-spelling").value="phonetic";estimate()
 };
 $("ct-coded-focus").onclick=()=>{
   const pool=["f12_eq","f12_layer_peak","f12_code_peak","f12_code15","f12_code_event"];
   for(const e of $("ct-modes").querySelectorAll("input"))e.checked=pool.includes(e.value);
   for(const e of $("ct-conditions").querySelectorAll("input"))e.checked=["clean","awgn:0","qrm1:0"].includes(e.value);
   $("ct-strategy").value="balanced";$("ct-count").value="2";$("ct-spelling").value="phonetic";estimate()
 };
 $("ct-chirp-focus").onclick=()=>{
   const pool=["f12_eq","f12_code_event","f12_chirp55","f12_chirp75"];
   for(const e of $("ct-modes").querySelectorAll("input"))e.checked=pool.includes(e.value);
   for(const e of $("ct-conditions").querySelectorAll("input"))e.checked=["clean","awgn:0","qrm1:0"].includes(e.value);
   $("ct-strategy").value="balanced";$("ct-count").value="2";$("ct-spelling").value="phonetic";estimate()
 };
 $("ct-core-modes").onclick=()=>{for(const e of $("ct-modes").querySelectorAll("input"))e.checked=["cw20","ssb","f12_eq","f12_80","f12_eq_stream","f12_80_stream"].includes(e.value);estimate()};$("ct-spelling").onchange=estimate;$("ct-conditions").onchange=estimate;$("ct-modes").onchange=estimate;
 async function init(){
   try{options=await request("/api/copy/options");$("ct-coded-focus").hidden=!options.modes.some(m=>m.id==="f12_code_event");$("ct-chirp-focus").hidden=!options.modes.some(m=>m.id==="f12_chirp55");if(options.voices)voice.innerHTML=options.voices.map(v=>'<option value="'+escape(v.id)+'">'+escape(v.label)+'</option>').join("");$("ct-modes").innerHTML=options.modes.map(m=>'<label><input type="checkbox" value="'+escape(m.id)+'" '+(["cw20","ssb","f12_eq","f12_eq_stream","f12_80_stream","f12_mux","f12_cue"].includes(m.id)?"checked":"")+'> '+escape(m.label)+(m.id!=="ssb"&&!m.id.endsWith("_stream")&&!m.id.endsWith("_ridge")&&!m.id.endsWith("_cancel")&&!m.id.endsWith("_cancel_only")?" · raw RX":"")+'</label>').join("");estimate();await loadHistory();const saved=readProgress();if(saved?.token){try{showTrial(await request("/api/copy/current",{token:saved.token}),saved)}catch(e){removeProgress(saved.token,true);error(e.message+" — check saved sessions below.")}}}
   catch(e){error("Could not initialize copy test: "+e.message)}
 }
 init();
});
