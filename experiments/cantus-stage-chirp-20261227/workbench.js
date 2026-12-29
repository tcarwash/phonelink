"use strict";
const $=id=>document.getElementById(id);
const esc=x=>String(x??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const num=(v,d=1)=>Number.isFinite(v)?v.toFixed(d):"—";
const pct=v=>Number.isFinite(v)?(100*v).toFixed(1)+"%":"—";
let catalog, cards=[], labCards=[], blind=false, revealed=false, refShown=false, blindResults=[], reportRows=[], currentView="compare";
const PRIMARY=["v0","v0-neural","v0-stream-loopback","v0-stream"];
function runSort(a,b){let x=PRIMARY.indexOf(a.name),y=PRIMARY.indexOf(b.name);return (x<0?99:x)-(y<0?99:y)||a.name.localeCompare(b.name)}
function runName(n){return ({"v0":"v0 · raw RF","v0-neural":"v0 · neural recovery","v0-stream-loopback":"v0 · causal loopback","v0-stream":"v0 · streaming RX","qso-v0":"QSO v0 · phone vs CW"})[n]||n}
function modeName(m){return catalog?.modes[m]||m}
function condKey(r){return [r.condition,r.snr_db??"",r.seed??""].join("|")}
function condName(r){return r.condition==="clean"?"Clean · no impairment":r.condition.toUpperCase()+" · "+r.snr_db+" dB · seed "+r.seed}
function options(el,entries,prefer){const old=prefer??el.value;el.replaceChildren();for(const [v,t] of entries){const o=document.createElement("option");o.value=v;o.textContent=t;el.append(o)}if(entries.some(x=>x[0]===old))el.value=old;return el.value}
function notice(msg=""){$("notice").textContent=msg;$("notice").hidden=!msg}
function stat(label,value){return '<div class="stat"><span>'+esc(label)+'</span><strong>'+esc(value)+'</strong></div>'}
function metric(label,value,unit=""){return '<div class="metric"><small>'+esc(label)+'</small><strong>'+esc(value)+'</strong> <em>'+esc(unit)+'</em></div>'}
function selectView(name){currentView=name;document.querySelectorAll(".view").forEach(s=>s.hidden=s.id!==name);document.querySelectorAll(".tab").forEach(t=>t.classList.toggle("active",t.dataset.view===name));if(name==="results")renderTable(); }
function makeCard(el,index,isLab=false){
  el.innerHTML='<div class="sample-head"><h2><span class="letter">'+(index?"B":"A")+'</span>Sample '+(index?"B":"A")+'</h2><span class="mode-label"></span></div>'+
  '<div class="controls '+(isLab?"single":"")+'">'+(!isLab?'<label>Experiment<select class="run"></select></label>':'')+'<label>Waveform<select class="mode"></select></label>'+
  (isLab?'<div class="weights" hidden><div class="eyebrow">Relative formant power</div>'+[1,2,3].map((n,i)=>'<label class="weights-row">F'+n+'<input class="weight" type="range" min="0" max="100" value="'+[20,70,10][i]+'"><span class="weight-out"></span></label>').join("")+'<div class="weight-track"><i></i><i></i><i></i></div><div class="weight-note">Normalized to unit oscillator power</div></div>':'')+'</div>'+
  '<div class="sample-body"><div class="trace"><canvas class="spec" width="720" height="258" aria-label="Spectrogram"></canvas><div class="trace-label">Received spectrum</div><div class="trace-empty">Select a sample</div></div><canvas class="wave" width="720" height="80" aria-label="Waveform"></canvas><audio controls preload="none"></audio><div class="metrics"></div><div class="transcript"><small>ASR transcript</small><p>Not scored</p></div>'+
  (!isLab?'<label class="listen-answer">Your transcription<textarea placeholder="Type what you heard…" rows="2"></textarea></label><label class="rating">Intelligibility<select><option value="">Not rated</option><option value="0">0 · None</option><option value="1">1 · Fragments</option><option value="2">2 · Partial</option><option value="3">3 · Mostly</option><option value="4">4 · All</option></select><span class="human-score"></span></label>':'<a class="download" hidden download="cantus-render.wav">Download received WAV</a><p class="small-note render-info"></p>')+'</div>';
  const q=s=>el.querySelector(s);const player=q("audio");player.preload="metadata";q(".sample-body").insertBefore(player,q(".trace"));if(isLab)q(".sample-body").insertBefore(q(".weights"),q(".transcript"));const card={el,index,isLab,q,run:q(".run"),mode:q(".mode"),audio:q("audio"),row:null,url:null,revision:0,blob:null};
  if(!isLab){card.run.onchange=()=>{populateModes(card);updateCard(card)};card.mode.onchange=()=>updateCard(card)}
  else{card.mode.onchange=()=>weightsUI(card);el.querySelectorAll(".weight").forEach(e=>e.oninput=()=>weightsUI(card))}
  card.audio.addEventListener("play",()=>document.querySelectorAll("audio").forEach(a=>{if(a!==card.audio)a.pause()}));
  return card;
}
function weightsUI(card){const w=[...card.el.querySelectorAll(".weight")].map(x=>Number(x.value));const sum=w.reduce((a,b)=>a+b,0);card.q(".weights").hidden=card.mode.value!=="custom";card.el.querySelectorAll(".weight-out").forEach((e,i)=>e.textContent=sum?Math.round(w[i]/sum*100)+"%":"0%");card.el.querySelectorAll(".weight-track i").forEach((e,i)=>e.style.width=(sum?w[i]/sum*100:0)+"%")}
function runRows(run){return run.items.filter(r=>r.clip===$("compare-clip").value&&condKey(r)===$("compare-condition").value)}
function populateConditions(){let m=new Map;for(const run of catalog.runs)for(const r of run.items)if(r.clip===$("compare-clip").value)m.set(condKey(r),condName(r));const e=[...m.entries()].sort((a,b)=>a[0].localeCompare(b[0]));const old=$("compare-condition").value;options($("compare-condition"),e,old||e.find(x=>x[0].startsWith("clean|"))?.[0]);}
function populateRun(card,preferred){const runs=catalog.runs.filter(r=>runRows(r).length);options(card.run,runs.map(r=>[r.name,runName(r.name)]),preferred||card.run.value||($("compare-clip").value.startsWith("qso")?"qso-v0":"v0"));populateModes(card,card.mode.value||(!card.index?"ssb":$("compare-clip").value.startsWith("qso")?"f12_eq_stream":"f123_70"))}
function populateModes(card,preferred){const run=catalog.runs.find(r=>r.name===card.run.value);const rows=run?runRows(run):[];const modes=[...new Set(rows.map(r=>r.mode))];options(card.mode,modes.map(m=>[m,modeName(m)]),preferred||card.mode.value)}
function sampleUrl(run,row){return "/api/audio?run="+encodeURIComponent(run)+"&id="+encodeURIComponent(row.id)}
function updateCard(card){const run=catalog.runs.find(r=>r.name===card.run.value);const row=run&&runRows(run).find(r=>r.mode===card.mode.value);if(!row){clearCard(card,"No matching sample");return}showCard(card,{...row,run:run.name},sampleUrl(run.name,row))}
function clearCard(card,msg){card.revision++;card.audio.pause();card.audio.removeAttribute("src");card.audio.load();card.q(".trace-empty").textContent=msg;card.q(".trace-empty").hidden=false;card.q(".metrics").innerHTML="";card.q(".transcript p").textContent="Not scored";if(card.q(".qso-field-results"))card.q(".qso-field-results").hidden=true;card.q(".mode-label").textContent="";card.row=null;}
function setMetrics(card,row){let h=metric("PAPR",num(row.tx?.papr_db,2),"dB")+metric("99% occupied BW",num(row.tx?.obw99_hz,0),"Hz")+metric("Airtime",num(row.airtime_s,2),"s");
 if(Number.isFinite(row.word_errors)&&row.ref_words)h+=metric("ASR WER",pct(row.word_errors/row.ref_words));
 if(row.chirps?.events){h+=metric("Chirp BER",pct(row.chirps.ber))+metric("Chirp decisions",row.chirps.events);}
 if(row.fraction_power_retained!=null)h+=metric("TX filter retained",pct(row.fraction_power_retained));
 if(row.field_results){h+=metric("QSO fields",Object.values(row.field_results).filter(f=>f.status==="correct").length+"/"+Object.keys(row.field_results).length);h+=metric("Complete exchange",row.full_exchange?"Yes":"No")}
 card.q(".metrics").innerHTML=h;
 let f=card.q(".qso-field-results");if(!f){f=document.createElement("div");f.className="qso-field-results transcript";card.q(".transcript").after(f)}f.hidden=!row.field_results;if(row.field_results)f.innerHTML='<small>Exact field recovery · automatic</small>'+Object.entries(row.field_results).map(([k,v])=>'<div class="qso-field"><span>'+esc(k)+'</span><span>'+esc(v.expected)+'</span><strong class="'+(v.status==="correct"?"good":"bad")+'">'+esc(v.received||"Missing")+'</strong></div>').join("");
 card.q(".transcript p").textContent=row.asr_error?"ASR unavailable: "+row.asr_error:row.hyp===undefined?"Not scored":(row.hyp||"(No recognized words)");
}
async function showCard(card,row,url,buffer=null){
  const rev=++card.revision;card.row=row;card.url=url;
  card.audio.pause();card.audio.src=url;card.audio.load();
  card.q(".mode-label").textContent=modeName(row.mode);setMetrics(card,row);
  card.q(".trace-empty").hidden=false;card.q(".trace-empty").textContent="Loading spectrum…";
  if(card.isLab){card.q(".download").hidden=false;card.q(".download").href=url;card.q(".download").download=row.clip+"-"+row.mode+".wav";card.q(".render-info").textContent="Rendered in "+num(row.render_ms,1)+" ms · "+condName(row)}
  else if(!blind){card.q("textarea").value="";card.q(".rating select").value="";card.q(".human-score").textContent=""}
  try{
   if(!buffer){const resp=await fetch(url);if(!resp.ok)throw new Error("Audio unavailable");buffer=await resp.arrayBuffer()}const data=wavPCM(buffer);if(rev!==card.revision)return;
   drawSpectrogram(card.q(".spec"),data.samples,data.fs);drawWave(card.q(".wave"),data.samples);card.q(".trace-empty").hidden=true;
  }catch(e){if(rev===card.revision)card.q(".trace-empty").textContent="Audio visualization unavailable"}
}
function updateShared(){populateConditions();const src=catalog.clips.find(x=>x.id===$("compare-clip").value);$("source-audio").src=src?.source||"";refShown=false;updateReference();for(const card of cards){populateRun(card);updateCard(card)}}
function updateReference(){const clip=catalog.clips.find(x=>x.id===$("compare-clip").value);$("reference-text").textContent=refShown&&!blind?clip?.ref||"": "Hidden until you choose to reveal it.";$("ref-toggle").textContent=refShown?"Hide reference":"Show reference";$("ref-toggle").disabled=blind}
function wordTokens(x){return x.toLowerCase().replace(/[^a-z0-9 ]+/g," ").trim().split(/\s+/).filter(Boolean)}
function wer(ref,hyp){const a=wordTokens(ref),b=wordTokens(hyp);let p=Array.from({length:b.length+1},(_,i)=>i);for(let i=1;i<=a.length;i++){let n=[i];for(let j=1;j<=b.length;j++)n.push(Math.min(p[j]+1,n[j-1]+1,p[j-1]+(a[i-1]!==b[j-1])));p=n}return a.length?p[b.length]/a.length:null}
function startBlind(){
 if(cards.some(c=>!c.row))return notice("Choose two available samples first.");
 notice();blind=true;revealed=false;blindResults=[];const pairs=cards.map(c=>({row:c.row,url:c.url}));if(Math.random()<.5)pairs.reverse();
 $("compare-settings").hidden=true;$("blind-banner").hidden=false;$("blind").textContent="Cancel blind test";$("save-blind").hidden=true;refShown=false;updateReference();
 for(let i=0;i<2;i++){const c=cards[i];c.el.classList.add("blind");c.q("textarea").value="";c.q(".rating select").value="";c.q(".human-score").textContent="";showCard(c,pairs[i].row,pairs[i].url)}
}
function cancelBlind(){blind=false;revealed=false;$("compare-settings").hidden=false;$("blind-banner").hidden=true;$("blind").textContent="Start blind A/B";for(const c of cards){c.el.classList.remove("blind");updateCard(c)}refShown=false;updateReference()}
function reveal(){
 const ref=catalog.clips.find(c=>c.id===$("compare-clip").value)?.ref||"";
 blindResults=cards.map(c=>{const text=c.q("textarea").value;const rating=c.q(".rating select").value;const w=wer(ref,text);c.q(".human-score").textContent=text?"WER "+pct(w):"Not transcribed";return {run:c.row.run,id:c.row.id,mode:c.row.mode,clip:c.row.clip,condition:c.row.condition,snr_db:c.row.snr_db,seed:c.row.seed,transcript:text,rating,ref,wer:w}});
 blind=false;revealed=true;$("compare-settings").hidden=false;$("blind-banner").hidden=true;$("blind").textContent="Start blind A/B";$("save-blind").hidden=false;
 for(const c of cards){c.el.classList.remove("blind");populateRun(c,c.row.run);populateModes(c,c.row.mode)}
 refShown=true;updateReference();
}
function download(name,text,type){const blob=new Blob([text],{type});const url=URL.createObjectURL(blob);const a=document.createElement("a");a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
async function renderLab(){
 notice();const button=$("render");$("export-render").disabled=true;button.disabled=true;button.textContent="Rendering…";
 try{
  await Promise.all(labCards.map(async c=>{c.el.classList.add("loading");const weights=[...c.el.querySelectorAll(".weight")].map(x=>Number(x.value));const data={clip:$("lab-clip").value,mode:c.mode.value,profile:$("lab-profile").value,snr:Number($("lab-snr").value),seed:Number($("lab-seed").value),weights,power_reference:$("lab-power").value,score:$("lab-asr").checked};
   const r=await fetch("/api/render",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});const ans=await r.json();if(!r.ok)throw new Error(ans.error||"Render failed");
   const bytes=Uint8Array.from(atob(ans.wav_base64),ch=>ch.charCodeAt(0));const url=URL.createObjectURL(new Blob([bytes],{type:"audio/wav"}));if(c.blob)URL.revokeObjectURL(c.blob);c.blob=url;await showCard(c,ans.item,url,bytes.buffer);
  }));
  $("export-render").disabled=false;
 }catch(e){notice(e.message)}finally{labCards.forEach(c=>c.el.classList.remove("loading"));button.disabled=false;button.textContent="Render A/B"}
}
function resultConditions(){const run=catalog.runs.find(r=>r.name===$("result-run").value);let map=new Map;for(const r of run?.report||[])map.set(r.condition+"|"+(r.snr_db??""),r.condition==="clean"?"Clean":r.condition.toUpperCase()+" · "+r.snr_db+" dB");options($("result-condition"),[["all","All conditions"],...map.entries()]);renderTable()}
function renderTable(){
 if(!catalog)return;const run=catalog.runs.find(r=>r.name===$("result-run").value);if(!run)return;
 const cond=$("result-condition").value, sort=$("result-sort").value;reportRows=(run.report||[]).filter(r=>cond==="all"||[r.condition,r.snr_db??""].join("|")===cond).sort((a,b)=>sort==="mode"?a.mode.localeCompare(b.mode):(a[sort]??Infinity)-(b[sort]??Infinity));
 const qso=reportRows.some(r=>r.field_accuracy!=null);
 const header=$("results-body").closest("table").querySelector("thead");
 const best=reportRows.filter(r=>Number.isFinite(r.wer)).reduce((v,r)=>Math.min(v,r.wer),Infinity);
 const papr=reportRows.filter(r=>Number.isFinite(r.tx_papr_db)).reduce((v,r)=>Math.min(v,r.tx_papr_db),Infinity);
 $("result-stats").innerHTML=stat("Saved audio samples",run.count)+stat("Metric rows",reportRows.length)+stat("Lowest WER",pct(best))+stat("Lowest PAPR",num(papr,2)+" dB");
 if(qso){
 header.innerHTML='<tr><th>Waveform</th><th>Channel</th><th>Exact call</th><th>Report</th><th>Serial</th><th>Country</th><th>Section</th><th>All fields</th><th>Conversation WER</th><th>Airtime</th><th>PAPR</th><th>Clips</th></tr>';
 $("results-body").innerHTML=reportRows.map(r=>'<tr><td>'+esc(modeName(r.mode))+'</td><td>'+esc(r.condition==="clean"?"Clean":r.condition.toUpperCase()+" "+r.snr_db+" dB")+'</td><td>'+pct(r.call_accuracy)+'</td><td>'+pct(r.report_accuracy)+'</td><td>'+pct(r.serial_accuracy)+'</td><td>'+pct(r.country_accuracy)+'</td><td>'+pct(r.section_accuracy)+'</td><td>'+pct(r.all_fields_accuracy)+'</td><td>'+pct(r.conversation_wer)+'</td><td>'+num(r.airtime_s,1)+' s</td><td>'+num(r.tx_papr_db,2)+' dB</td><td>'+esc(r.n)+'</td></tr>').join("");
 $("result-stats").innerHTML=stat("Saved samples",run.count)+stat("Rows",reportRows.length)+stat("Best exact calls",pct(Math.max(...reportRows.map(r=>r.call_accuracy??0))))+stat("Best complete exchange",pct(Math.max(...reportRows.map(r=>r.all_fields_accuracy??0))));
 $("results-body").closest(".table-wrap").querySelector(".table-note").textContent="Equal peak envelope power; 2400 Hz noise reference. Whisper is not trained for modulated speech; CW has known dit timing and carrier. These are automated scores, not human results.";
 }else{
 header.innerHTML='<tr><th>Waveform</th><th>Channel</th><th>WER</th><th>CER</th><th>PAPR</th><th>99% BW</th><th>Chirp BER</th><th>Clips</th></tr>';
 $("results-body").closest(".table-wrap").querySelector(".table-note").textContent="WER is uncapped. High or missing intelligibility scores are not hidden. Chirp BER uses known event timing, not full synchronization.";
 $("results-body").innerHTML=reportRows.length?reportRows.map(r=>'<tr><td>'+esc(modeName(r.mode))+'</td><td>'+esc(r.condition==="clean"?"Clean":r.condition.toUpperCase()+" "+r.snr_db+" dB")+'</td><td class="'+(r.wer>.8?"bad":"")+'">'+pct(r.wer)+'</td><td>'+pct(r.cer)+'</td><td>'+num(r.tx_papr_db,2)+' dB</td><td>'+num(r.tx_obw99_hz,0)+' Hz</td><td>'+pct(r.event_ber)+'</td><td>'+esc(r.n)+'</td></tr>').join(""):'<tr><td colspan="8">No saved ASR report for this run.</td></tr>';}
 const t=run.timing||[];$("timing-panel").hidden=!t.length;if(t.length){const sum=k=>t.reduce((s,r)=>s+(r.encode?.[k]||0)+(r.decode?.[k]||0),0);const avg=k=>t.reduce((s,r)=>s+(r[k]?.mean_ms||0),0)/t.length;$("timing-stats").innerHTML=stat("TX mean / frame",num(avg("encode"),3)+" ms")+stat("RX mean / hop",num(avg("decode"),3)+" ms")+stat("Frame deadlines missed",sum("late_frames"))+stat("Measured frames",sum("frames"))}
}
function exportCSV(){if(!reportRows.length)return notice("There are no metric rows to export.");const keys=Object.keys(reportRows[0]);const cell=v=>'"'+String(v??"").replaceAll('"','""')+'"';download("cantus-results.csv",keys.join(",")+"\n"+reportRows.map(r=>keys.map(k=>cell(r[k])).join(",")).join("\n"),"text/csv")}
function wavPCM(buf){
 const dv=new DataView(buf);let offset=12, channels,fs,bits,fmt,start,size;
 while(offset+8<=buf.byteLength){const id=String.fromCharCode(...new Uint8Array(buf,offset,4)),len=dv.getUint32(offset+4,true);if(id==="fmt "){fmt=dv.getUint16(offset+8,true);channels=dv.getUint16(offset+10,true);fs=dv.getUint32(offset+12,true);bits=dv.getUint16(offset+22,true)}if(id==="data"){start=offset+8;size=Math.min(len,buf.byteLength-start);break}offset+=8+len+(len&1)}
 if(!start||!fs||!channels)throw Error("Invalid WAV");
 const bytes=bits/8,n=Math.floor(size/(bytes*channels)),samples=new Float32Array(n);
 for(let i=0;i<n;i++){let sum=0;for(let c=0;c<channels;c++){const p=start+(i*channels+c)*bytes;let v=0;if(fmt===3&&bits===32)v=dv.getFloat32(p,true);else if(bits===16)v=dv.getInt16(p,true)/32768;else if(bits===8)v=(dv.getUint8(p)-128)/128;else if(bits===32)v=dv.getInt32(p,true)/2147483648;else if(bits===24){let a=dv.getUint8(p)|(dv.getUint8(p+1)<<8)|(dv.getInt8(p+2)<<16);v=a/8388608}sum+=v}samples[i]=sum/channels}
 return {samples,fs};
}
function fft(re,im){const n=re.length;for(let i=1,j=0;i<n;i++){let b=n>>1;while(j&b){j^=b;b>>=1}j^=b;if(i<j){[re[i],re[j]]=[re[j],re[i]];[im[i],im[j]]=[im[j],im[i]]}}for(let len=2;len<=n;len<<=1){let angle=-2*Math.PI/len;for(let i=0;i<n;i+=len){for(let j=0;j<len/2;j++){const a=angle*j,c=Math.cos(a),s=Math.sin(a),k=i+j,l=k+len/2,rr=re[l]*c-im[l]*s,ii=re[l]*s+im[l]*c;re[l]=re[k]-rr;im[l]=im[k]-ii;re[k]+=rr;im[k]+=ii}}}}
function palette(v){v=Math.max(0,Math.min(1,v));const stops=[[5,14,25],[18,52,93],[23,126,156],[63,211,184],[251,235,128]];const p=v*4,i=Math.min(3,Math.floor(p)),f=p-i;return stops[i].map((x,k)=>Math.round(x+(stops[i+1][k]-x)*f))}
function drawSpectrogram(c,samples,fs){const ctx=c.getContext("2d"),W=c.width,H=c.height,left=47,right=12,top=24,bottom=30,pw=W-left-right,ph=H-top-bottom;
 ctx.fillStyle="#071018";ctx.fillRect(0,0,W,H);
 const N=512, cols=Math.min(260,pw),maxHz=3000,bins=Math.min(255,Math.ceil(maxHz*N/fs)),vals=new Float32Array(cols*(bins+1));let peak=-120;
 const re=new Float64Array(N),im=new Float64Array(N),win=Float64Array.from({length:N},(_,i)=>.5-.5*Math.cos(2*Math.PI*i/(N-1)));
 for(let x=0;x<cols;x++){const center=Math.floor(x/(cols-1)*(samples.length-1));for(let j=0;j<N;j++){re[j]=(samples[center+j-N/2]||0)*win[j];im[j]=0}fft(re,im);for(let b=0;b<=bins;b++){const d=20*Math.log10(Math.hypot(re[b],im[b])+1e-8);vals[x*(bins+1)+b]=d;peak=Math.max(peak,d)}}
 const image=ctx.createImageData(pw,ph);
 for(let y=0;y<ph;y++){const b=Math.min(bins,Math.round((1-y/(ph-1))*maxHz*N/fs));for(let x=0;x<pw;x++){const col=Math.min(cols-1,Math.floor(x/pw*cols)),v=(vals[col*(bins+1)+b]-peak+55)/55;const [r,g,bl]=palette(v),k=(y*pw+x)*4;image.data[k]=r;image.data[k+1]=g;image.data[k+2]=bl;image.data[k+3]=255}}
 ctx.putImageData(image,left,top);ctx.strokeStyle="#bed7e52c";ctx.fillStyle="#91a6b8";ctx.font="11px system-ui";ctx.textAlign="right";
 for(let hz=0;hz<=3000;hz+=500){const y=top+ph*(1-hz/3000);ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(W-right,y);ctx.stroke();ctx.fillText(hz===0?"0":hz/1000+"k",left-7,y+3)}
 ctx.textAlign="center";const dur=samples.length/fs;for(let i=0;i<=5;i++){const x=left+pw*i/5;ctx.beginPath();ctx.moveTo(x,top);ctx.lineTo(x,top+ph);ctx.stroke();ctx.fillText((dur*i/5).toFixed(1)+"s",x,top+ph+19)}ctx.textAlign="left";ctx.fillText("Hz",9,15);
}
function drawWave(c,samples){const t=c.getContext("2d"),w=c.width,h=c.height;t.clearRect(0,0,w,h);t.fillStyle="#0a131c";t.fillRect(0,0,w,h);t.strokeStyle="#345063";t.beginPath();t.moveTo(0,h/2);t.lineTo(w,h/2);t.stroke();t.strokeStyle="#63dcca";t.beginPath();const step=Math.max(1,Math.floor(samples.length/w));for(let i=0;i<w;i++){let lo=0,hi=0;for(let j=i*step;j<Math.min(samples.length,(i+1)*step);j++){lo=Math.min(lo,samples[j]);hi=Math.max(hi,samples[j])}t.moveTo(i,h/2-hi*h*.48);t.lineTo(i,h/2-lo*h*.48)}t.stroke()}
async function loadCatalog(initial=false){
 notice();try{const r=await fetch("/api/catalog");if(!r.ok)throw Error("Catalog unavailable");catalog=await r.json();catalog.runs.sort(runSort);$("status").className="status ok";$("status").innerHTML="<span></span>"+catalog.runs.length+" runs · "+catalog.runs.reduce((s,r)=>s+r.count,0)+" samples";
 const clips=new Set(catalog.runs.flatMap(r=>r.items.map(x=>x.clip)));options($("compare-clip"),catalog.clips.filter(c=>clips.has(c.id)).map(c=>[c.id,c.kind==="exchange"?c.id+" · QSO exchange":c.kind==="conversation"?c.id+" · conversation":c.id]),$("compare-clip").value||"p227_002_mic1");options($("lab-clip"),catalog.clips.map(c=>[c.id,c.kind==="exchange"?c.id+" · QSO exchange":c.kind==="conversation"?c.id+" · conversation":c.id]),$("lab-clip").value||"p227_002_mic1");options($("lab-profile"),catalog.profiles.map(p=>[p,p==="clean"?"Clean":p.toUpperCase()]),$("lab-profile").value||"awgn");
 for(const card of labCards){options(card.mode,Object.entries(catalog.render_modes||catalog.modes).filter(([m])=>m!=="cw20"||$("lab-clip").value.startsWith("qso")),card.mode.value||(card.index?"custom":"f2_const"));weightsUI(card)}
 options($("result-run"),catalog.runs.map(r=>[r.name,runName(r.name)]),$("result-run").value||"v0");resultConditions();if(!blind)updateShared();
 }catch(e){$("status").className="status error";$("status").innerHTML="<span></span>Offline";notice(e.message)}
}
document.addEventListener("DOMContentLoaded",()=>{
 cards=[...document.querySelectorAll("#compare-cards .sample")].map((e,i)=>makeCard(e,i));labCards=[0,1].map(i=>makeCard($("lab-card-"+i),i,true));
 document.querySelectorAll(".tab").forEach(t=>t.onclick=()=>selectView(t.dataset.view));
 $("compare-clip").onchange=updateShared;$("compare-condition").onchange=()=>{for(const c of cards){populateRun(c);updateCard(c)}};
 $("ref-toggle").onclick=()=>{refShown=!refShown;updateReference()};$("refresh").onclick=()=>loadCatalog();$("blind").onclick=()=>blind?cancelBlind():startBlind();$("reveal").onclick=reveal;$("save-blind").onclick=()=>download("cantus-human-scores.json",JSON.stringify(blindResults,null,2),"application/json");
 $("lab-clip").onchange=()=>{const q=$("lab-clip").value.startsWith("qso");$("lab-power").value=q?"peak":"mean";for(const c of labCards){options(c.mode,Object.entries(catalog.render_modes||catalog.modes).filter(([m])=>m!=="cw20"||q),c.mode.value);weightsUI(c)}};
 $("lab-snr").oninput=()=>$("snr-value").textContent=$("lab-snr").value+" dB";$("lab-profile").onchange=()=>$("lab-snr").disabled=$("lab-profile").value==="clean";$("render").onclick=renderLab;$("export-render").onclick=()=>download("cantus-render-pair.json",JSON.stringify(labCards.map(c=>c.row),null,2),"application/json");
 $("result-run").onchange=resultConditions;$("result-condition").onchange=renderTable;$("result-sort").onchange=renderTable;$("csv").onclick=exportCSV;
 $("source-audio").addEventListener("play",()=>document.querySelectorAll(".sample audio").forEach(a=>a.pause()));
 loadCatalog(true);
});