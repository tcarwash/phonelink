"""Generate (do not apply) workbench patch. No restart or live changes."""
from pathlib import Path
import difflib,py_compile
HERE=Path(__file__).resolve().parent;OUT=HERE.parents[1]/'demo/cantus/chirp-event-v1'
def exactly(s,old,new):
    if s.count(old)!=1:raise RuntimeError(f'expected exactly one target {old!r}, got {s.count(old)}')
    return s.replace(old,new)
def main():
    changes={}
    path=HERE/'copytest.py';s=path.read_text()
    s=exactly(s,'from coded_event import CODE_MODES,render as render_coded','from coded_event import CODE_MODES,render as render_coded\nfrom chirp_event import BUDGETS as CHIRP_BUDGETS,render as render_chirp\nCHIRP_MODES={m:f"F1/F2 + {b:.0%} power-switched chirp cues" for m,b in CHIRP_BUDGETS.items()}')
    s=exactly(s,'NAMES.update(CODE_MODES)','NAMES.update(CODE_MODES)\nNAMES.update(CHIRP_MODES)')
    s=exactly(s,'+tuple(CODE_MODES)\n','+tuple(CODE_MODES)+tuple(CHIRP_MODES)\n')
    s=exactly(s,'"layer_tx.py","coded_texture.py","coded_event.py"):','"layer_tx.py","coded_texture.py","coded_event.py","chirp_event.py"):')
    s=exactly(s,'\ndef build(x,mode,features):','\nCHIRP_SIGNATURE=hashlib.sha256(Path(__file__).with_name("chirp_event.py").read_bytes()).hexdigest()[:16]\n\ndef build(x,mode,features):')
    s=exactly(s,'    if mode in CODE_MODES:return render_coded(x,mode,features)','    if mode in CODE_MODES:return render_coded(x,mode,features)\n    if mode in CHIRP_MODES:return render_chirp(x,mode,features)')
    s=exactly(s,'code_signature=s.get("code_signature"),','code_signature=s.get("code_signature"),chirp_signature=s.get("chirp_signature"),')
    s=exactly(s,'code_signature=CODE_SIGNATURE if any(m in CODE_MODES for m in modes) else None,','code_signature=CODE_SIGNATURE if any(m in CODE_MODES for m in modes) else None,chirp_signature=CHIRP_SIGNATURE if any(m in CHIRP_MODES for m in modes) else None,')
    s=exactly(s,'code_signature=r.get("code_signature"),','code_signature=r.get("code_signature"),chirp_signature=r.get("chirp_signature"),')
    s=exactly(s,'    if r.get("code_signature") not in (None,CODE_SIGNATURE):return False','    if r.get("code_signature") not in (None,CODE_SIGNATURE):return False\n    if r.get("chirp_signature") not in (None,CHIRP_SIGNATURE):return False')
    compile(s,'copytest.py','exec');changes[path]=s
    path=HERE/'workbench.html';s=path.read_text()
    s=exactly(s,'<button id="ct-coded-focus" class="secondary" hidden>Coded texture</button>','<button id="ct-coded-focus" class="secondary" hidden>Coded texture</button><button id="ct-chirp-focus" class="secondary" hidden>Chirp cues</button>')
    changes[path]=s
    path=HERE/'copytest.js';s=path.read_text()
    insertion=''' $("ct-chirp-focus").onclick=()=>{
   const pool=["f12_eq","f12_code_event","f12_chirp55","f12_chirp75"];
   for(const e of $("ct-modes").querySelectorAll("input"))e.checked=pool.includes(e.value);
   for(const e of $("ct-conditions").querySelectorAll("input"))e.checked=["clean","awgn:0","qrm1:0"].includes(e.value);
   $("ct-strategy").value="balanced";$("ct-count").value="2";$("ct-spelling").value="phonetic";estimate()
 };
'''
    s=exactly(s,' $("ct-core-modes").onclick=',insertion+' $("ct-core-modes").onclick=')
    s=exactly(s,'$("ct-coded-focus").hidden=!options.modes.some(m=>m.id==="f12_code_event");','$("ct-coded-focus").hidden=!options.modes.some(m=>m.id==="f12_code_event");$("ct-chirp-focus").hidden=!options.modes.some(m=>m.id==="f12_chirp55");')
    changes[path]=s
    patch=''.join(''.join(difflib.unified_diff(p.read_text().splitlines(True),s.splitlines(True),fromfile=p.name,tofile=p.name)) for p,s in changes.items())
    out=OUT/'workbench-chirp.patch'
    if out.exists():raise RuntimeError('patch exists')
    out.write_text(patch);print(out, 'bytes',len(patch))
if __name__=='__main__':main()
