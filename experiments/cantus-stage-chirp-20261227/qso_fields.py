"""Transcript-side QSO field extraction: no target-conditioned correction."""
import re
from phonelink.callsign_tts import ITU, DIGITS
CALL_RE=re.compile(r"^[A-Z]{1,3}\d[A-Z]{1,4}$")
PHONETIC={v.lower():chr(65+i) for i,v in enumerate(ITU)}
PHONETIC.update(alpha="A",juliet="J",xray="X",niner="9")
PHONETIC.update({v:str(i) for i,v in enumerate(DIGITS)})
PHONETIC.update({str(i):str(i) for i in range(10)})
PHONETIC.update({chr(i):chr(i).upper() for i in range(97,123)})
NUM={v:str(i) for i,v in enumerate(DIGITS)}
NUM.update(niner="9",oh="0")
TENS={"twenty":20,"thirty":30,"forty":40,"fifty":50,"sixty":60,"seventy":70,"eighty":80,"ninety":90}
COUNTRIES=("UNITED STATES","NEW ZEALAND","UNITED KINGDOM","CANADA","GERMANY","AUSTRALIA","JAPAN","FRANCE","ITALY","SPAIN","BRAZIL","MEXICO","IRELAND","NORWAY","SWEDEN","FINLAND","SOUTH AFRICA","ARGENTINA","CHILE","INDIA","CHINA","USA","UK")
SECTIONS=("EASTERN WASHINGTON","WESTERN WASHINGTON","OREGON","IDAHO","MONTANA","WESTERN MASSACHUSETTS","EASTERN MASSACHUSETTS","NORTHERN CALIFORNIA","SOUTHERN CALIFORNIA","WESTERN NEW YORK","EASTERN NEW YORK","ALASKA","HAWAII")

def tokenize(s):
    s=re.sub(r"\bx[\s-]+ray\b","xray",s.lower())
    s=re.sub(r"\b([a-z0-9]+(?:-[a-z0-9]+)+)\b",lambda m:m.group().replace("-","") if CALL_RE.fullmatch(m.group().replace("-","").upper()) else m.group(),s)
    return re.findall(r"[a-z0-9]+",s)

def after(words,cues):
    for i,w in enumerate(words):
        if w in cues:
            j=i+1
            while j<len(words) and words[j] in ("is","number","a","the"): j+=1
            yield words[j:j+12]

def call_value(words):
    candidates=list(after(words,{"call","callsign","sign"}))
    for i in range(len(words)-1):
        if words[i:i+2]==["this","is"]: candidates.append(words[i+2:i+14])
    # Compact written callsign anywhere is a useful fallback, no lexicon.
    for group in candidates+[words]:
        if not group: continue
        if CALL_RE.fullmatch(group[0].upper()): return group[0].upper()
        chars=[]
        for w in group:
            if w in PHONETIC: chars.append(PHONETIC[w])
            else: break
        call="".join(chars)
        if CALL_RE.fullmatch(call): return call
    for w in words:
        if CALL_RE.fullmatch(w.upper()): return w.upper()
    return None

def number_value(group,maxlen):
    out=""
    for w in group:
        if w.isdigit(): out+=w
        elif w in NUM: out+=NUM[w]
        elif w in TENS:
            out+=str(TENS[w])
        else: break
        if len(out)>=maxlen: break
    # Parse 'fifty nine' as 59 without reference-aware repair.
    if len(group)>=2 and group[0] in TENS and group[1] in NUM:
        out=str(TENS[group[0]]+int(NUM[group[1]]))
    return out if 0<len(out)<=maxlen else None

def country_value(w):
    text=" ".join(w).upper()
    for c in sorted(COUNTRIES,key=len,reverse=True):
        if text==c or text.startswith(c+" "): return {"USA":"UNITED STATES","UK":"UNITED KINGDOM"}.get(c,c)
    return None
def section_value(w):
    text=" ".join(w).upper()
    return next((c for c in sorted(SECTIONS,key=len,reverse=True) if text==c or text.startswith(c+" ")),None)
def parse_fields(hyp):
    w=tokenize(hyp); call=call_value(w)
    report=next((a for g in after(w,{"report","rpt","rst","rs"}) if (a:=number_value(g,3)) and len(a) in (2,3)),None)
    serial=next((a for g in after(w,{"serial"}) if (a:=number_value(g,6))),None)
    country=next((a for g in after(w,{"country"}) if (a:=country_value(g))),None)
    section=next((a for g in after(w,{"section"}) if (a:=section_value(g))),None)
    return dict(call=call,report=report,serial=serial,country=country,section=section)
def evaluate_fields(hyp,expected):
    got=parse_fields(hyp)
    out={}
    for k,v in expected.items():
        h=got.get(k)
        equal=(int(h)==int(v) if h and k=="serial" and h.isdigit() and v.isdigit() else h==v)
        out[k]=dict(expected=v,received=h,status="correct" if equal else "missing" if h is None else "wrong")
    return out

