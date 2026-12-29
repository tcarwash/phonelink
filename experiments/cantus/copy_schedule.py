"""Blind continuous-play scheduler. Plans are checkpointable JSON objects."""
import json
from pathlib import Path
from collections import defaultdict
import math

def make(cells,strategy):
    return dict(strategy=strategy,cells=[dict(mode=m,channel=c,snr=s,spelling=p) for m,c,s,p in cells],
                queue=[],bag=[],blocks={},block_no=0)

def key(c):
    return (c["mode"],c["channel"],c["snr"],c["spelling"])

def shuffle_bag(state,rng,count):
    pool=state["cells"]; bag=state["bag"]
    result=[]
    while len(result)<count:
        if not bag:
            bag.extend(pool);rng.shuffle(bag)
        result.append(bag.pop())
    return result

def builtins(cells):
    lookup={key(c):c for c in cells}
    objectives=[]
    mode_pairs=[
        ("consonant_cue","Do short consonant residuals improve human copy?","f12_eq","f12_cue"),
        ("equal_rx","Does streaming recovery improve equal-power F1/F2?","f12_eq","f12_eq_stream"),
        ("heavy_rx","Does streaming recovery improve F2-heavy F1/F2?","f12_80","f12_80_stream"),
        ("raw_split","Does extra F2 power help raw copy?","f12_eq","f12_80"),
        ("stream_split","Does extra F2 power help decoded copy?","f12_eq_stream","f12_80_stream"),
        ("mux_vs_two","Can one time-multiplexed carrier preserve copy?","f12_mux","f12_eq"),
        ("mux_vs_ssb","Can time-multiplexed F1/F2 beat SSB?","f12_mux","ssb"),
        ("stream_vs_ssb","How does streaming F1/F2 compare with SSB?","ssb","f12_eq_stream"),
        ("f2_vs_two","Is a second formant worth its power?","f2","f12_eq"),
        ("third_formant","Does a third formant preserve missing distinctions?","f12_eq","f123_eq"),
    ]
    for name,label,m1,m2 in mode_pairs:
        for a in cells:
            if a["mode"]!=m1: continue
            b=lookup.get((m2,a["channel"],a["snr"],a["spelling"]))
            if b:
                ident=f'{name}:{a["channel"]}:{a["snr"]}:{a["spelling"]}'
                objectives.append(dict(id=ident,label=label,arms=[a,b],repeats=1))
    for a in cells:
        if a["mode"]=="ssb":
            b=lookup.get(("cw20",a["channel"],a["snr"],"morse"))
            if b:
                objectives.append(dict(id=f'cw_ref:{a["channel"]}:{a["snr"]}:{a["spelling"]}',label="CW versus SSB human benchmark",arms=[a,b],repeats=1))
        if a["spelling"]=="phonetic":
            b=lookup.get((a["mode"],a["channel"],a["snr"],"letters"))
            if b:
                objectives.append(dict(id=f'phonetics:{a["mode"]}:{a["channel"]}:{a["snr"]}',label="Do NATO words improve copy over letter names?",arms=[a,b],repeats=1))
    # Adjacent SNRs, holding modulation and spelling constant.
    groups=defaultdict(list)
    for a in cells:
        if a["channel"]!="clean": groups[(a["mode"],a["channel"],a["spelling"])].append(a)
    for (mode,ch,style),arms in groups.items():
        arms.sort(key=lambda x:x["snr"])
        for a,b in zip(arms,arms[1:]):
            objectives.append(dict(id=f'threshold:{mode}:{ch}:{a["snr"]}:{b["snr"]}:{style}',label="Map the human copy threshold",arms=[a,b],repeats=1))
    return objectives

def external(cells,power,path):
    """Local operator-authored campaign queue, constrained to the selected pool."""
    try:
        raw=json.loads(Path(path).read_text())
    except (OSError,ValueError): return []
    if not isinstance(raw,list): return []
    lookup={key(c):c for c in cells};out=[];ids=set()
    for x in raw[:64]:
        if not isinstance(x,dict):continue
        ident=x.get("id");label=x.get("label");arms=x.get("arms")
        repeats=x.get("repeats",1);blocks=x.get("blocks",2)
        if not isinstance(ident,str) or not ident or len(ident)>80 or ident in ids or not isinstance(label,str) or not 1<=len(label)<=160:continue
        if x.get("power",power)!=power or type(repeats)!=int or not 1<=repeats<=4 or type(blocks)!=int or not 1<=blocks<=50:continue
        if not isinstance(arms,list) or not 2<=len(arms)<=8:continue
        try: resolved=[lookup[key(a)] for a in arms]
        except (TypeError,KeyError):continue
        if len({key(a) for a in resolved})!=len(resolved):continue
        ids.add(ident)
        out.append(dict(id="queue:"+ident,label=label,arms=resolved,repeats=repeats,blocks=blocks))
    return out

def listening_stats(history, power, compatible=None, voice_family=None):
    """Summarize only submitted trials under the matching power reference.
    Never use the private future trial plan or expose scores to the listener.
    """
    stats=defaultdict(lambda: [0,0,0,0])
    if history is None:return stats
    for p in Path(history).glob("*.json"):
        try:
            d=json.loads(p.read_text())
            if not isinstance(d,dict) or d.get("power")!=power or (compatible and not compatible(d)):continue
            for r in d.get("results",[]):
                source="kitten" if str(r.get("voice","")).startswith("kitten:") else "espeak"
                if voice_family and source!=voice_family:continue
                k=key(r);n=int(r["ref_chars"]);e=int(r["char_errors"])
                if n<=0 or e<0:continue
                q=stats[k];q[0]+=1;q[1]+=int(bool(r["correct"]));q[2]+=e;q[3]+=n
        except (OSError,ValueError,TypeError,KeyError):
            continue
    return stats

def score_campaign(campaign,stats,blocks):
    # Deterministic heuristic, not a hypothesis test or a fitted psychometric
    # curve. Prefer under-sampled arms and the non-saturated readability region.
    rows=[stats.get(key(a),(0,0,0,0)) for a in campaign["arms"]]
    cert=[min(1.,(r[2]+2.5)/(r[3]+5)) for r in rows]
    unseen=sum(1/math.sqrt(1+r[0]) for r in rows)/len(rows)
    interesting=sum(4*x*(1-x) for x in cert)/len(rows)
    spread=max(cert)-min(cert)
    floor=all(r[0]>=4 and r[1]==0 and r[2]/max(1,r[3])>=.85 for r in rows)
    ceiling=all(r[0]>=4 and r[1]/r[0]>=.95 for r in rows)
    score=.65*unseen+.24*interesting+.11*spread-.08*blocks.get(campaign["id"],0)
    if floor or ceiling:score-=.55
    return score, floor or ceiling

def choose_adaptive(choices,stats,blocks,rng):
    if not choices:return None
    scored=[(score_campaign(x,stats,blocks),x) for x in choices]
    top=max(score for (score,_),_ in scored)
    return rng.choice([x for (score,_),x in scored if abs(score-top)<1e-9])

def next_arm(state,rng,power,campaign_path,history=None,compatible=None,voice_family=None):
    if not state["queue"]:
        state["block_no"]+=1
        block=state["block_no"]; strategy=state["strategy"]
        campaign=None
        # Every third block is an unconditioned sampled sweep, independent of scores.
        if strategy=="guided" and block%3!=0:
            eligible=[x for x in external(state["cells"],power,campaign_path)
                      if state["blocks"].get(x["id"],0)<x["blocks"]]
            if history is None:
                # Preserve deterministic operator queue behavior for standalone
                # historical fixtures that do not have saved listening data.
                if eligible: campaign=eligible[0]
                else:
                    choices=builtins(state["cells"])
                    if choices:
                        low=min(state["blocks"].get(x["id"],0) for x in choices)
                        campaign=rng.choice([x for x in choices if state["blocks"].get(x["id"],0)==low])
            else:
                stats=listening_stats(history,power,compatible,voice_family)
                # User-authored hypotheses are still preferred, unless all
                # observed arms are already saturated. Every third block remains
                # random, so deprioritized cells are not permanently excluded.
                informative=[x for x in eligible if not score_campaign(x,stats,state["blocks"])[1]]
                choices=informative or builtins(state["cells"]) or eligible
                campaign=choose_adaptive(choices,stats,state["blocks"],rng)
        if campaign:
            ident=campaign["id"]; label=campaign["label"]
            arms=[a for a in campaign["arms"] for _ in range(campaign["repeats"])]
            rng.shuffle(arms)
            state["blocks"][ident]=state["blocks"].get(ident,0)+1
        else:
            ident="random";label="Random pooled exploration"
            arms=shuffle_bag(state,rng,1 if strategy=="random" else min(2,len(state["cells"])))
        # Each matched comparison uses the same TTS voice; variation across blocks.
        speaker=rng.choice(("en-us","en-gb-x-rp"))
        state["queue"]=[dict(**a,hypothesis=ident,hypothesis_label=label,block=block,block_voice=speaker) for a in arms]
    return state["queue"].pop(0)
