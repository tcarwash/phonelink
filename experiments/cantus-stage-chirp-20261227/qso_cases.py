"""Synthetic, public QSO test fixtures; no recordings from real QSOs.

Callsigns are simulated exchanges, not claims about any licensee or contact.
AG7SU is the experiment owner's callsign. Other strings are test identifiers.
"""
from phonelink.callsign_tts import ITU, DIGITS

def spell(call):
    return " ".join(DIGITS[int(c)] if c.isdigit() else ITU[ord(c)-65] for c in call)
def digits(n):
    return " ".join(DIGITS[int(c)] for c in n)

RAW = [
    ("qso01","en-us","exchange",{"call":"AG7SU","report":"57","country":"UNITED STATES"},""),
    ("qso02","en-gb-x-rp","exchange",{"call":"G4CKT","report":"59","serial":"042"},""),
    ("qso03","en-us","exchange",{"call":"DL1FN","report":"55","country":"GERMANY"},""),
    ("qso04","en-gb-x-rp","exchange",{"call":"VK3MR","report":"59","serial":"106"},""),
    ("qso05","en-us","conversation",{"call":"K7NET","report":"57","country":"UNITED STATES"},"The weather is cold here, and I'm running twenty watts into a wire. How is the signal holding up?"),
    ("qso06","en-gb-x-rp","conversation",{"call":"VE7LP","report":"44","country":"CANADA"},"Thanks for coming back. The band was noisy earlier, but it sounds much better now."),
    ("qso07","en-us","conversation",{"call":"ZL2XS","report":"56","country":"NEW ZEALAND"},"I'm out near the coast today. I can hear you clearly when the fading lets up."),
    ("qso08","en-gb-x-rp","conversation",{"call":"KI7TR","report":"59","section":"EASTERN WASHINGTON","serial":"203"},"I'm just using a portable antenna. I hope to catch you again tomorrow."),
]
CASES={}
for ident,voice,kind,fields,conversation in RAW:
    speech=f"This is {spell(fields['call'])}. Your report is {digits(fields['report'])}."
    cw=f"CALL {fields['call']} RPT {fields['report']}"
    for k in ("serial","country","section"):
        if k not in fields: continue
        value=fields[k]
        speech+=f" {k.capitalize()} {digits(value) if k=='serial' else value.title()}."
        cw+=f" {k.upper()} {value}"
    if conversation:
        speech+=" "+conversation
        cw+=" "+conversation.upper().replace("'","").replace(".","").replace(",","").replace("?","")
    CASES[ident]=dict(clip=ident,voice=voice,kind=kind,fields=fields,conversation=conversation,speech=speech,cw=cw)
QSO_MODES={"f12_eq_stream":"F1/F2 equal power · streaming RX","f12_80_stream":"F1/F2 20/80 power · streaming RX","cw20":"CW · 20 WPM matched detector"}
