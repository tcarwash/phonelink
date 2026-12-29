import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from ab import FS,extract,band,build,rms
from coded_texture import N,CODEBOOK,LOOK,candidates,detect_from_candidates
from coded_event import EVENT_MODE,CueRx,batch_evidence,neural_cue_frames,components
import copytest as c
class CodedTexture(unittest.TestCase):
    def test_unknown_burst_timing_and_offset(self):
        y=np.zeros(FS*2,complex);start=7311;label=3
        y[start:start+N]=CODEBOOK[label]*np.exp(2j*np.pi*15*np.arange(N)/FS)
        z=band(band(y)).real+.015*np.random.default_rng(592).standard_normal(len(y))
        a=detect_from_candidates(candidates(batch_evidence(z)),.5)
        self.assertTrue(any(d["label"]==label and abs(d["start"]-start)<=2 for d in a))
        rx=CueRx(.5);r=[]
        for i in range(0,len(z),157):r.extend(rx.push(z[i:i+157]))
        self.assertEqual([(v["start"],v["label"]) for v in a],[(v["start"],v["label"]) for v in r])
        delay=1600;q=neural_cue_frames(r,len(z),delay=delay)
        self.assertGreater(q[:,4].sum(),0)
        first=np.flatnonzero(q[:,4])[0]*160
        self.assertGreaterEqual(first+delay,min(d["available_at"] for d in r))
        self.assertTrue(np.all(neural_cue_frames([],len(z))==0))
    def test_event_power_budget(self):
        t=np.arange(FS*2)/FS;rng=np.random.default_rng(55)
        x=np.sin(2*np.pi*150*t)*(.5+.5*np.sin(5*t));x[7000:12000]=rng.normal(size=5000)*.6
        f=extract(x);a,b,k,events=components(x,EVENT_MODE,f)
        C=band(a);base=band(build(x,"f12_eq",f)[0]);base/=max(abs(base))
        np.testing.assert_allclose(C,base,atol=1e-9)
        self.assertTrue(np.isfinite(a+b+k).all())
        self.assertLessEqual(20*np.log10(max(abs(band(a+b+k)))),.50001)
        self.assertGreater(len(events),0)
    def test_code_signature(self):
        with tempfile.TemporaryDirectory() as td:
            old=c.HISTORY;c.HISTORY=Path(td);c.SESSIONS.clear()
            try:
                with patch.object(c,"synth",return_value=("UklGRg==",1.0)):
                    t=c.create(dict(modes=[EVENT_MODE],conditions=[dict(channel="awgn",snr=0)],voice="en-us"))
                    v=c.current(t);self.assertEqual(c.read_record(t)["code_signature"],c.CODE_SIGNATURE)
                    c.SESSIONS.clear();self.assertEqual(c.current(t),v)
                    with patch.object(c,"CODE_SIGNATURE","future"):self.assertFalse(c.history()[0]["resumable"])
            finally:c.HISTORY=old;c.SESSIONS.clear()
if __name__=="__main__":unittest.main()
