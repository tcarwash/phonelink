import json,random,tempfile,unittest
from pathlib import Path
import copy_schedule as s

def cell(mode,ch="awgn",snr=5):
    return dict(mode=mode,channel=ch,snr=snr,spelling="phonetic")
def row(c,err=5,correct=False):
    return dict(**c,ref_chars=5,char_errors=err,correct=correct)
class Adapt(unittest.TestCase):
    def test_power_blind_and_revision_isolation(self):
        a=cell("ssb")
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            for name,pwr,rev in (("a","peak","ok"),("b","mean","ok"),("c","peak","stale")):
                (p/(name+".json")).write_text(json.dumps(dict(power=pwr,rev=rev,results=[row(a)],_trials=[row(a)]*100)))
            self.assertEqual(s.listening_stats(p,"peak",lambda d:d["rev"]=="ok")[s.key(a)],[1,0,5,5])
    def test_floor_yields_to_unsampled_and_explores(self):
        a,b,c,d=map(cell,("f12_eq","ssb","f12_eq_stream","f12_80_stream"))
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);q=p/"queue.json"
            q.write_text(json.dumps([dict(id="floor",label="floor",arms=[a,b],blocks=10),
                                     dict(id="threshold",label="threshold",arms=[c,d],blocks=10)]))
            (p/"history.json").write_text(json.dumps(dict(power="peak",results=[row(a),row(b)]*4)))
            state=s.make([s.key(x) for x in (a,b,c,d)],"guided");rng=random.Random(1)
            arms=[s.next_arm(state,rng,"peak",q,p) for _ in range(6)]
            self.assertTrue(all(x["hypothesis"]=="queue:threshold" for x in arms[:4]))
            self.assertTrue(all(x["hypothesis"]=="random" for x in arms[4:]))
    def test_pending_block_stays_intact(self):
        a,b=map(cell,("f12_eq","ssb"))
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);q=p/"q.json";q.write_text(json.dumps([dict(id="pair",label="pair",arms=[a,b])]))
            state=s.make([s.key(a),s.key(b)],"guided");rng=random.Random(2)
            first=s.next_arm(state,rng,"peak",q,p)
            q.write_text("[]")
            second=s.next_arm(state,rng,"peak",q,p)
            self.assertEqual(first["block"],second["block"])
            self.assertEqual(first["hypothesis"],second["hypothesis"])
            self.assertNotEqual(first["mode"],second["mode"])
if __name__=="__main__":unittest.main()
