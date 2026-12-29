"""Regression checks for the Cantus waveform and evaluation primitives."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import ab
import score

class CantusTest(unittest.TestCase):
    def test_one_oscillator_constant_envelope(self):
        n=ab.FS
        t=np.arange(0,n,ab.HOP)+ab.HOP//2
        f=np.tile([500,1400,2300],(len(t),1))
        e=np.ones(len(t))
        feats=t,f,e,e.astype(bool),np.zeros(len(t),bool),np.zeros(len(t),int)
        for mode in ("f2_const","f12_mux","f2_chirp"):
            z,_=ab.build(np.zeros(n),mode,feats)
            np.testing.assert_allclose(abs(z),1,atol=1e-12)
        delta=np.angle(z[1:]*z[:-1].conj())*ab.FS/(2*np.pi)
        np.testing.assert_allclose(delta,1400,atol=1e-7)

    def test_filtered_iq_is_one_sided(self):
        n=ab.FS
        pos=ab.osc(np.full(n,1500))
        neg=pos.conj()
        self.assertGreater(ab.rms(ab.band(pos)),.99)
        self.assertLess(ab.rms(ab.band(neg)[1000:-1000]),1e-3)

    def test_chirp_demodulation(self):
        n=4*ab.HOP
        t=np.arange(0,n,ab.HOP)+ab.HOP//2
        f=np.tile([500,1400,2300],(len(t),1))
        e=np.ones(len(t))
        z,symbols=ab.build(np.zeros(n),"f2_chirp",(t,f,e,e.astype(bool),e.astype(bool),np.arange(4)))
        r=ab.decode_chirps(ab.band(z),symbols)
        self.assertEqual(r["events"],4)
        self.assertEqual(r["bit_errors"],0)
        self.assertEqual(r["symbol_errors"],0)

    def test_formant_features_finite(self):
        x=ab.osc(np.full(ab.FS,1300)).real
        t,f,e,a,fr,c=ab.extract(x)
        self.assertEqual(f.shape,(len(t),3))
        self.assertTrue(np.isfinite(f).all())
        self.assertTrue(np.all((e>=0)&(e<=1)))

    def test_wer_insertions_not_clipped(self):
        s=score.score_text("hello","hello wrong words")
        self.assertEqual(s["word_errors"],2)
        self.assertEqual(s["ref_words"],1)
        self.assertTrue(score.score_text("hello","")["blank"])

if __name__=="__main__":
    unittest.main()
