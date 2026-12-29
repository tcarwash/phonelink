import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from ab import FS,extract,band,build,rms
from layer_tx import LAYER_MODES,components
import copytest as c
class Layers(unittest.TestCase):
    def test_base_preserved_and_overlay_budget(self):
        t=np.arange(2*FS)/FS
        env=np.maximum(0,np.sin(2*np.pi*.9*t))**2
        x=env*(np.sin(2*np.pi*150*t)+.5*np.sin(2*np.pi*600*t)+.3*np.sin(2*np.pi*1500*t))
        f=extract(x);rf=band(build(x,"f12_eq",f)[0]);rf/=max(abs(rf))
        for m in LAYER_MODES:
            a,b=components(x,m,f)
            C,T=band(a),band(b)
            np.testing.assert_allclose(C,rf,atol=1e-9)
            self.assertGreater(rms(T),1e-7)
            self.assertTrue(np.isfinite(C+T).all())
            if m=="f12_layer_peak":
                self.assertLessEqual(20*np.log10(max(abs(C+T))),.500001)
            else:
                fraction=rms(T)**2/(rms(C)**2+rms(T)**2)
                self.assertAlmostEqual(fraction,.10 if m=="f12_layer10" else .25,places=7)
        silent=np.zeros_like(x);a,b=components(silent,"f12_layer_peak",extract(silent))
        np.testing.assert_array_equal(a+b,silent)
    def test_layer_signature(self):
        with tempfile.TemporaryDirectory() as td:
            old=c.HISTORY;c.HISTORY=Path(td);c.SESSIONS.clear()
            try:
                with patch.object(c,"synth",return_value=("UklGRg==",1.0)):
                    token=c.create(dict(modes=["f12_layer_peak"],conditions=[dict(channel="awgn",snr=0)],voice="en-us",strategy="guided"))
                    x=c.current(token);r=c.read_record(token)
                    self.assertEqual(r["layer_signature"],c.LAYER_SIGNATURE)
                    self.assertIsNone(r["cancel_signature"])
                    c.SESSIONS.clear();self.assertEqual(c.current(token),x)
                    with patch.object(c,"LAYER_SIGNATURE","future"):self.assertFalse(c.history()[0]["resumable"])
            finally:c.HISTORY=old;c.SESSIONS.clear()
if __name__=="__main__":unittest.main()
