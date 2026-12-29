import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from ab import FS,extract,band,rms,metrics
from tx_design import TX_MODES,render
import copytest as c
class TxDesign(unittest.TestCase):
    def test_variants_lengths_finite_and_mask(self):
        t=np.arange(2*FS)/FS
        env=np.maximum(0,np.sin(2*np.pi*.9*t))**2
        x=env*(np.sin(2*np.pi*150*t)+.5*np.sin(2*np.pi*600*t)+.3*np.sin(2*np.pi*1500*t))
        f=extract(x)
        for mode in TX_MODES:
            a,_=render(x,mode,f);z=band(a)
            self.assertEqual(len(z),len(x));self.assertTrue(np.isfinite(z).all())
            self.assertGreater(rms(z),1e-6);self.assertLess(metrics(z)["obw99_hz"],2400)
            self.assertEqual(len(render(np.zeros_like(x),mode,extract(np.zeros_like(x)))[0]),len(x))
    def test_tx_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            old=c.HISTORY;c.HISTORY=Path(td);c.SESSIONS.clear()
            try:
                with patch.object(c,"synth",return_value=("UklGRg==",1.0)):
                    t=c.create(dict(modes=["f12_pitch"],conditions=[dict(channel="awgn",snr=0)],strategy="guided",voice="en-us"))
                    v=c.current(t);r=c.read_record(t)
                    self.assertEqual(r["tx_signature"],c.TX_SIGNATURE)
                    self.assertIsNone(r["cancel_signature"])
                    c.SESSIONS.clear();self.assertEqual(c.current(t),v)
                    with patch.object(c,"TX_SIGNATURE","future"):self.assertFalse(c.history()[0]["resumable"])
            finally:c.HISTORY=old;c.SESSIONS.clear()
if __name__=="__main__":unittest.main()
