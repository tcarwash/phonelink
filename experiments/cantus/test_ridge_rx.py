import unittest
import numpy as np
from ridge_rx import denoise
from ab import FS
import copytest as c
from pathlib import Path
import tempfile
from unittest.mock import patch

class Ridge(unittest.TestCase):
    def test_clean_and_noisy_ridges(self):
        rng=np.random.default_rng(903)
        t=np.arange(FS)/FS
        x=.6*np.cos(2*np.pi*(490*t+90*t*t))+.6*np.cos(2*np.pi*(1300*t+230*t*t))
        # Synthetic stationary AWGN passed through the same receive filter.
        from ab import band
        n=band(rng.normal(size=len(x))+1j*rng.normal(size=len(x))).real
        noisy=x+2*n
        y=denoise(noisy)
        self.assertEqual(len(y),len(x))
        self.assertTrue(np.isfinite(y).all())
        self.assertLess(np.mean((x-y)**2),np.mean((x-noisy)**2))
        self.assertLess(np.mean((x-denoise(x))**2),.03*np.mean(x*x))
        self.assertEqual(len(denoise(x[:137])),137)
    def test_ridge_checkpoint_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            old=c.HISTORY;c.HISTORY=Path(td);c.SESSIONS.clear()
            try:
                with patch.object(c,"synth_ridge",return_value=("UklGRg==",1.0)):
                    t=c.create(dict(modes=["f12_cue_ridge"],conditions=[dict(channel="awgn",snr=0)],strategy="guided",voice="en-us"))
                    x=c.current(t)
                    self.assertEqual(c.read_record(t)["ridge_signature"],c.RIDGE_SIGNATURE)
                    self.assertEqual(c.read_record(t)["cue_signature"],c.CUE_SIGNATURE)
                    self.assertTrue(c.history()[0]["resumable"])
                    c.SESSIONS.clear();self.assertEqual(c.current(t),x)
                    with patch.object(c,"RIDGE_SIGNATURE","future"):self.assertFalse(c.history()[0]["resumable"])
            finally:c.HISTORY=old;c.SESSIONS.clear()
if __name__=="__main__":unittest.main()
