import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from ab import FS
from qrm_rx import cancel,HISTORY
import copytest as c

class CarrierCancellation(unittest.TestCase):
    def test_no_oracle_coherent_rejection(self):
        t=np.arange(FS*3)/FS
        x=.2*np.cos(2*np.pi*(480*t+75*t*t))
        n=.5*np.cos(2*np.pi*1114.16*t+.4)+.35*np.cos(2*np.pi*2012.83*t+1)
        y,trace=cancel(x+n,trace=True)
        self.assertEqual(len(y),len(x))
        np.testing.assert_array_equal(y[:HISTORY],(x+n)[:HISTORY])
        sel=slice(FS,None)
        self.assertLess(np.mean((y-x)[sel]**2),np.mean(n[sel]**2)/31.6)
        self.assertEqual(len(trace[-1]),2)
    def test_noise_and_chirp_not_cancelled(self):
        t=np.arange(FS*3)/FS
        x=np.cos(2*np.pi*(480*t+75*t*t))
        for raw in (x,np.random.default_rng(843).normal(size=len(x))):
            np.testing.assert_array_equal(cancel(raw),raw)
    def test_cancel_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            old=c.HISTORY;c.HISTORY=Path(td);c.SESSIONS.clear()
            try:
                with patch.object(c,"synth_cancel",return_value=("UklGRg==",1.0)):
                    t=c.create(dict(modes=["f12_cue_cancel"],conditions=[dict(channel="qrm3",snr=0)],strategy="guided",voice="en-us"))
                    v=c.current(t);r=c.read_record(t)
                    for field,sig in (("cancel_signature",c.CANCEL_SIGNATURE),("cue_signature",c.CUE_SIGNATURE),("ridge_signature",c.RIDGE_SIGNATURE),("qrm_signature",c.QRM_SIGNATURE)):
                        self.assertEqual(r[field],sig)
                    c.SESSIONS.clear();self.assertEqual(c.current(t),v)
                    with patch.object(c,"CANCEL_SIGNATURE","future"):self.assertFalse(c.history()[0]["resumable"])
            finally:c.HISTORY=old;c.SESSIONS.clear()
if __name__=="__main__":unittest.main()
