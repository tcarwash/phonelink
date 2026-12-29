import unittest, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from ab import FS,BW,band
from copy_channel import apply_iq,QRM_CHANNELS
from rfsim import apply_iq as original
import copytest as c
class QRM(unittest.TestCase):
    def test_old_awgn_identical(self):
        x=np.exp(2j*np.pi*1100*np.arange(FS)/FS)
        k=dict(snr_db=0,noise_bw_hz=BW,signal_power=1.,seed=949)
        np.testing.assert_array_equal(apply_iq(x,FS,"awgn",**k),original(x,FS,"awgn",**k))
    def test_power_reproducibility_and_tonal_fraction(self):
        x=np.zeros(FS*5,dtype=complex);k=dict(snr_db=0,noise_bw_hz=BW,signal_power=1.,seed=311)
        for ch in QRM_CHANNELS:
            y=apply_iq(x,FS,ch,**k)
            np.testing.assert_array_equal(y,apply_iq(x,FS,ch,**k))
            p=np.mean(abs(band(y))**2)
            print(ch,"measured in-band interference power",p)
            self.assertGreater(p,.83);self.assertLess(p,1.15)
            a=abs(np.fft.fft(y*np.hanning(len(y))))**2
            # Total in-band bins around the strongest 3 distinct peaks should
            # expose a substantial tonal component unlike white noise.
            f=np.fft.fftfreq(len(y),1/FS);a[(f<300)|(f>2700)]=0.
            total=a.sum();peak=0.
            for _ in range(1 if ch=="qrm1" else 3):
                ix=int(np.argmax(a));lo=max(0,ix-5);hi=min(len(a),ix+6)
                peak+=a[lo:hi].sum();a[lo:hi]=0.
            self.assertGreater(peak/total,.60);self.assertLess(peak/total,.80)
    def test_persistence(self):
        with tempfile.TemporaryDirectory() as t:
            old=c.HISTORY;c.HISTORY=Path(t);c.SESSIONS.clear()
            try:
                with patch.object(c,"synth",return_value=("UklGRg==",1.0)):
                    token=c.create(dict(modes=["f12_eq"],conditions=[dict(channel="qrm1",snr=0)],voice="en-us",strategy="guided"))
                    x=c.current(token);self.assertEqual(c.read_record(token)["qrm_signature"],c.QRM_SIGNATURE)
                    c.SESSIONS.clear();self.assertEqual(c.current(token),x)
                    with patch.object(c,"QRM_SIGNATURE","future"):self.assertFalse(c.history()[0]["resumable"])
            finally:c.HISTORY=old;c.SESSIONS.clear()
if __name__=="__main__":unittest.main()
