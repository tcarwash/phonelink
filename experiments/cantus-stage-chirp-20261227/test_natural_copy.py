import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import copytest as c

class NaturalCopy(unittest.TestCase):
    def test_natural_session_keeps_sources_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            old=c.HISTORY;c.HISTORY=Path(tmp);c.SESSIONS.clear()
            try:
                with patch.object(c.natural_tts,"choices",return_value=["kitten-mixed","kitten:Bella","kitten:Leo"]),patch.object(c.natural_tts,"signature",return_value="sample"),patch.object(c,"synth_natural",return_value=("UklGRg==",1.0)):
                    cfg=dict(modes=["ssb","f12_eq"],conditions=[dict(channel="clean",snr=None)],strategy="guided",voice="kitten-mixed")
                    token=c.create(cfg);x=c.current(token)
                    self.assertNotIn("voice",x)
                    self.assertEqual(c.read_record(token)["tts_signature"],"sample")
                    first=c.read_record(token)["_trials"][0]
                    c.submit(dict(token=token,index=1,answer="",plays=1,completed=1,elapsed_s=1))
                    c.SESSIONS.clear()
                    c.current(token)
                    second=c.read_record(token)["_trials"][1]
                    self.assertTrue(first["voice"].startswith("kitten:"))
                    if first["block"]==second["block"]:self.assertEqual(first["voice"],second["voice"])
                    self.assertTrue(c.history()[0]["resumable"])
                    with patch.object(c.natural_tts,"signature",return_value="changed"):
                        self.assertFalse(c.history()[0]["resumable"])
            finally:
                c.HISTORY=old;c.SESSIONS.clear()

if __name__=="__main__":unittest.main()
