import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import copytest as c
class Speechlike(unittest.TestCase):
    def test_optional_ratings_and_resume(self):
        with tempfile.TemporaryDirectory() as td:
            old=c.HISTORY;c.HISTORY=Path(td);c.SESSIONS.clear()
            try:
                with patch.object(c,"synth",return_value=("UklGRg==",1.0)):
                    t=c.create(dict(modes=["ssb"],conditions=[dict(channel="clean",snr=None)],voice="en-us",per_cell=2))
                    c.current(t)
                    trial=c.read_record(t)["_trials"][0]
                    cfg=dict(token=t,index=1,answer=trial["call"],plays=1,completed=1,elapsed_s=3)
                    with self.assertRaises(ValueError):c.submit(dict(cfg,speechlike=4))
                    self.assertEqual(c.read_record(t)["answered"],0)
                    c.submit(dict(cfg,speechlike=3))
                    c.SESSIONS.clear();c.current(t)
                    self.assertEqual(c.read_record(t)["results"][0]["speechlike"],3)
                    z=c.submit(dict(cfg,index=2,answer=""))
                    self.assertNotIn("speechlike",z["results"][1])
                    self.assertEqual(z["summary"][0]["speechlike_n"],1)
                    self.assertEqual(z["summary"][0]["speechlike_count"],1)
                    self.assertEqual(z["summary"][0]["speechlike_counts"],[0,0,1])
                    self.assertEqual(z["summary"][0]["correct"],1)
            finally:c.HISTORY=old;c.SESSIONS.clear()
if __name__=="__main__":unittest.main()
