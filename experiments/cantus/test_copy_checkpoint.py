"""Regression tests for persisted Cantus sessions (isolated scratch history)."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
import copytest as c

class CheckpointTests(TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.old=c.HISTORY
        c.HISTORY=Path(self.tmp.name)
        c.SESSIONS.clear()
        self.addCleanup(self.restore)

    def restore(self):
        c.HISTORY=self.old
        c.SESSIONS.clear()

    def config(self,n=2):
        return {"modes":["ssb"],"conditions":[{"channel":"clean","snr":None}],"per_cell":n}

    def submit(self,t,i,answer=""):
        return c.submit({"token":t,"index":i,"answer":answer,"plays":2,"completed":2,"elapsed_s":5})

    def test_pause_restart_partial_blind(self):
        t=c.create(self.config(4))
        self.assertEqual(c.history()[0]["answered"],0)
        self.assertNotIn("summary",c.history()[0])
        plan=c.read_record(t)["_trials"]
        a=c.current(t)
        self.assertEqual(a["index"],1)
        self.assertNotIn("_trials",a)
        b=self.submit(t,1,plan[0]["call"])
        self.assertEqual(b["index"],2)
        self.assertEqual(c.history()[0]["answered"],1)
        self.assertNotIn("summary",c.history()[0])
        c.SESSIONS.clear()
        self.assertEqual(c.read_record(t)["_trials"],plan)
        b2=c.current(t)
        self.assertEqual(b2["wav_base64"],b["wav_base64"])
        self.assertEqual(b2["index"],2)
        with self.assertRaises(ValueError): c.history_detail(t)
        z=c.route("/api/copy/finish",{"token":t})
        self.assertEqual((z["status"],z["answered"],z["total"]),("partial",1,4))
        self.assertEqual(z["summary"][0]["accuracy"],1)
        self.assertNotIn("_trials",z)
        self.assertNotIn("_audio",c.read_record(t))
        c.SESSIONS.clear()
        self.assertEqual(c.current(t),z)
        self.assertEqual(c.history_detail(t),z)

    def test_render_failure_and_complete(self):
        t=c.create(self.config())
        c.current(t)
        with patch.object(c,"synth",side_effect=RuntimeError("next clip failed")):
            with self.assertRaises(RuntimeError): self.submit(t,1)
        self.assertEqual(c.read_record(t)["answered"],1)
        c.SESSIONS.clear()
        self.assertEqual(c.current(t)["index"],2)
        z=self.submit(t,2)
        self.assertEqual((z["status"],z["answered"]),("complete",2))
        self.assertEqual(sum(r["n"] for r in z["summary"]),2)

    def test_revision_change(self):
        t=c.create(self.config()); c.current(t)
        c.SESSIONS.clear()
        with patch.object(c,"REVISION","new-dsp"), patch.object(c,"DSP_SIGNATURE","new-waveform"):
            self.assertFalse(c.history()[0]["resumable"])
            with self.assertRaises(ValueError): c.current(t)
            self.assertEqual(c.route("/api/copy/finish",{"token":t})["status"],"partial")

    def test_random_continuous_past_limit(self):
        cfg=dict(self.config(),strategy="random",modes=["ssb","f12_eq"])
        with patch.object(c,"synth",return_value=("UklGRg==",1.0)):
            t=c.create(cfg)
            x=c.current(t)
            for i in range(1,126):
                self.assertEqual(x["index"],i)
                self.assertIsNone(x["total"])
                self.assertNotIn("hypothesis",x)
                x=self.submit(t,i)
                if i==64:
                    c.SESSIONS.clear()
                    self.assertEqual(c.current(t),x)
            r=c.read_record(t)
            self.assertEqual(r["answered"],125)
            self.assertEqual(len({t["call"] for t in r["_trials"]}),126)
            for i in range(0,124,2):
                self.assertEqual({r["results"][i]["mode"],r["results"][i+1]["mode"]},{"ssb","f12_eq"})
            z=c.route("/api/copy/finish",{"token":t})
            self.assertEqual(z["answered"],125)
            self.assertIsNone(z["total"])
            self.assertEqual(z["status"],"complete")
            self.assertNotIn("_scheduler",z)

    def test_guided_queue_exploration_and_resume(self):
        campaign=Path(self.tmp.name)/"campaign.json"
        campaign.write_text(json.dumps([dict(id="test-rx",label="Test RX",blocks=4,repeats=1,arms=[
            dict(mode="f12_eq",channel="clean",snr=None,spelling="phonetic"),
            dict(mode="f12_eq_stream",channel="clean",snr=None,spelling="phonetic")])]))
        cfg=dict(self.config(),strategy="guided",modes=["f12_eq","f12_eq_stream"],voice="mixed")
        with patch.object(c,"CAMPAIGNS",campaign),patch.object(c,"synth",return_value=("UklGRg==",1.0)):
            t=c.create(cfg); x=c.current(t);self.assertIsNone(x["total"])
            for i in range(1,7):
                x=self.submit(t,i)
                if i==1:
                    c.SESSIONS.clear()
                    self.assertEqual(c.current(t),x)
            rs=c.read_record(t)["results"]
            for i in (0,2):
                pair=rs[i:i+2]
                self.assertEqual({r["mode"] for r in pair},{"f12_eq","f12_eq_stream"})
                self.assertEqual({r["hypothesis"] for r in pair},{"queue:test-rx"})
                self.assertEqual(len({r["voice"] for r in pair}),1)
            self.assertTrue(all(r["hypothesis"]=="random" for r in rs[4:6]))
            z=c.route("/api/copy/finish",{"token":t})
            h=z["hypothesis_summary"][0]
            self.assertEqual(h["total"],4)
            self.assertEqual(len(h["arms"]),2)
            self.assertEqual(sum(a["n"] for a in h["arms"]),4)

    def test_prior_autosave_compatible(self):
        # The scheduler change does not change the waveform functions.
        with patch.object(c,"DSP_SIGNATURE","aa7cb85da95e5a5e"):
            self.assertTrue(c.compatible({"revision":"740329093eb1711c"}))
            self.assertFalse(c.compatible({"revision":"unrelated"}))
        with patch.object(c,"DSP_SIGNATURE","another-waveform"):
            self.assertFalse(c.compatible({"revision":"740329093eb1711c"}))

    def test_consonant_cue_and_signature(self):
        cfg=dict(self.config(),modes=["f12_cue"],strategy="random")
        t=c.create(cfg)
        a=c.current(t)
        self.assertIsNone(a["total"])
        self.assertGreater(len(a["wav_base64"]),100)
        self.assertEqual(c.read_record(t)["cue_signature"],c.CUE_SIGNATURE)
        c.SESSIONS.clear()
        self.assertEqual(c.current(t),a)
        with patch.object(c,"CUE_SIGNATURE","future-cue"):
            self.assertFalse(c.history()[0]["resumable"])
            with self.assertRaises(ValueError):c.current(t)
        old={"revision":"4cac6ff09d2e0c39","dsp_signature":c.DSP_SIGNATURE}
        self.assertTrue(c.compatible(old))

    def test_legacy_completed(self):
        ident="20261227T060402Z-7a28edb8f08f"
        (c.HISTORY/(ident+".json")).write_text(json.dumps(dict(id=ident,done=True,finished_at="2026-12-27T06:04:02+00:00",revision="old",power="peak",voice="mixed",total=1,summary=[],results=[{}])))
        self.assertEqual(c.history_detail(ident)["total"],1)
        self.assertEqual(c.history()[0]["answered"],1)

if __name__=="__main__": main()
