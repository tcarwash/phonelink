"""Training and text-to-speech listening endpoints; all data local."""
from __future__ import annotations
from io import BytesIO
import json
import re
import shutil
import threading
import time
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError
import wave

import numpy as np
import pytest
from phonelink.lab import LabService, LabError, PUBLIC_ID, PUBLIC_PATH
from phonelink.workbench import WorkbenchStore, make_server


def wav_tone(rate=16000,sec=4):
    t=np.arange(int(rate*sec))/rate
    # Variation in fundamental and formants to produce enough LPC centroids.
    x=(.13*np.sin(2*np.pi*(145*t + 10*t*t))+
        .045*np.sin(2*np.pi*930*t)+.025*np.sin(2*np.pi*1700*t))
    b=BytesIO()
    with wave.open(b,"wb") as output:
        output.setnchannels(1);output.setframerate(rate);output.setsampwidth(2)
        output.writeframes(np.asarray(np.clip(x,-1,1)*32767,dtype="<i2").tobytes())
    return b.getvalue()


def test_public_model_included_and_labeled(tmp_path):
    assert PUBLIC_PATH.exists(), "Train the open base before running this test"
    s=LabService(WorkbenchStore(tmp_path))
    items=s.models()
    base=next(m for m in items if m["id"]==PUBLIC_ID)
    assert base["scope"]=="public"
    assert base["voice_clone"] is False
    assert base["tts_model"] is False
    assert base["train_clips"]==48
    assert base["validation_clips"]==12
    assert base["validation"]["lpc_reflection_mse"]>0
    codebook=s.codebook(PUBLIC_ID)
    assert len(codebook.centers)==64


def test_mixed_public_model_and_unseen_speaker_validation(tmp_path):
    service=LabService(WorkbenchStore(tmp_path))
    mixed=next(x for x in service.models() if x["id"]=="mixed-lpc64-public")
    assert mixed["voice_clone"] is False and mixed["tts_model"] is False
    assert mixed["validation_heldout_speaker_count"]==1
    assert mixed["validation_new_speaker"]["non_silent_frames"]>0
    assert mixed["comparison"]["mixed_on_vctk_unseen_speaker"]["lpc_reflection_mse"] < (
        mixed["comparison"]["ljspeech_only_on_vctk_unseen_speaker"]["lpc_reflection_mse"]
    )
    assert any(x["license"]=="CC BY 4.0" for x in mixed["sources"])
    assert service.codebook(mixed["id"]).centers.shape==(64,10)


def test_private_speaker_training_and_distinct_validation(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg")
    store=WorkbenchStore(tmp_path/"datasets")
    lab=LabService(store)
    session=store.new_session("AG7SU", True)
    sid=session["id"]
    with pytest.raises(LabError,match="Record"):
        lab.start_training(sid)
    one=store.add_recording(sid,"core-enrollment-01",wav_tone(sec=4))
    two=store.add_recording(sid,"refine-02",wav_tone(sec=4))
    # Insert order, not random ID sort, defines the held-out last take.
    assert [x["id"] for x in store.session(sid)["recordings"]] == [one["id"],two["id"]]
    job=lab.start_training(sid,size=16)
    assert re.fullmatch("[0-9a-f]{32}",job["id"])
    deadline=time.monotonic()+30
    while time.monotonic()<deadline:
        job=lab.job(job["id"])
        if job["status"] in ("complete","error"):
            break
        time.sleep(.1)
    assert job["status"]=="complete",job
    result=job["result"]
    assert result["voice_clone"] is False and result["tts_model"] is False
    assert result["validation_clips"]==1
    assert result["source_recording_ids"] == [one["id"]]
    assert result["heldout_recording_ids"] == [two["id"]]
    assert result["validation"]["lpc_reflection_mse"] is not None
    model_id=result["id"]
    assert lab.codebook(model_id).centers.shape==(16,10)
    assert (store.base/"lab/models"/model_id/"meta.json").is_file()
    assert any(m["id"]==model_id for m in lab.models())
    with pytest.raises(LabError):
        lab.start_training(sid,size=70)
    assert "lab" not in str(PUBLIC_PATH)
    assert not (store.base/"metadata.sqlite3").read_bytes()==b""


def test_tts_A_B_presets_and_bitrates(tmp_path):
    s=LabService(WorkbenchStore(tmp_path/"dataset"))
    for rate in (450,900,1200):
        a=s.tts("CQ from this station, uh, five nine.","en-us",PUBLIC_ID,rate)
        assert a["bitrate_bps"]==rate
        assert a["source_duration_s"]>0
        assert a["acoustic_source_bytes"]>0
        assert "personal voice" in a["warning"] or "speaker's voice" in a["warning"]
        original=s.preview_file(a["preview_id"],"source.wav")
        decoded=s.preview_file(a["preview_id"],"decoded.wav")
        with wave.open(str(original),"rb") as w:
            assert w.getframerate()>8000 and w.getnframes()>3000
        with wave.open(str(decoded),"rb") as w:
            assert w.getframerate()==8000 and w.getnframes()>1000
    with pytest.raises(LabError):
        s.tts("x"*241,"en-us",PUBLIC_ID,900)
    with pytest.raises(LabError):
        s.tts("Hello","en-gb",PUBLIC_ID,900)
    with pytest.raises(LabError):
        s.tts("Hello","en-us","../../etc/passwd",900)
    with pytest.raises(LabError):
        s.preview_file("../../", "source.wav")


@pytest.mark.skipif(not shutil.which("ffmpeg"),reason="ffmpeg")
def test_audition_saved_recording_from_base(tmp_path):
    store=WorkbenchStore(tmp_path)
    sid=store.new_session("AG7SU",True)["id"]
    rec=store.add_recording(sid,"refine-01",wav_tone(sec=2))
    s=LabService(store)
    result=s.audition_recording(rec["id"],PUBLIC_ID,900)
    assert result["reference_url"].endswith("/audio?variant=8k")
    assert s.preview_file(result["decoded_url"].split("/")[4],"decoded.wav").is_file()


@pytest.fixture
def laboratory_http(tmp_path):
    server=make_server("127.0.0.1",0,tmp_path/"recordings")
    t=threading.Thread(target=server.serve_forever,daemon=True)
    t.start()
    base=f"http://127.0.0.1:{server.server_port}"
    def request(path,payload=None,method=None,origin=None):
        headers={}
        if isinstance(payload,dict):
            payload=json.dumps(payload).encode()
            headers["Content-Type"]="application/json"
        if origin:headers["Origin"]=origin
        req=Request(base+path,data=payload,headers=headers,method=method or
                    ("POST" if payload is not None else "GET"))
        try:
            with urlopen(req,timeout=30) as r:
                body=r.read()
                return r.status,(json.loads(body) if r.headers.get_content_type()=="application/json" else body)
        except HTTPError as e:
            return e.code,json.loads(e.read())
    try: yield request
    finally:
        server.shutdown();server.server_close()
        t.join(timeout=3)


def test_http_list_and_generate_tts(laboratory_http):
    request=laboratory_http
    status,items=request("/api/lab/models")
    assert status==200
    assert any(x["id"]==PUBLIC_ID for x in items)
    status,result=request("/api/lab/tts",{
        "text":"This is a generated voice test.","voice":"en-us",
        "model_id":PUBLIC_ID,"bitrate":450
    })
    assert status==201,result
    status,source=request(result["reference_url"])
    assert status==200 and source[:4]==b"RIFF"
    status,coded=request(result["decoded_url"])
    assert status==200 and coded[:4]==b"RIFF"
    status,err=request("/api/lab/tts",{"text":"a"*500,"voice":"en-us","model_id":PUBLIC_ID,"bitrate":900})
    assert status==400 and "240" in err["error"]
    status,err=request("/api/lab/tts",{
        "text":"x","voice":"en-us","model_id":PUBLIC_ID,"bitrate":900
    },origin="http://untrusted.example")
    assert status==403


def test_new_workbench_web_panels_visible_in_html(laboratory_http):
    status,html=laboratory_http("/")
    assert status==200
    for control in (b"recordTab",b"trainTab",b"ttsTab",b"modelSelect",
                    b"ttsModelSelect",b"generateTts",b"startTraining"):
        assert control in html
