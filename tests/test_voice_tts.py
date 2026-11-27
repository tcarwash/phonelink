"""Review-gated speaker-conditioned TTS training, distinct from LPC compression."""
import io,json,shutil,threading,time,wave
from pathlib import Path
import pytest

from phonelink.workbench import WorkbenchStore,make_server
from phonelink.voice_tts import (
    VoiceTTSService,TTSLabError,split_fixed,valid_text,
)


def wav_silence(seconds=8):
    b=io.BytesIO()
    with wave.open(b,"wb") as f:
        f.setframerate(16000);f.setnchannels(1);f.setsampwidth(2)
        f.writeframes(b"\0\0"*int(seconds*16000))
    return b.getvalue()


def wait(service,job):
    for _ in range(150):
        x=service.job(job["id"])
        if x["status"] in ("complete","error"):return x
        time.sleep(.05)
    raise AssertionError("voice TTS job timed out")


def test_split_and_text_guard():
    assert len(split_fixed(20))==3
    assert split_fixed(0)==[]
    assert valid_text(" hello  ")=="hello"
    for val in ("", " "*7, "x"*261):
        with pytest.raises(TTSLabError):valid_text(val)


@pytest.mark.skipif(not shutil.which("ffmpeg"),reason="needs FFmpeg")
def test_dataset_prepare_review_holdout_and_export(tmp_path,monkeypatch):
    import phonelink.voice_tts as mod
    # Explicitly test *no-ASR* recovery: unknown exact transcript stays blank.
    monkeypatch.setattr(mod,"ASR_PY",tmp_path/"not-installed")
    monkeypatch.setattr(mod,"F5_PY",tmp_path/"no-f5-python")
    store=WorkbenchStore(tmp_path/"private")
    service=VoiceTTSService(store)
    session=store.new_session("AG7SU",True)
    sid=session["id"]
    with pytest.raises(TTSLabError,match="Keep"):
        service.prepare(sid)
    kept=[]
    for i in range(10):
        kept.append(store.add_recording(
            sid,"radio-phrases-01",wav_silence(8),f"take {i}"))
    first=wait(service,service.prepare(sid))
    assert first["status"]=="complete",first
    items=service.manifest(sid)["clips"]
    assert len(items)==10
    assert all(x["transcript"]=="" and not x["reviewed"] for x in items)
    assert len([x for x in items if x["split"]=="validation"])==2
    assert all(x["duration_seconds"]>=7.8 for x in items)
    assert not service.status(sid)["checkpoint"]
    with pytest.raises(TTSLabError,match="Review"):
        service.export_f5(sid)
    for item in items:
        assert service.clip_path(sid,item["id"]).is_file()
        service.review(sid,item["id"],"This is a verified example.",
                       True,item["split"])
    status=service.status(sid)
    assert status["reviewed"]==10 and status["unreviewed"]==0
    exp=service.export_f5(sid)
    assert exp["train_count"]==8 and exp["validation_count"]==2
    assert exp["train_seconds"]>=60
    assert (service.folder(sid)/"train_metadata.csv").is_file()
    assert "audio_file|text" in (service.folder(sid)/"train_metadata.csv").read_text()
    with pytest.raises(TTSLabError,match="not installed"):
        service.finetune(sid,1)
    with pytest.raises(TTSLabError):
        service.review(sid,items[0]["id"],"",True,"train")
    with pytest.raises(TTSLabError):
        service.review(sid,items[0]["id"],"text",True,"evil")
    with pytest.raises(TTSLabError):
        service.clip_path(sid,"../etc/passwd")
    service.review(sid,items[0]["id"],"This is a verified example.",True,"validation")
    with pytest.raises(TTSLabError,match="At least eight"):
        service.validate_training(sid)
    # Restore and prove the exported dataset stays usable.
    service.review(sid,items[0]["id"],"This is a verified example.",True,"train")
    assert service.export_f5(sid)["train_count"]==8


def test_no_voice_weights_without_user_review(tmp_path):
    store=WorkbenchStore(tmp_path/"private")
    service=VoiceTTSService(store)
    sid=store.new_session("AG7SU",True)["id"]
    assert not service.status(sid)["has_dataset"]
    with pytest.raises(TTSLabError):
        service.speak(sid,"Hello world",False)
    with pytest.raises(TTSLabError):
        service.review(sid,"f"*32,"x",True,"train")


def test_http_routes_and_same_origin(tmp_path):
    from urllib.request import Request,urlopen
    from urllib.error import HTTPError
    server=make_server("127.0.0.1",0,tmp_path/"private")
    th=threading.Thread(target=server.serve_forever,daemon=True)
    th.start()
    try:
        sid=server.store.new_session("AG7SU",True)["id"]
        base=f"http://127.0.0.1:{server.server_port}"
        with urlopen(base+f"/api/voice-tts/session/{sid}") as r:
            x=json.load(r)
        assert x["callsign"]=="AG7SU" and not x["has_dataset"]
        for req_path in ("/", "/assets/app.js"):
            with urlopen(base+req_path) as r:
                raw=r.read()
            assert b"voiceTab" in raw
        bad=Request(base+f"/api/voice-tts/session/{sid}/prepare",
                    method="POST",data=b"{}",headers={
                        "Content-Type":"application/json",
                        "Origin":"http://malicious.example"
                    })
        with pytest.raises(HTTPError) as exc:urlopen(bad)
        assert exc.value.code==403
    finally:
        server.shutdown();server.server_close()
        th.join(timeout=5)


@pytest.mark.skipif(not shutil.which("ffmpeg"),reason="needs FFmpeg")
def test_http_prepared_tts_clip_and_review(tmp_path,monkeypatch):
    import phonelink.voice_tts as mod
    from urllib.request import Request,urlopen
    from urllib.error import HTTPError
    monkeypatch.setattr(mod,"ASR_PY",tmp_path/"no-asr")
    server=make_server("127.0.0.1",0,tmp_path/"private")
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try:
        sid=server.store.new_session("AG7SU",True)["id"]
        server.store.add_recording(sid,"refine-01",wav_silence(8))
        base=f"http://127.0.0.1:{server.server_port}"
        def get(path):
            with urlopen(base+path,timeout=20) as res:
                raw=res.read()
                return json.loads(raw) if res.headers.get_content_type()=="application/json" else raw
        def post(path,payload):
            data=json.dumps(payload).encode()
            req=Request(base+path,method="POST",data=data,headers={
                "Content-Type":"application/json","Origin":base
            })
            with urlopen(req,timeout=20) as res:return json.load(res)
        job=post(f"/api/voice-tts/session/{sid}/prepare",{})
        for _ in range(140):
            current=get(f"/api/voice-tts/jobs/{job['id']}")
            if current["status"] in ("complete","error"):break
            time.sleep(.05)
        assert current["status"]=="complete",current
        review=get(f"/api/voice-tts/session/{sid}/review")
        assert len(review["clips"])==1
        cid=review["clips"][0]["id"]
        assert get(f"/api/voice-tts/session/{sid}/clips/{cid}.wav")[:4]==b"RIFF"
        updated=post(f"/api/voice-tts/session/{sid}/clips/{cid}/review",{
            "transcript":"The exact verified spoken words.",
            "reviewed":True,"split":"train"
        })
        assert updated["reviewed"]
        assert get(f"/api/voice-tts/session/{sid}")["reviewed"]==1
        with pytest.raises(HTTPError) as exc:
            req=Request(base+f"/api/voice-tts/session/{sid}/finetune",
                method="POST",data=b'{"epochs":1}',headers={"Content-Type":"application/json","Origin":base})
            urlopen(req,timeout=15)
        assert exc.value.code in (400,409)
    finally:
        server.shutdown();server.server_close()
        thread.join(timeout=4)
