"""Speaker-conditioned TTS preparation and F5-TTS fine-tuning adapter.

Separate from the acoustic LPC codec. The application does not carry
speaker identity in vocoder packets, does not distribute voice weights,
and uses only a speaker-approved private session. F5-TTS *pretrained weights*
are CC BY-NC 4.0; the upstream code is MIT. Do not relicense the weights.

Review-gated workflow: local ASR draft -> 24 kHz audio segments ->
speaker verifies exact text -> per-recording train/validation split ->
F5-TTS fine-tuning from a pretrained checkpoint -> new-text synthesis.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
from threading import RLock
from uuid import uuid4
from shutil import rmtree,copyfile
import csv,json,os,re,subprocess,sys,time,wave
from .f5_runtime import runtime_info, accelerator_subprocess_env
from .callsign_tts import expand_callsigns, MODES as CALLSIGN_MODES


HEX = re.compile(r"^[a-f0-9]{32}$")
SAFE_TEXT = 260
MAX_SOURCE_SECONDS = 1200
REPO = Path(__file__).resolve().parents[1]
F5_REPO = Path(os.environ.get("PHONELINK_F5_CHECKOUT", "/storage5/dev/f5-tts-phonelink"))
ASR_PY = Path(os.environ.get("PHONELINK_ASR_PYTHON", str(REPO/".voice-venv/bin/python")))
F5_PY = Path(os.environ.get("PHONELINK_F5_PYTHON",str(REPO/".f5-venv/bin/python")))
RFSIM_CLI = Path(os.environ.get("PHONELINK_RFSIM_CLI",str(REPO.parent/"rfsim/.venv/bin/rfsim")))


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path,data):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")
    os.replace(temp,path)
    path.chmod(0o600)


def check_id(value):
    if not isinstance(value,str) or not HEX.fullmatch(value):
        raise TTSLabError("Unknown session or clip",404)
    return value


def valid_text(value):
    if not isinstance(value,str) or not 1 <=len(value.strip())<=SAFE_TEXT or "\x00" in value:
        raise TTSLabError("Provide 1–260 characters of accurately spoken text")
    return value.strip()


class TTSLabError(ValueError):
    def __init__(self,message,status=400):
        super().__init__(message);self.status=status


def split_fixed(duration):
    """Fallback: short clips with no presumed transcript."""
    result=[];pos=0.0
    while duration-pos >=1.0:
        end=min(duration,pos+9.0)
        result.append({"start":round(pos,3),"end":round(end,3),"text":""})
        pos=end
    return result


class VoiceTTSService:
    def __init__(self,store):
        self.store=store
        self.root=store.base/"tts"
        self.root.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.lock=RLock()
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix="voice-tts")
        self.jobs={}

    def folder(self,sid):
        self.store.session(check_id(sid))
        return self.root/sid

    def status(self,sid):
        session=self.store.session(check_id(sid))
        path=self.folder(sid)/"review.json"
        result={
            "session_id":sid,"callsign":session["callsign"],
            "authorized":bool(session["consent"]),
            "engine":self.engine_status(),
            "has_dataset":path.is_file(),
        }
        comparison=self.folder(sid)/"latest_comparison.json"
        if comparison.is_file():
            result["latest_comparison"]=json.loads(comparison.read_text())
        if path.is_file():
            manifest=json.loads(path.read_text())
            clips=manifest.get("clips",[])
            reviewed=[x for x in clips if x.get("reviewed") and x.get("split")!="exclude"]
            result.update({
                "asr":manifest.get("asr", "none"),
                "clips_total":len(clips),
                "reviewed":len(reviewed),
                "unreviewed":len([x for x in clips if x.get("split")!="exclude" and not x.get("reviewed")]),
                "train_seconds":round(sum(x["duration_seconds"] for x in reviewed if x["split"]=="train"),2),
                "validation_seconds":round(sum(x["duration_seconds"] for x in reviewed if x["split"]=="validation"),2),
                "clip_count_by_split":{s:sum(x.get("split")==s for x in clips) for s in ("train","validation","exclude")},
                "checkpoint":self.checkpoint(sid).is_file(),
            })
        return result

    def engine_status(self):
        info=runtime_info(REPO)
        installed=(F5_PY.is_file() and
                   (F5_REPO/"src/f5_tts/train/finetune_cli.py").is_file() and
                   bool(info))
        gpu_verified=installed and info.get("gpu_verified") is True
        return {
            "backend":"F5-TTS v1 pretrained fine-tune",
            "installed":installed,
            "python":str(F5_PY) if installed else None,
            "checkout":str(F5_REPO) if installed else None,
            "weights_license":"CC BY-NC 4.0 (noncommercial) / F5-TTS code MIT",
            "repro_setup":"scripts/setup_f5_tts.sh",
            "gpu_verified":gpu_verified,
            "torch_version":info.get("torch_version") if installed else None,
            "torch_backend":info.get("backend") if installed else None,
            "note":("Python import and a GPU tensor operation passed. Pretrained weights "
                    "are still downloaded separately when needed."
                    if gpu_verified else
                    "F5-TTS GPU runtime is not verified. Fine-tuning requires a compatible "
                    "GPU and all retained clips to have reviewed transcripts."),
        }

    def jobs_list(self):
        with self.lock:return list(self.jobs.values())

    def job(self,jid):
        check_id(jid)
        with self.lock:
            if jid not in self.jobs:raise TTSLabError("Job not found",404)
            return dict(self.jobs[jid])

    def _job(self,task,sid,*args):
        with self.lock:
            if any(x["status"] in ("queued","running") for x in self.jobs.values()):
                raise TTSLabError("A voice TTS job is already active",409)
            jid=uuid4().hex
            self.jobs[jid]={
                "id":jid,"task":task,"session_id":sid,"status":"queued",
                "progress":"Queued","created_utc":utc(),"error":None,"result":None
            }
        self.executor.submit(self._run,jid,task,sid,*args)
        return self.job(jid)

    def _update(self,jid,**kwargs):
        with self.lock:self.jobs[jid].update(kwargs)

    def _run(self,jid,task,sid,*args):
        self._update(jid,status="running",progress=task+" started")
        try:
            if task=="prepare": result=self._prepare(jid,sid)
            elif task=="setup":result=self._setup(jid)
            elif task=="finetune":result=self._finetune(jid,sid,*args)
            elif task=="speak":result=self._speak(jid,sid,*args)
            elif task=="compare":result=self._compare(jid,sid,*args)
            else:raise TTSLabError("Unknown task")
            self._update(jid,status="complete",progress="Completed",result=result)
        except Exception as exc:
            self._update(jid,status="error",progress="Failed",error=str(exc)[:600])

    def setup(self,sid):
        session=self.store.session(check_id(sid))
        if not session["consent"]:
            raise TTSLabError("Speaker authorization required",403)
        if self.engine_status()["installed"]:
            raise TTSLabError("F5-TTS is already installed",409)
        return self._job("setup",sid)

    def _setup(self,jid):
        self._update(jid,progress="Installing isolated F5-TTS dependencies; see setup.log")
        target=self.root/"setup.log"
        script=REPO/"scripts/setup_f5_tts.sh"
        if not script.is_file():
            raise TTSLabError("F5 setup script missing")
        with target.open("w") as fd:
            process=subprocess.run(["bash",str(script)],cwd=REPO,
                stdout=fd,stderr=subprocess.STDOUT,timeout=3600)
        if process.returncode:
            # The UI should explain the actionable cause without exposing the
            # full private setup log or copying a long traceback into errors.
            lines=target.read_text(encoding="utf-8",errors="replace").splitlines()
            tail=next((line.strip() for line in reversed(lines) if line.strip()),
                      "setup command failed")
            raise TTSLabError("F5 setup failed: "+tail[-220:]+"; see private setup.log")
        if not self.engine_status()["installed"]:
            raise TTSLabError("Setup exited without a verified F5 runtime marker")
        return self.engine_status()

    def prepare(self,sid):
        session=self.store.session(check_id(sid))
        if not session["consent"]:raise TTSLabError("Speaker permission required",403)
        if (self.folder(sid)/"review.json").is_file():
            raise TTSLabError("TTS clips already prepared; review them rather than overwriting edits",409)
        kept=[x for x in session["recordings"] if x["status"]=="keep"]
        if not kept:raise TTSLabError("Keep a recording before preparing TTS data")
        if sum(x["duration_seconds"] for x in kept)>MAX_SOURCE_SECONDS:
            raise TTSLabError("This experimental TTS preparer supports 20 minutes maximum")
        return self._job("prepare",sid)

    def _prepare(self,jid,sid):
        session=self.store.session(sid)
        kept=[x for x in session["recordings"] if x["status"]=="keep"]
        folder=self.folder(sid)
        folder.mkdir(parents=True,exist_ok=True,mode=0o700)
        clips_folder=folder/"clips"
        clips_folder.mkdir(exist_ok=True,mode=0o700)
        asr_data={}
        model_name="base.en"
        asr_path=REPO/"scripts/tts_transcribe.py"
        if ASR_PY.is_file():
            self._update(jid,progress="Transcribing locally with faster-whisper; proposals require review")
            sources=[self.store.audio_path(x["id"],"16k") for x in kept]
            # Transcribe in one process so the ASR model is loaded only once.
            proc=subprocess.run([str(ASR_PY),str(asr_path),*[str(x) for x in sources],
                                 "--model",model_name],capture_output=True,text=True,
                                 timeout=1300)
            if proc.returncode == 0:
                payload=json.loads(proc.stdout)
                asr_data={r["id"]:parts for r,parts in zip(kept,payload["recordings"])}
            else:
                self._update(jid,progress="ASR unavailable; preparing manually transcribable clips")
        heldout_ids=set(x["id"] for x in kept[-2:]) if len(kept)>2 else set(x["id"] for x in kept[-1:])
        output=[]
        for n,r in enumerate(kept):
            self._update(jid,progress=f"Preparing WAV clips {n+1} of {len(kept)}")
            raw_candidates=asr_data.get(r["id"]) or split_fixed(r["duration_seconds"])
            # Do not fill with prompt text: spontaneous material and partial
            # takes can differ from the script, causing harmful label errors.
            for seg in raw_candidates:
                start=max(0.,float(seg["start"]))
                end=min(float(r["duration_seconds"]),float(seg["end"]))
                if end-start<.8:continue
                # Drop clips beyond 16 seconds; smaller segments work better
                # with pretrained F5 speech models.
                if end-start>16.5:
                    pieces=split_fixed(end-start)
                    parts=[{"start":start+x["start"],"end":start+x["end"],
                            "text":""} for x in pieces]
                else:parts=[{"start":start,"end":end,"text":seg.get("text","")}]
                for part in parts:
                    cid=uuid4().hex
                    target=clips_folder/(cid+".wav")
                    subprocess.run([
                        "ffmpeg","-hide_banner","-nostdin","-loglevel","error","-y",
                        "-ss",str(part["start"]),"-t",str(part["end"]-part["start"]),
                        "-i",str(self.store.audio_path(r["id"],"source")),
                        "-ac","1","-ar","24000","-c:a","pcm_s16le",str(target),
                    ],capture_output=True,check=True,timeout=30)
                    target.chmod(0o600)
                    with wave.open(str(target),"rb") as w:
                        duration=w.getnframes()/w.getframerate()
                    if duration<.8:
                        target.unlink(missing_ok=True)
                        continue
                    output.append({
                        "id":cid,"source_recording_id":r["id"],
                        "source_prompt_id":r["prompt_id"],
                        "prompt_text":r["prompt_text"],
                        "start_seconds":round(part["start"],3),
                        "end_seconds":round(part["end"],3),
                        "duration_seconds":round(duration,3),
                        "relative_audio":"clips/"+cid+".wav",
                        "transcript":part.get("text","").strip(),
                        "reviewed":False,
                        "split":"validation" if r["id"] in heldout_ids else "train",
                        "asr_draft":bool(part.get("text")),
                    })
        manifest={
            "schema":1,"session_id":sid,"speaker_callsign":session["callsign"],
            "consent":True,"created_utc":utc(),
            "asr":model_name if asr_data else "no ASR; manual transcription required",
            "review_note":"Every transcript is an unverified ASR candidate until the speaker confirms that it matches the audio.",
            "clips":output
        }
        atomic_json(folder/"review.json",manifest)
        return {"clips":len(output),"asr":manifest["asr"],"reviewed":0,
                "status_url":f"/api/voice-tts/session/{sid}"}

    def review(self,sid,cid,transcript,reviewed,split):
        folder=self.folder(sid)
        check_id(cid)
        if split not in ("train","validation","exclude"):
            raise TTSLabError("Unknown training split")
        if type(reviewed) is not bool:
            raise TTSLabError("reviewed must be boolean")
        # Editing the text revokes approval unless explicitly reapproved.
        if split!="exclude":
            value=valid_text(transcript) if reviewed else str(transcript or "").strip()[:SAFE_TEXT]
        else:value=""
        with self.lock:
            manifest=self.manifest(sid)
            found=next((x for x in manifest["clips"] if x["id"]==cid),None)
            if found is None:raise TTSLabError("TTS clip not found",404)
            found.update(transcript=value,reviewed=(reviewed if split!="exclude" else False),split=split)
            # Train/validation must be grouped by original recording. Change
            # only the split of non-excluded siblings; leave every sibling's
            # transcript and approval state untouched. A single excluded
            # clip remains excluded even when its source is re-assigned.
            if split in ("train", "validation"):
                for sibling in manifest["clips"]:
                    if (sibling["id"] != cid
                            and sibling["source_recording_id"] == found["source_recording_id"]
                            and sibling["split"] != "exclude"):
                        sibling["split"] = split
            atomic_json(folder/"review.json",manifest)
            return found

    def manifest(self,sid):
        file=self.folder(sid)/"review.json"
        if not file.is_file():raise TTSLabError("Prepare the TTS clips first",404)
        return json.loads(file.read_text())

    def clip_path(self,sid,cid):
        check_id(cid)
        manifest=self.manifest(sid)
        if not any(x["id"]==cid for x in manifest["clips"]):
            raise TTSLabError("TTS clip not found",404)
        path=self.folder(sid)/"clips"/(cid+".wav")
        if not path.is_file():raise TTSLabError("Clip WAV missing",404)
        return path

    def checkpoint(self,sid):
        # The F5 repo is a separate checkout outside Phonelink and the voice
        # checkpoint is never included in the Phonelink git repository.
        return F5_REPO/"ckpts"/("pl_"+sid[:16])/"model_last.pt"

    def validate_training(self,sid):
        manifest=self.manifest(sid)
        candidates=[x for x in manifest["clips"] if x["split"]!="exclude"]
        unreviewed=[x for x in candidates if not x["reviewed"]]
        train=[x for x in candidates if x["split"]=="train"]
        val=[x for x in candidates if x["split"]=="validation"]
        if unreviewed:
            raise TTSLabError(f"Review or exclude all {len(unreviewed)} outstanding clips before fine-tuning")
        if len(train)<8 or sum(x["duration_seconds"] for x in train)<60:
            raise TTSLabError("At least eight reviewed training clips and 60 seconds of speech required")
        if not val:raise TTSLabError("Reserve a reviewed validation clip")
        if {x["source_recording_id"] for x in train} & {x["source_recording_id"] for x in val}:
            raise TTSLabError("Train/validation must use distinct source recordings")
        return train,val

    def export_f5(self,sid):
        train,val=self.validate_training(sid)
        folder=self.folder(sid)
        for role,rows in (("train",train),("validation",val)):
            path=folder/(role+"_metadata.csv")
            with path.open("w",encoding="utf8",newline="") as fd:
                writer=csv.writer(fd,delimiter="|",lineterminator="\n")
                writer.writerow(["audio_file","text"])
                for clip in rows:
                    text=valid_text(clip["transcript"]).replace("|"," ")
                    writer.writerow([str(self.clip_path(sid,clip["id"])),text])
            path.chmod(0o600)
        return {
            "train_count":len(train),"validation_count":len(val),
            "train_seconds":round(sum(x["duration_seconds"] for x in train),2),
            "validation_seconds":round(sum(x["duration_seconds"] for x in val),2),
            "train_csv":str(folder/"train_metadata.csv"),
            "validation_csv":str(folder/"validation_metadata.csv"),
            "note":"F5-TTS consumes only the training CSV; holdout stays excluded for separate evaluation."
        }

    def finetune(self,sid,epochs=1):
        if type(epochs) is not int or epochs not in (1,5,20,50):
            raise TTSLabError("Select 1, 5, 20 or 50 total epochs")
        status=self.engine_status()
        if not status["installed"]:
            raise TTSLabError("F5-TTS engine not installed. Run scripts/setup_f5_tts.sh on the workstation first.",409)
        if not status["gpu_verified"]:
            raise TTSLabError("F5-TTS GPU operation not verified; refusing to launch fine-tuning",409)
        self.validate_training(sid)
        return self._job("finetune",sid,epochs)

    def _finetune(self,jid,sid,epochs):
        exported=self.export_f5(sid)
        folder=self.folder(sid)
        dataset="pl_"+sid[:16]
        dst=F5_REPO/"data"/(dataset+"_pinyin")
        if dst.exists() and dst.is_symlink() and dst.resolve()!= (folder/"f5_data").resolve():
            raise TTSLabError("Refusing to replace mismatched dataset symlink")
        if not dst.exists():
            (folder/"f5_data").mkdir(exist_ok=True)
            dst.symlink_to(folder/"f5_data",target_is_directory=True)
        env=os.environ.copy()
        env.update(accelerator_subprocess_env(REPO))
        env["PYTHONPATH"]=str(F5_REPO/"src")+os.pathsep+str(REPO)
        env["WANDB_MODE"]="disabled"
        env["HF_HUB_DISABLE_TELEMETRY"]="1"
        env["TOKENIZERS_PARALLELISM"]="false"
        log=folder/"finetune.log"
        self._update(jid,progress="Preparing verified text/audio for F5-TTS")
        preprocess=[
            str(F5_PY),str(F5_REPO/"src/f5_tts/train/datasets/prepare_csv_wavs.py"),
            str(folder/"train_metadata.csv"),str(dst),"--workers","2"
        ]
        with log.open("w") as f:
            f.write("F5-TTS dataset preparation\n")
            f.flush()
            completed=subprocess.run(preprocess,env=env,cwd=F5_REPO,
                                     stdout=f,stderr=subprocess.STDOUT,timeout=1800)
        if completed.returncode:raise TTSLabError("Dataset preparation failed; see finetune.log")
        self._update(jid,progress="Fine-tuning pretrained F5-TTS (model weights use CC BY-NC)")
        cmd=[
            str(F5_PY),str(REPO/"scripts/f5_train_compat.py"),
            "--exp_name","F5TTS_v1_Base","--dataset_name",dataset,
            "--finetune","--learning_rate","1e-5",
            "--epochs",str(epochs),
            "--batch_size_per_gpu","400",
            "--num_warmup_updates","10",
            "--save_per_updates","50",
            "--last_per_updates","10",
            "--keep_last_n_checkpoints","1",
        ]
        with log.open("a") as f:
            f.write("\nStarting controlled pretrained voice adaptation\n")
            f.flush()
            completed=subprocess.run(cmd,env=env,cwd=F5_REPO,
                                      stdout=f,stderr=subprocess.STDOUT,timeout=21600)
        if completed.returncode:raise TTSLabError("F5 fine-tune failed; see finetune.log")
        ckpt=self.checkpoint(sid)
        if not ckpt.is_file():
            raise TTSLabError("Training exited but no expected model_last.pt checkpoint was found")
        saved={
            "engine":"F5TTS_v1_Base","session_id":sid,"speaker_callsign":self.store.session(sid)["callsign"],
            "checkpoint":str(ckpt),"epochs_target":epochs,
            "dataset":exported,"finished_utc":utc(),"training_status":"completed",
            "weights_license":"CC BY-NC 4.0",
            "model_kind":"speaker-conditioned TTS finetune",
            "caution":"Pretrained-model adaptation; subjective voice quality not established."
        }
        atomic_json(folder/"trained.json",saved)
        return saved

    def train_log(self,sid):
        p=self.folder(sid)/"finetune.log"
        if not p.exists():return ""
        # Show tail only and bound response.
        with p.open("rb") as f:
            f.seek(0,os.SEEK_END)
            f.seek(max(0,f.tell()-12000))
            return f.read().decode("utf8","replace")[-11000:]

    def speak(self,sid,text,finetuned=False,pronunciation="raw"):
        if pronunciation not in CALLSIGN_MODES:
            raise TTSLabError("Unknown callsign pronunciation mode")
        valid_text(text)
        if finetuned and not self.checkpoint(sid).is_file():
            raise TTSLabError("No completed fine-tuned voice checkpoint is available")
        manifest=self.manifest(sid)
        candidates=[x for x in manifest["clips"] if x["reviewed"] and
                    x["split"]=="train" and 3<=x["duration_seconds"]<=11]
        if not candidates:raise TTSLabError("Review at least one 3–11 second training clip as TTS reference")
        if not self.engine_status()["installed"]:
            raise TTSLabError("F5-TTS engine isn't installed; run scripts/setup_f5_tts.sh first",409)
        return self._job("speak",sid,text,finetuned,pronunciation)

    def compare(self,sid,text,pronunciation="letters"):
        # Pair both models with an identical approved reference and spoken text.
        self.speak_validate(sid,text,pronunciation)
        if not self.checkpoint(sid).is_file():
            raise TTSLabError("Fine-tuned checkpoint required for A/B test")
        if not RFSIM_CLI.is_file():
            raise TTSLabError("RFsim executable not found; set PHONELINK_RFSIM_CLI",409)
        return self._job("compare",sid,text,pronunciation)

    def speak_validate(self,sid,text,pronunciation):
        valid_text(text)
        if pronunciation not in CALLSIGN_MODES:
            raise TTSLabError("Unknown callsign pronunciation mode")
        manifest=self.manifest(sid)
        if not any(x["reviewed"] and x["split"]=="train" and
                   3<=x["duration_seconds"]<=11 for x in manifest["clips"]):
            raise TTSLabError("Review at least one 3–11 second training reference")
        if not self.engine_status()["installed"]:
            raise TTSLabError("F5-TTS engine is not installed",409)

    def _speak(self,jid,sid,text,finetuned,pronunciation="raw"):
        manifest=self.manifest(sid)
        refs=[x for x in manifest["clips"] if x["reviewed"] and
              x["split"]=="train" and 3<=x["duration_seconds"]<=11]
        ref=refs[0]
        target_dir=self.folder(sid)/"generated"
        target_dir.mkdir(exist_ok=True,mode=0o700)
        pid=uuid4().hex
        out=target_dir/(pid+".wav")
        self._update(jid,progress="Synthesizing new speech with "+("fine-tuned" if finetuned else "pretrained")+" F5-TTS")
        env=os.environ.copy()
        env.update(accelerator_subprocess_env(REPO))
        env["PYTHONPATH"]=str(F5_REPO/"src")+os.pathsep+str(REPO)
        input_obj={
            "reference_audio":str(self.clip_path(sid,ref["id"])),
            "reference_text":ref["transcript"],
            "generation_text":expand_callsigns(text,pronunciation),
            "checkpoint":str(self.checkpoint(sid)) if finetuned else "",
            "output":str(out),
        }
        proc=subprocess.run([str(F5_PY),str(REPO/"scripts/tts_f5_infer.py")],
            input=json.dumps(input_obj),text=True,capture_output=True,
            env=env,cwd=F5_REPO,timeout=900)
        if proc.returncode:
            raise TTSLabError("F5-TTS synthesis failed: "+proc.stderr[-350:])
        if not out.is_file():raise TTSLabError("F5-TTS produced no WAV")
        out.chmod(0o600)
        return {
            "audio_url":f"/api/voice-tts/session/{sid}/generated/{pid}.wav",
            "model":"fine-tuned" if finetuned else "pretrained reference",
            "spoken_text":expand_callsigns(text,pronunciation),
            "pronunciation":pronunciation,
            "speaker_callsign":self.store.session(sid)["callsign"],
            "reference_clip_id":ref["id"],
            "disclaimer":"Consent-based speaker synthesis, no RF transmission, not an authenticated callsign."
        }

    def _compare(self,jid,sid,text,pronunciation):
        """Two F5 checkpoints -> deterministic RFsim FM -> listenable PCM WAVs.

        This is an audio-channel demonstration, not a calibrated BK4819,
        radio sensitivity, or actual on-air link-quality measurement.
        """
        target=self.folder(sid)/"generated"
        target.mkdir(exist_ok=True,mode=0o700)
        models=[]
        for label,finetuned in (("pretrained",False),("fine-tuned",True)):
            self._update(jid,progress=f"F5 synthesis: {label} (RFsim comparison)")
            voice=self._speak(jid,sid,text,finetuned,pronunciation)
            clean_name=voice["audio_url"].rsplit("/",1)[-1]
            source=target/clean_name
            results={"clean":voice["audio_url"]}
            levels={}
            for name,snr in (("strong",30),("challenging",12)):
                self._update(jid,progress=f"RFsim FM: {label}, UHF mobile profile, {snr} dB SNR")
                ident=uuid4().hex
                raw=target/(ident+".float.wav")
                output=target/(ident+".wav")
                try:
                    cmd=[
                        str(RFSIM_CLI),"simulate",str(source),str(raw),
                        "--mode","fm","--profile","uhf-mobile",
                        "--snr-db",str(snr),"--seed","42",
                    ]
                    rf=subprocess.run(cmd,capture_output=True,text=True,timeout=180)
                    if rf.returncode:
                        raise TTSLabError("RFsim FM channel failed: "+rf.stderr[-320:])
                    converted=subprocess.run(
                        [str(RFSIM_CLI.parent/"python"),str(REPO/"scripts/tts_rfsim_to_pcm.py"),
                         str(raw),str(output)],
                        capture_output=True,text=True,timeout=60)
                    if converted.returncode or not output.is_file():
                        raise TTSLabError("RFsim audio conversion failed: "+converted.stderr[-320:])
                    output.chmod(0o600)
                    levels[name]=json.loads(converted.stdout)
                    results[name]=f"/api/voice-tts/session/{sid}/generated/{ident}.wav"
                finally:
                    raw.unlink(missing_ok=True)
            models.append({"name":label,"audio":results,"playback_scaling":levels})
        report={
            "session_id":sid,"text":text,
            "spoken_text":expand_callsigns(text,pronunciation),
            "pronunciation":pronunciation,
            "channel":{"simulator":"RFsim simplified FM audio adapter",
                       "profile":"uhf-mobile","seed":42,
                       "conditions":{"strong":{"snr_db":30},
                                     "challenging":{"snr_db":12}},
                       "playback_scaling":"99.9th percentile to 0.90 with a 0.98 peak cap; fixed gain within each WAV, not receiver AGC",
                       "limitations":"Uncalibrated audio-level FM/channel model; no K6/BK4819 hardware or actual RF transmission."},
            "reference_clip_id":voice["reference_clip_id"],
            "models":models,"generated_utc":utc(),
        }
        atomic_json(self.folder(sid)/"latest_comparison.json",report)
        return report

    def generated_path(self,sid,pid):
        check_id(pid)
        path=self.folder(sid)/"generated"/(pid+".wav")
        if not path.is_file():raise TTSLabError("Generated voice audio not found",404)
        return path
