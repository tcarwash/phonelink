"""Local Phonelink speech-training laboratory.

This trains *LPC acoustic feature codebooks*, NOT a personalized neural TTS
voice. TTS text is spoken by a generic installed eSpeak-NG engine and then
passed through the selected codec for A/B listening. No network access,
remote training, or upload of recorded voices occurs in this module.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime,timezone
from io import BytesIO
import json
from pathlib import Path
from threading import Lock
from uuid import uuid4
import wave

import numpy as np
from scipy import signal

from . import acoustic, acoustic_packed
from .espeak import Espeak


PUBLIC_ID = "ljspeech-lpc64-public"
PUBLIC_PATH = Path(__file__).resolve().parent / "data" / "base_ljspeech_lpc64.npz"
PUBLIC_MODELS = {
    "ljspeech-lpc64-public": PUBLIC_PATH,
    "mixed-lpc64-public": Path(__file__).resolve().parent / "data" / "base_mixed_lpc64.npz",
}
SIZES = {16,32,64}
VOICES = {
    "en-us": "English (US)",
    "en": "English (general)",
    "en+f3": "Synthetic feminine",
    "en+m3": "Synthetic masculine",
}
BITRATES = {450,900,1200}
MAX_TTS_TEXT = 240
MAX_TRAIN_SECONDS = 600
MAX_PREVIEWS = 20


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _metrics(features: acoustic.Features, model: acoustic.Codebook):
    signal_frames=features.spectrum[features.energy>0]
    if not len(signal_frames): return {"non_silent_frames":0, "lpc_reflection_mse":None}
    d=np.sum((signal_frames[:,None,:]-model.centers[None,:,:])**2,axis=2)
    return {
        "non_silent_frames":int(len(signal_frames)),
        "lpc_reflection_mse":round(float(np.mean(np.min(d,axis=1))/acoustic.ORDER),8),
        "metric":"MSE of LPC reflection features, not intelligibility, TTS quality or MOS"
    }


def _concat_features(items:list[acoustic.Features]) -> acoustic.Features:
    return acoustic.Features(
        np.concatenate([x.spectrum for x in items]),
        np.concatenate([x.pitch_period for x in items]),
        np.concatenate([x.energy for x in items]),
    )


def wav_bytes(pcm:bytes, rate:int) -> bytes:
    output=BytesIO()
    with wave.open(output,"wb") as w:
        w.setframerate(rate)
        w.setsampwidth(2)
        w.setnchannels(1)
        w.writeframes(pcm)
    return output.getvalue()


class LabError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status=status


class LabService:
    def __init__(self, store):
        self.store=store
        self.root=store.base/"lab"
        self.model_dir=self.root/"models"
        self.preview_dir=self.root/"previews"
        self.model_dir.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.preview_dir.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.lock=Lock()
        self.tts_lock=Lock()  # eSpeak-NG has process-global synthesis state.
        self.jobs={}
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix="phonelink-train")

    def models(self):
        result=[]
        for model_id,path in PUBLIC_MODELS.items():
            if not path.is_file(): continue
            meta=path.with_suffix(".json")
            if meta.is_file():
                value=json.loads(meta.read_text())
                result.append({**value,"id":model_id,"scope":"public","model_path":None})
        for subdir in sorted(self.model_dir.iterdir()):
            if not subdir.is_dir() or len(subdir.name)!=32: continue
            meta=subdir/"meta.json"
            model=subdir/"codebook.npz"
            if not meta.is_file() or not model.is_file(): continue
            try:
                data=json.loads(meta.read_text())
                result.append({**data,"id":subdir.name,"scope":"local", "model_path":None})
            except (ValueError,OSError):
                continue
        return result

    def codebook(self, model_id):
        if not isinstance(model_id, str):
            raise LabError("Unknown acoustic model",404)
        if model_id in PUBLIC_MODELS and PUBLIC_MODELS[model_id].is_file():
            return acoustic.Codebook.load(PUBLIC_MODELS[model_id])
        if not isinstance(model_id,str) or len(model_id)!=32 or any(c not in "0123456789abcdef" for c in model_id):
            raise LabError("Unknown acoustic model",404)
        path=self.model_dir/model_id/"codebook.npz"
        if not path.is_file(): raise LabError("Acoustic model not found",404)
        return acoustic.Codebook.load(path)

    def start_training(self, sid, size=64):
        if type(size) is not int or size not in SIZES:
            raise LabError("Codebook size must be 16, 32 or 64")
        session=self.store.session(sid)
        recordings=[r for r in session["recordings"] if r["status"]=="keep"]
        if not recordings:
            raise LabError("Record and keep at least one take before training")
        total=sum(r["duration_seconds"] for r in recordings)
        if total<3:
            raise LabError("At least 3 seconds of kept audio is required")
        if total>MAX_TRAIN_SECONDS:
            raise LabError("This starter trainer supports up to 10 minutes of kept audio")
        with self.lock:
            active=any(j["status"] in ("queued","running") for j in self.jobs.values())
            if active: raise LabError("A training job is already running",409)
            job_id=uuid4().hex
            self.jobs[job_id]={"id":job_id,"status":"queued","progress":"Waiting to start",
                               "session_id":sid,"size":size,"started_utc":_now(),
                               "result":None,"error":None}
        # Explicit user action triggers this asynchronous LOCAL job only.
        self.executor.submit(self._train_job,job_id,session,recordings,size)
        return self.job(job_id)

    def _update(self,job_id,**updates):
        with self.lock:
            self.jobs[job_id].update(updates)

    def job(self,job_id):
        if not isinstance(job_id,str) or len(job_id)!=32 or any(c not in "0123456789abcdef" for c in job_id):
            raise LabError("Unknown job",404)
        with self.lock:
            if job_id not in self.jobs: raise LabError("Unknown job",404)
            return dict(self.jobs[job_id])

    def _train_job(self,job_id,session,recordings,size):
        try:
            self._update(job_id,status="running",progress="Analyzing kept recordings")
            fs=[]
            for i,r in enumerate(recordings):
                source=self.store.audio_path(r["id"],"8k")
                fs.append(acoustic.analyze(acoustic.read_wav(source)))
                self._update(job_id,progress=f"Extracted acoustic features {i+1}/{len(recordings)}")
            if len(fs)>=2:
                # Entirely separate held-out *take*, not random frames.
                heldout=fs[-1]; train_features=_concat_features(fs[:-1])
                method="held-out last kept take (same speaker, independent recording)"
                training_ids=[r["id"] for r in recordings[:-1]]
                validation_ids=[recordings[-1]["id"]]
            else:
                one=fs[0]
                split=max(size+1,int(one.frames*0.8))
                if split>=one.frames:
                    raise LabError("Recording too short to reserve validation frames")
                train_features=acoustic.Features(one.spectrum[:split],one.pitch_period[:split],one.energy[:split])
                heldout=acoustic.Features(one.spectrum[split:],one.pitch_period[split:],one.energy[split:])
                method="time holdout from final 20% of same recording; correlated, not independent"
                training_ids=[recordings[0]["id"]]
                validation_ids=[recordings[0]["id"]]
            self._update(job_id,progress="Fitting LPC vector-quantizer")
            codebook=acoustic.train(train_features,size=size,seed=2026,iterations=30)
            train_stats=_metrics(train_features,codebook)
            valid_stats=_metrics(heldout,codebook)
            mid=uuid4().hex
            subdir=self.model_dir/mid
            subdir.mkdir(mode=0o700)
            out=subdir/"codebook.npz"
            codebook.save(out)
            out.chmod(0o600)
            info={
                "id":mid,"label":f"Local acoustic codebook ({session['callsign']}, {size} units)",
                "kind":"acoustic-codebook",
                "type":"speaker-session-codebook",
                "description":"LPC spectral-unit dictionary trained on selected kept WAV takes. NOT a personalized TTS or voice clone.",
                "voice_clone":False,"tts_model":False,
                "speaker_callsign":session["callsign"],"session_id":session["id"],
                "trained_utc":_now(),
                "codebook_entries":size,"codebook_tag":codebook.tag.hex(),
                "train_clips":len(training_ids),"validation_clips":len(validation_ids),
                "train_audio_seconds":round(train_features.frames*.02,2),
                "validation_audio_seconds":round(heldout.frames*.02,2),
                "holdout_method":method,
                "training":train_stats,"validation":valid_stats,
                "source_recording_ids":training_ids,
                "heldout_recording_ids":validation_ids,
                "codec_bitrates_bps":[450,900,1200],
                "caveat":"Not a trained TTS voice; can only reconstruct audio that is encoded into acoustic features.",
            }
            (subdir/"meta.json").write_text(json.dumps(info,indent=2)+"\n")
            (subdir/"meta.json").chmod(0o600)
            self._update(job_id,status="complete",progress="Model saved locally",result=info)
        except Exception as exc:
            self._update(job_id,status="error",progress="Training failed",error=str(exc)[:400])

    def tts(self,text,voice,model_id,bitrate):
        if not isinstance(text,str) or not 1<=len(text.strip())<=MAX_TTS_TEXT:
            raise LabError("Enter 1–240 characters of speech text")
        if voice not in VOICES: raise LabError("Unsupported synthetic TTS preset")
        if type(bitrate) is not int or bitrate not in BITRATES:
            raise LabError("Bitrate must be 450, 900 or 1200")
        model=self.codebook(model_id)
        # The eSpeak instance must not be accessed concurrently.
        with self.tts_lock:
            try:
                es=Espeak(voice)
                pcm=es.render(text,is_phonemes=False)
                sr=es.sample_rate
            except Exception as exc:
                raise LabError("Local synthetic TTS failed: "+str(exc)[:160],500) from exc
        if not pcm: raise LabError("TTS returned no audio",500)
        raw=wav_bytes(pcm,sr)
        # Convert PCM in-memory at the original speech sample rate to 8k LPC input.
        from math import gcd
        samples=np.frombuffer(pcm,dtype="<i2").astype(np.float64)/32768.
        divisor=gcd(sr,acoustic.RATE)
        pcm8=signal.resample_poly(samples,acoustic.RATE//divisor,sr//divisor)
        features=acoustic.analyze(pcm8)
        if bitrate==1200:
            enc=acoustic.encode(features,model)
            decoded=acoustic.synthesize(enc,model)
            header=acoustic.HEADER.size
        else:
            hop=1 if bitrate==900 else 2
            enc=acoustic_packed.encode(features,model,hop=hop)
            decoded=acoustic_packed.synthesize(enc,model)
            header=acoustic_packed.HEAD.size
        preview_id=uuid4().hex
        folder=self.preview_dir/preview_id
        folder.mkdir(mode=0o700)
        (folder/"source.wav").write_bytes(raw)
        acoustic.save_wav(folder/"decoded.wav",decoded)
        for name in ("source.wav","decoded.wav"):
            (folder/name).chmod(0o600)
        # Bound disk usage; eliminate oldest previews without touching recordings.
        all_dirs=sorted((x for x in self.preview_dir.iterdir() if x.is_dir()),
                        key=lambda x:x.stat().st_mtime)
        if len(all_dirs)>MAX_PREVIEWS:
            import shutil
            for old in all_dirs[:-MAX_PREVIEWS]: shutil.rmtree(old,ignore_errors=True)
        return {
            "preview_id":preview_id,
            "reference_url":f"/api/lab/previews/{preview_id}/source.wav",
            "decoded_url":f"/api/lab/previews/{preview_id}/decoded.wav",
            "voice_preset":voice,"model_id":model_id,
            "bitrate_bps":bitrate,
            "source_duration_s":round(len(samples)/sr,2),
            "acoustic_source_bytes":len(enc)-header,
            "codec_file_bytes":len(enc),
            "model_tag":model.tag.hex(),
            "warning":"Both files represent synthetic eSpeak text-to-speech. The codec output is an experimental LPC resynthesis, not a trained copy of the speaker's voice."
        }

    def audition_recording(self,rid,model_id,bitrate):
        if type(bitrate) is not int or bitrate not in BITRATES:
            raise LabError("Unsupported bitrate")
        model=self.codebook(model_id)
        rec=self.store.recording(rid)
        src=self.store.audio_path(rid,"8k")
        x=acoustic.read_wav(src)
        if len(x)/acoustic.RATE>180: raise LabError("Audition restricted to recordings under 3 minutes")
        f=acoustic.analyze(x)
        if bitrate==1200:
            bits=acoustic.encode(f,model); y=acoustic.synthesize(bits,model)
            overhead=acoustic.HEADER.size
        else:
            bits=acoustic_packed.encode(f,model,hop=2 if bitrate==450 else 1)
            y=acoustic_packed.synthesize(bits,model)
            overhead=acoustic_packed.HEAD.size
        preview=uuid4().hex
        folder=self.preview_dir/preview
        folder.mkdir(mode=0o700)
        acoustic.save_wav(folder/"decoded.wav",y)
        (folder/"decoded.wav").chmod(0o600)
        return {
            "recording_id":rid,
            "reference_url":f"/api/recordings/{rid}/audio?variant=8k",
            "decoded_url":f"/api/lab/previews/{preview}/decoded.wav",
            "bitrate_bps":bitrate,"model_id":model_id,
            "source_duration_s":round(len(x)/acoustic.RATE,2),
            "acoustic_source_bytes":len(bits)-overhead,
            "codec_file_bytes":len(bits),
            "warning":"Recorded speech was acoustically encoded and resynthesized, not converted to TTS."
        }

    def preview_file(self,preview_id,kind):
        if not isinstance(preview_id,str) or len(preview_id)!=32 or any(c not in "0123456789abcdef" for c in preview_id):
            raise LabError("Unknown preview",404)
        if kind not in ("source.wav","decoded.wav"):
            raise LabError("Unknown WAV variant",404)
        path=self.preview_dir/preview_id/kind
        if not path.is_file(): raise LabError("Audio preview not found",404)
        return path
