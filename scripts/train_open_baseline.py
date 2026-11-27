#!/usr/bin/env python3
"""Train and validate the 64-entry shared LPC acoustic-unit codebook.

Uses only the *public-domain* subset prepared by prepare_open_speech.py.
The validation utterances come from another LJSpeech chapter but the
speaker is the same. Reports spectral LPC reflection-vector distortion,
not TTS naturalness, intelligibility or independent-speaker performance.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from hashlib import sha256
from datetime import datetime,timezone
import numpy as np

from phonelink import acoustic, acoustic_packed


def process_items(dataset: Path, entries: list[dict]) -> acoustic.Features:
    sp, pi, en = [], [], []
    for index,item in enumerate(entries):
        filename=(dataset / item["relative_path"]).resolve()
        if not filename.is_relative_to(dataset.resolve()) or not filename.is_file():
            raise ValueError(f"Missing or unsafe file {filename}")
        if sha256(filename.read_bytes()).hexdigest()!=item["sha256"]:
            raise ValueError(f"Source hash mismatch {filename}")
        features=acoustic.analyze(acoustic.read_wav(filename))
        sp.append(features.spectrum);pi.append(features.pitch_period);en.append(features.energy)
        if (index+1)%8==0:
            print("analyzed",index+1,"of",len(entries),"clips",flush=True)
    return acoustic.Features(np.concatenate(sp),np.concatenate(pi),np.concatenate(en))


def quality(features:acoustic.Features,model:acoustic.Codebook)->dict:
    x=features.spectrum[features.energy>0].astype(np.float64)
    d=np.sum((x[:,None,:]-model.centers[None,:,:])**2,axis=2)
    mse=float(np.mean(np.min(d,axis=1))/acoustic.ORDER)
    null=float(np.mean((x-x.mean(axis=0))**2))
    return {
        "non_silent_frames":len(x),
        "lpc_reflection_mse":round(mse,8),
        "vs_mean_envelope_mse":round(null,8),
        "relative_distortion_reduction_pct":round(100*(1-mse/null),2) if null>1e-9 else 0,
        "metric_note":"LPC reflection-coefficient vector MSE; not speech quality or MOS"
    }


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",type=Path,default=Path("demo/open_speech/ljspeech"))
    p.add_argument("--output",type=Path,default=Path("phonelink/data/base_ljspeech_lpc64.npz"))
    p.add_argument("--size",type=int,default=64,choices=(16,32,64))
    args=p.parse_args()
    source=args.dataset.resolve()
    manifest=json.loads((source/"manifest.json").read_text())
    assert manifest["corpus"]=="LJSpeech-1.1"
    train_items=[x for x in manifest["items"] if x["split"]=="train"]
    valid_items=[x for x in manifest["items"] if x["split"]=="validation"]
    if not train_items or not valid_items:raise ValueError("Both train and validation splits required")
    print("TRAIN",len(train_items),"VALIDATION",len(valid_items),flush=True)
    train_features=process_items(source,train_items)
    valid_features=process_items(source,valid_items)
    model=acoustic.train(train_features,size=args.size,seed=2026,iterations=32)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    model.save(args.output)
    report={
        "schema":1,
        "id":"ljspeech-lpc64-public" if args.size==64 else f"ljspeech-lpc{args.size}-public",
        "label":f"Open-data LPC acoustic dictionary ({args.size} units)",
        "kind":"acoustic-codebook",
        "type":"public-base",
        "voice_clone":False,"tts_model":False,
        "description":"Vector-quantized LPC spectral envelopes. This changes reconstructed sound; it does not learn a text-to-speech voice or the original speaker's identity.",
        "license":"LJSpeech-1.1 public-domain source audio",
        "source":"https://keithito.com/LJ-Speech-Dataset/",
        "subset_mirror":"https://huggingface.co/datasets/flexthink/ljspeech",
        "split_note":manifest["split_policy"],
        "codebook_entries":len(model.centers),
        "codebook_tag":model.tag.hex(),
        "train_clips":len(train_items),"validation_clips":len(valid_items),
        "train_audio_seconds":round(sum(x["duration_s"] for x in train_items),2),
        "validation_audio_seconds":round(sum(x["duration_s"] for x in valid_items),2),
        "training":quality(train_features,model),
        "validation":quality(valid_features,model),
        "codec_bitrates_bps":[450,900,1200],
        "audio_validation_note":"No listening-based intelligibility or quality measurement; holdout is the same LJSpeech speaker.",
        "training_source_manifest_sha256":sha256((source/"manifest.json").read_bytes()).hexdigest()
    }
    meta=args.output.with_suffix(".json")
    meta.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
