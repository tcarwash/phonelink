#!/usr/bin/env python3
"""Train a multi-speaker LPC baseline and compare on an unseen VCTK speaker.

Training: LJ Speech (public domain, one voice) + VCTK p227 (CC BY 4.0).
Validation: LJ Speech different text / SAME voice + VCTK p318 NEVER in train.
Weights deliberately oversample p227. Both models and metrics are
experimental speech-feature quantizers, NOT speaker cloning/TTS.
"""
from __future__ import annotations
from hashlib import sha256
import json
from pathlib import Path

from phonelink import acoustic
from scripts.train_open_baseline import process_items, quality


def join(*features):
    import numpy as np
    return acoustic.Features(
        np.concatenate([x.spectrum for x in features]),
        np.concatenate([x.pitch_period for x in features]),
        np.concatenate([x.energy for x in features]),
    )


def main():
    lj=Path("demo/open_speech/ljspeech").resolve()
    vt=Path("demo/open_speech/vctk").resolve()
    src=json.loads((lj/"manifest.json").read_text())
    alt=json.loads((vt/"manifest.json").read_text())
    assert src["corpus"]=="LJSpeech-1.1" and alt["corpus"]=="CSTR VCTK 0.92"
    ljtrain=process_items(lj,[x for x in src["items"] if x["split"]=="train"])
    ljval=process_items(lj,[x for x in src["items"] if x["split"]=="validation"])
    vttrain=process_items(vt,[x for x in alt["items"] if x["split"]=="train"])
    vtval=process_items(vt,[x for x in alt["items"] if x["split"]=="validation_new_speaker"])
    baseline=acoustic.Codebook.load("phonelink/data/base_ljspeech_lpc64.npz")
    combined=join(ljtrain,*([vttrain]*8))
    trained=acoustic.train(combined,size=64,seed=2026,iterations=35)
    out=Path("phonelink/data/base_mixed_lpc64.npz")
    trained.save(out)
    from datetime import datetime,timezone
    result={
        "schema":1,"id":"mixed-lpc64-public",
        "label":"Open-data mixed-speaker LPC dictionary (64 units)",
        "kind":"acoustic-codebook","type":"public-base",
        "voice_clone":False,"tts_model":False,
        "description":"64-entry generic acoustic spectral dictionary trained on public-domain LJ Speech plus VCTK p227 (8x oversampled), evaluated on unseen speaker p318. Not a TTS or speaker model.",
        "codebook_entries":64,"codebook_tag":trained.tag.hex(),
        "train_clips":48+8,"validation_clips":12+8,
        "train_audio_seconds":round(ljtrain.frames*.02+vttrain.frames*.02,2),
        "validation_audio_seconds":round(ljval.frames*.02+vtval.frames*.02,2),
        "sources":[
            {"corpus":"LJSpeech-1.1","license":"public domain",
             "url":"https://keithito.com/LJ-Speech-Dataset/"},
            {"corpus":"CSTR VCTK 0.92","license":"CC BY 4.0",
             "attribution":"CSTR VCTK Corpus, University of Edinburgh",
             "url":"https://datashare.ed.ac.uk/items/30e7453c-9ea8-48b4-8e18-f96d0dc62928/full"}
        ],
        "split_note":"LJ001 48 + VCTK p227 8 train; LJ002 12 same-speaker and p318 8 unseen-speaker validation. No speaker cloning.",
        "train_speaker_count":2,"validation_heldout_speaker_count":1,
        "speaker_weight_note":"VCTK p227 spectral frames repeated 8 times to balance k-means; duration counts are unweighted raw audio.",
        "training":quality(combined,trained),
        "validation":quality(ljval,trained),
        "validation_new_speaker":quality(vtval,trained),
        "comparison":{
            "ljspeech_only_on_lj_validation":quality(ljval,baseline),
            "ljspeech_only_on_vctk_unseen_speaker":quality(vtval,baseline),
            "mixed_on_lj_validation":quality(ljval,trained),
            "mixed_on_vctk_unseen_speaker":quality(vtval,trained)
        },
        "rights_note":"LJ Speech public domain; VCTK CC BY 4.0 attribution applies to training source and derived acoustic model. No raw samples bundled.",
        "manifest_sha256":{
            "ljspeech":sha256((lj/"manifest.json").read_bytes()).hexdigest(),
            "vctk":sha256((vt/"manifest.json").read_bytes()).hexdigest()
        }
    }
    out.with_suffix(".json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
