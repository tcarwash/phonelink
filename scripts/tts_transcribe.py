"""Local faster-whisper transcription for authorized voice recordings.

The model downloads pretrained weights on first use; microphone audio
remains local. Draft ASR transcripts require human approval.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path

def group_words(words,max_seconds=10.0):
    phrases=[];current=[]
    for w in words:
        if not w["text"].strip():continue
        if current and (
            w["end"] - current[0]["start"] > max_seconds or
            (w["start"] - current[0]["start"]>=3 and
             current[-1]["text"].rstrip().endswith((".", "?", "!")))
        ):
            phrases.append({
                "start":max(0,current[0]["start"]-.12),
                "end":current[-1]["end"]+.15,
                "text":"".join(x["text"] for x in current).strip()
            })
            current=[]
        current.append(w)
    if current:phrases.append({
        "start":max(0,current[0]["start"]-.12),
        "end":current[-1]["end"]+.15,
        "text":"".join(x["text"] for x in current).strip()
    })
    return phrases

def transcribe(path,engine):
    chunks,info=engine.transcribe(
        str(path),language="en",beam_size=3,word_timestamps=True,
        vad_filter=True,vad_parameters={"min_silence_duration_ms":450},
        condition_on_previous_text=False,
    )
    words=[]
    for segment in chunks:
        if segment.words:
            for w in segment.words:
                if w.start is not None and w.end is not None:
                    words.append({"start":float(w.start),"end":float(w.end),"text":w.word})
        elif segment.text.strip():
            words.append({"start":float(segment.start),"end":float(segment.end),
                          "text":" "+segment.text.strip()})
    return group_words(words)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("wav",type=Path,nargs="+")
    p.add_argument("--model",default="base.en")
    args=p.parse_args()
    if any(not x.is_file() for x in args.wav):p.error("WAV not found")
    from faster_whisper import WhisperModel
    engine=WhisperModel(args.model,device="cpu",compute_type="int8",cpu_threads=4)
    outputs=[]
    for index,path in enumerate(args.wav):
        print(f"Transcribing {index+1}/{len(args.wav)}",file=sys.stderr,flush=True)
        outputs.append(transcribe(path,engine))
    json.dump({"recordings":outputs,"asr_model":args.model,"review_required":True},sys.stdout)
    sys.stdout.write("\n")

if __name__=="__main__":
    main()
