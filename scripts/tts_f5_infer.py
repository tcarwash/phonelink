"""F5-TTS synthesis subprocess. Reads trusted JSON on stdin; called by local server."""
import json,sys
from pathlib import Path
from phonelink.f5_audio_compat import install_pcm_wav_backend

# TorchAudio 2.9 delegates reads to a CUDA-linked TorchCodec wheel on Linux.
# Phonelink references are approved PCM WAV, handled safely via SoundFile.
install_pcm_wav_backend()
from f5_tts.api import F5TTS

def main():
    spec=json.load(sys.stdin)
    checkpoint=spec.get("checkpoint","")
    engine=F5TTS(model="F5TTS_v1_Base",ckpt_file=checkpoint)
    out=Path(spec["output"])
    out.parent.mkdir(parents=True,exist_ok=True)
    engine.infer(ref_file=spec["reference_audio"],
                 ref_text=spec["reference_text"],
                 gen_text=spec["generation_text"],
                 nfe_step=16,file_wave=str(out))
    if not out.is_file():raise RuntimeError("No generated WAV")
    print(json.dumps({"output":str(out),"bytes":out.stat().st_size}))

if __name__=="__main__":main()
