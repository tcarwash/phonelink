# Guided voice enrollment workbench

Phonelink now defaults to a **small enrollment flow** rather than showing
68 tasks at once.

## Three stages

1. **Core:** Just **three paragraphs (~174 words)**, usually **60–90
   seconds** at a natural pace. It includes conversational speech, radio
   phrases, numbers, some phonetic contrasts, fillers, and intonation.
   A *single kept take* of at least **50 seconds** marks the core collection
   milestone complete. A shorter take can still be saved and exported.
   The browser stops core recordings at **3 minutes**.
2. **Refinements:** Four **suggested** short prompts (~15–25 seconds each),
   targeting callsigns, vowels/accent, hesitations, and question/emotion
   patterns. Four additional short prompts are available as optional extras.
   The four suggested prompts appear first. None of these is mandatory.
3. **Advanced:** The *original* 68 research prompts remain intact and
   selectable by category, for targeted data collection as the codec
   improves. No existing recordings or prompt IDs were changed.

Core completion is an operational collection guideline, **not a guarantee
of a realistic voice clone** or proof of high-quality speech-synthesis
training. A generalized acoustic tokenizer needs a diverse, consenting
multi-speaker dataset and separate evaluation recordings.

## Run

On the development desktop:

```sh
cd /storage5/dev/phonelink
python3 -m phonelink.workbench --host 127.0.0.1 --port 5087
```

Open **http://127.0.0.1:5087/** on that workstation. To access from a
browser on another machine, create an SSH tunnel:

```sh
ssh -L 5087:127.0.0.1:5087 user@workstation
```

Then open the same localhost URL in that machine's browser. The service
intentionally refuses to bind an untrusted LAN address. Do **not** expose
it directly on the Internet or via a public HTTP reverse proxy.

## Recording workflow

1. Enter the speaker's callsign, optional microphone/session notes and
   explicitly confirm the speaker has authorized recording.
2. The **Core** tab opens by default. Start recording, read the complete
   passage naturally, stop, then listen to the preview.
3. Save or discard the preview. Recording can be retried any number of
   times; only a *kept* qualifying core take counts. You can also mark a
   stored take rejected or permanently delete it.
4. Switch to **Refine** for optional short samples, or **Advanced** to
   use the older library. Sessions automatically resume using the local
   session ID; old sessions and previous advanced takes remain accessible.
5. Export a ZIP at **any time**, even if core enrollment is incomplete.
   Exports include a JSON manifest listing prompt labels, review statuses,
   audio diagnostics, and core/refinement completeness, plus every
   remaining take as three WAV variants.

## Technical details

- The browser uses an AudioWorklet capturing mono PCM, saved as 16-bit
  uncompressed WAV. Microphone echo cancellation, automatic gain control
  and noise suppression are *requested off*, although audio drivers may
  still apply processing independently.
- Original audio is kept at the browser AudioContext sample rate; FFmpeg
  creates separate **16 kHz and 8 kHz** mono WAVs.
- Core: 3-minute UI cap (to avoid accidental extra-long recordings), while
  the server retains a 305-second safety ceiling for compatibility with
  recordings captured using previous versions; 64 MiB maximum HTTP body.
  Optional/advanced: 90-second cap each.
- Sample rate accepted by the server: 8–96 kHz. At 48 kHz mono PCM,
  five minutes occupy about 28.8 MB before the smaller derived WAVs.
- The local directory `./datasets/` is Git-ignored and private
  (0700 directory, 0600 files). Callsign is session identity metadata,
  **not** an acoustic vocoder token. No automatic model training, voice
  cloning, upload, publishing, or Data2G transmission is performed.

Keep held-out recordings to assess new or unseen speech. Do not evaluate
on the same source clips used to train a codebook. For voice profiles,
operators should control enrollment, publication, revocation and caching.
