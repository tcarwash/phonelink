"""Generate reusable, self-contained blind listening test sets for Cantus.

Outputs a single standalone HTML file with embedded base64 WAV audio, replay
counting, speech-likeness rating (1-3), blind-until-end callsign scoring,
and one-click JSON export (including partial sessions).
"""
import argparse
import base64
import io
import json
import random
from pathlib import Path
import numpy as np
from scipy.io import wavfile

from ab import FS, BW, band, build, extract, read_wav
from chirp_event import components as chirp_components
from coded_event import render as render_coded
from landmark_tx import components_poly
from formant_v2 import extract_v2
from phonetic_landmark16 import render_phonetic_neg
from phon16_f2 import extract_joint_smooth, render_phon16_weighted
from copy_channel import apply_iq

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cantus Blind Test Set — __TITLE__</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 780px; margin: 24px auto; padding: 0 16px; background: #111; color: #eee; }
  h1 { font-size: 1.35rem; margin-bottom: 4px; }
  .sub { color: #999; font-size: 0.9rem; margin-bottom: 18px; }
  .card { background: #1b1b1e; border: 1px solid #333; border-radius: 10px; padding: 18px; margin-bottom: 16px; }
  button { background: #2d6cdf; color: #fff; border: none; border-radius: 6px; padding: 9px 15px; font-size: 0.95rem; cursor: pointer; margin-right: 8px; }
  button.sec { background: #333; }
  button:disabled { opacity: 0.4; cursor: default; }
  input[type=text] { background: #0e0e10; color: #fff; border: 1px solid #444; border-radius: 6px; padding: 9px 12px; font-size: 1.1rem; width: 220px; text-transform: uppercase; letter-spacing: 0.08em; }
  .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 12px; }
  .pill { display: inline-block; padding: 3px 9px; border-radius: 99px; background: #26262a; font-size: 0.8rem; color: #ccc; }
  table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 0.88rem; }
  th, td { border-bottom: 1px solid #333; padding: 6px 8px; text-align: left; }
  th { color: #aaa; }
  .ok { color: #5ce07f; }
  .bad { color: #ff7b7b; }
</style>
</head>
<body>
<h1>Cantus Blind Test Set: __TITLE__</h1>
<div class="sub">__TOTAL__ randomized blind trials • Embedded offline audio • No labels revealed until you finish or click End &amp; Score.</div>

<div id="stage" class="card">
  <div class="row" style="margin-top:0; justify-content:space-between;">
    <div><span id="prog" class="pill">Trial 1 / __TOTAL__</span> <span id="plays" class="pill">Plays: 0</span></div>
    <button id="export-btn" class="sec" type="button">Export JSON</button>
  </div>
  <div class="row">
    <button id="play-btn" type="button">▶ Play clip</button>
    <audio id="audio" preload="auto"></audio>
  </div>
  <div class="row">
    <input id="ans" type="text" placeholder="CALLSIGN" autocomplete="off" spellcheck="false">
    <span style="color:#aaa;font-size:0.85rem;">Speech-like?</span>
    <select id="sl" style="background:#0e0e10;color:#fff;border:1px solid #444;border-radius:6px;padding:7px;">
      <option value="">(skip)</option>
      <option value="1">1 — Not speech-like</option>
      <option value="2">2 — Mixed / partly</option>
      <option value="3">3 — Mostly speech</option>
    </select>
  </div>
  <div class="row">
    <button id="submit-btn" type="button">Submit &amp; Next</button>
    <button id="cant-btn" class="sec" type="button">Can't copy</button>
    <button id="end-btn" class="sec" type="button">End &amp; Score</button>
  </div>
</div>

<div id="results" class="card" hidden>
  <h2 style="margin-top:0;font-size:1.15rem;">Session Results</h2>
  <div id="save-status" class="pill" style="margin-bottom:10px;">Saving to server…</div>
  <div id="summary-table"></div>
  <div class="row" style="margin-top:14px;">
    <button id="export-final" type="button">Export Results JSON</button>
  </div>
</div>

<script>
const SET_NAME = __SET_NAME__;
const TRIALS = __TRIALS_JSON__;
let idx = 0;
let curPlays = 0;
const results = [];
const audio = document.getElementById("audio");
const prog = document.getElementById("prog");
const playsEl = document.getElementById("plays");
const ansEl = document.getElementById("ans");
const slEl = document.getElementById("sl");

function norm(s) { return (s || "").toUpperCase().replace(/[^A-Z0-9]/g, ""); }
function editDist(a, b) {
  const dp = Array.from({length: a.length + 1}, (_, i) => [i]);
  for (let j = 1; j <= b.length; j++) dp[0][j] = j;
  for (let i = 1; i <= a.length; i++) {
    for (let j = 1; j <= b.length; j++) {
      dp[i][j] = Math.min(dp[i-1][j] + 1, dp[i][j-1] + 1, dp[i-1][j-1] + (a[i-1] === b[j-1] ? 0 : 1));
    }
  }
  return dp[a.length][b.length];
}
function loadTrial() {
  if (idx >= TRIALS.length) { showResults(); return; }
  const t = TRIALS[idx];
  audio.src = "data:audio/wav;base64," + t.wav_b64;
  curPlays = 0;
  prog.textContent = "Trial " + (idx + 1) + " / " + TRIALS.length;
  playsEl.textContent = "Plays: 0";
  ansEl.value = "";
  slEl.value = "";
  ansEl.focus();
  audio.currentTime = 0;
  const p = audio.play();
  if (p && p.then) {
    p.then(() => { curPlays += 1; playsEl.textContent = "Plays: " + curPlays; }).catch(() => {});
  }
}
document.getElementById("play-btn").onclick = () => {
  audio.currentTime = 0;
  audio.play();
  curPlays += 1;
  playsEl.textContent = "Plays: " + curPlays;
};
function submitTrial(cantCopy = false) {
  const t = TRIALS[idx];
  const hyp = cantCopy ? "" : norm(ansEl.value);
  const ref = norm(t.call);
  const err = editDist(ref, hyp);
  results.push({
    index: idx,
    mode: t.mode,
    channel: t.channel,
    snr: t.snr,
    voice: t.voice,
    call: ref,
    answer: hyp,
    cant_copy: !!cantCopy,
    exact: !cantCopy && hyp === ref,
    char_errors: err,
    ref_chars: ref.length,
    plays: curPlays,
    speechlike: slEl.value ? Number(slEl.value) : null,
  });
  idx += 1;
  loadTrial();
}
document.getElementById("submit-btn").onclick = () => submitTrial(false);
document.getElementById("cant-btn").onclick = () => submitTrial(true);
ansEl.addEventListener("keydown", e => { if (e.key === "Enter") submitTrial(false); });
document.getElementById("end-btn").onclick = showResults;

let savedToServer = false;
function buildPayload() {
  return { set_name: SET_NAME, answered: results.length, total: TRIALS.length, finished_at: new Date().toISOString(), results };
}
function saveToServer() {
  const el = document.getElementById("save-status");
  if (!el || results.length === 0) return;
  if (location.protocol !== "http:" && location.protocol !== "https:") {
    el.textContent = "Offline file — use Export Results JSON";
    return;
  }
  el.textContent = "Saving to server…";
  fetch("/api/sets/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(buildPayload()),
  })
    .then(r => r.ok ? r.json() : Promise.reject(new Error("HTTP " + r.status)))
    .then(d => { savedToServer = true; el.textContent = "Saved to server: " + (d.file || "ok"); el.className = "pill ok"; })
    .catch(() => { el.textContent = "Server save failed — use Export Results JSON"; el.className = "pill bad"; });
}
function exportJson() {
  const payload = buildPayload();
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "cantus-" + SET_NAME + "-" + new Date().toISOString().replace(/[:.]/g, "-") + ".json";
  a.click();
}
document.getElementById("export-btn").onclick = exportJson;
document.getElementById("export-final").onclick = exportJson;

function showResults() {
  document.getElementById("stage").hidden = true;
  document.getElementById("results").hidden = false;
  saveToServer();
  const groups = {};
  for (const r of results) {
    const cond = r.snr === null ? r.channel : (r.channel + ":" + r.snr);
    const k = r.mode + " | " + cond;
    if (!groups[k]) groups[k] = { mode: r.mode, cond, n: 0, exact: 0, err: 0, ref: 0, plays: 0, sl: [] };
    const g = groups[k];
    g.n += 1; if (r.exact) g.exact += 1; g.err += r.char_errors; g.ref += r.ref_chars; g.plays += r.plays;
    if (r.speechlike !== null) g.sl.push(r.speechlike);
  }
  let html = "<table><tr><th>Mode</th><th>Channel</th><th>Exact</th><th>Char Acc</th><th>Avg Plays</th><th>Avg Speech-like</th></tr>";
  for (const g of Object.values(groups).sort((a, b) => (a.mode + a.cond).localeCompare(b.mode + b.cond))) {
    const acc = Math.max(0, g.ref - g.err);
    const pct = g.ref ? (100 * acc / g.ref).toFixed(0) + "%" : "—";
    const sl = g.sl.length ? (g.sl.reduce((a, b) => a + b, 0) / g.sl.length).toFixed(1) : "—";
    html += `<tr><td>${g.mode}</td><td>${g.cond}</td><td>${g.exact}/${g.n}</td><td>${acc}/${g.ref} (${pct})</td><td>${(g.plays/g.n).toFixed(1)}</td><td>${sl}</td></tr>`;
  }
  html += "</table>";
  document.getElementById("summary-table").innerHTML = html;
}
loadTrial();
</script>
</body>
</html>
"""


def wav_to_b64(audio: np.ndarray) -> str:
    y = np.asarray(audio, dtype=np.float64)
    y = y / max(float(np.max(np.abs(y))), 1e-9) * 0.85
    pcm = np.clip(np.round(y * 32767.0), -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    wavfile.write(buf, FS, pcm)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_tx(x, f, mode: str) -> np.ndarray:
    if mode == "ssb":
        z, _ = build(x, "ssb", f)
    elif mode == "f12_eq":
        z, _ = build(x, "f12_eq", f)
    elif mode == "f12_chirp75":
        c, k, _ = chirp_components(x, f, 0.75)
        z = c + k
    elif mode == "f12_poly75":
        c, k, _ = components_poly(x, f, 0.75)
        z = c + k
    elif mode == "f12_poly_soft":
        c, k, _ = components_poly(x, f, 0.55)
        z = c + k
    elif mode == "f12_poly64":
        c, k, _ = components_poly(x, f, 0.75, full64=True)
        z = c + k
    elif mode == "f12_code_event":
        z, _ = render_coded(x, mode, f)
    elif mode == "f12_neg_phon16":
        z, _ = render_phonetic_neg(x, f, budget=0.75, use_neg_space=True)
    elif mode == "f12_phon16":
        z, _ = render_phonetic_neg(x, f, budget=0.75, use_neg_space=False)
    elif mode == "f12_phon16_v2":
        z, _ = render_phonetic_neg(x, extract_v2(x), budget=0.75, use_neg_space=False)
    elif mode == "f12_eq_v2":
        z, _ = build(x, "f12_eq", extract_v2(x))
    elif mode == "f12_phon16_30_70":
        z, _ = render_phon16_weighted(x, f, w1=0.30, w2=0.70, budget=0.75)
    elif mode == "f12_phon16_20_80":
        z, _ = render_phon16_weighted(x, f, w1=0.20, w2=0.80, budget=0.75)
    elif mode == "f12_phon16_jsmooth_30_70":
        z, _ = render_phon16_weighted(x, extract_joint_smooth(x), w1=0.30, w2=0.70, budget=0.75)
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    z = band(z)
    return z / max(float(np.max(np.abs(z))), 1e-12)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="landmark-ab-v1")
    p.add_argument("--title", default="SSB vs F1/F2 vs Chirp75 vs Poly75")
    p.add_argument("--manifest", type=Path, default=Path("demo/cantus/natural-nato-v1/manifest.json"))
    p.add_argument("--out", type=Path, default=Path("demo/cantus/sets/landmark-ab-v1"))
    p.add_argument("--modes", default="ssb,f12_eq,f12_chirp75,f12_poly75")
    p.add_argument("--seed", type=int, default=20261227)
    a = p.parse_args()

    rng = random.Random(a.seed)
    d = json.loads(a.manifest.read_text())
    pool = [r for r in d["heldout_test"] if r.get("kind", "connected") == "connected"]
    if len(pool) < 24:
        pool = d["heldout_test"]
    modes = tuple(m.strip() for m in a.modes.split(",") if m.strip())
    conds = (("clean", None), ("awgn", 0), ("qrm1", 0))
    cells = [(m, ch, snr) for m in modes for ch, snr in conds]  # 12 cells x 2 = 24 trials
    cells = cells * 2
    rng.shuffle(pool)
    selected = pool[:len(cells)]

    trials = []
    manifest_rows = []
    for i, ((mode, ch, snr), row) in enumerate(zip(cells, selected)):
        x = read_wav(row["path"])
        f = extract(x)
        tx = render_tx(x, f, mode)
        rf_seed = a.seed + i * 17
        rx = tx if ch == "clean" else apply_iq(tx, FS, ch, snr_db=snr, noise_bw_hz=BW, signal_power=1.0, seed=rf_seed)
        audio = band(rx).real
        call = row.get("label") or row.get("call")
        trials.append({
            "mode": mode,
            "channel": ch,
            "snr": snr,
            "voice": row.get("voice", "unknown"),
            "call": call,
            "wav_b64": wav_to_b64(audio),
        })
        manifest_rows.append({"index": i, "mode": mode, "channel": ch, "snr": snr, "voice": row.get("voice"), "call": call, "seed": rf_seed})

    rng.shuffle(trials)
    a.out.mkdir(parents=True, exist_ok=True)
    html = (
        HTML_TEMPLATE
        .replace("__TITLE__", a.title)
        .replace("__TOTAL__", str(len(trials)))
        .replace("__SET_NAME__", json.dumps(a.name))
        .replace("__TRIALS_JSON__", json.dumps(trials))
    )
    (a.out / "index.html").write_text(html)
    (a.out / "manifest.json").write_text(json.dumps({"name": a.name, "title": a.title, "seed": a.seed, "trials": manifest_rows}, indent=2))
    print(f"Wrote {a.out / 'index.html'} ({len(trials)} trials, {len(html)/1024:.0f} KB)")


if __name__ == "__main__":
    main()
