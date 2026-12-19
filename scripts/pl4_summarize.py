"""Summarize pl4_loss_sweep.py reports: SNR thresholds per mode/scheme/channel.

Threshold = lowest swept SNR at which at least --complete of utterances
arrive whole, and every higher swept SNR also meets it (so a lucky low
point doesn't count). Prints a Markdown table.

    python3 scripts/pl4_summarize.py demo/pl4/sweep2-*.json
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--complete", type=float, default=0.9)
    args = ap.parse_args(argv)

    table = defaultdict(dict)   # (mode, scheme) -> channel -> text
    air = {}
    channels: list[str] = []
    meta = set()
    for path in args.reports:
        rep = json.load(open(path))
        meta.add((rep["data2g_commit"], rep["phonelink_commit"], rep["snr_convention"]))
        by = defaultdict(list)
        for r in rep["rows"]:
            by[(r["scheme"], r["channel"])].append(r)
            air.setdefault((rep["mode"], r["scheme"]), []).append(r["air_per_speech_s"])
        for (scheme, ch), rows in by.items():
            if ch not in channels:
                channels.append(ch)
            rows.sort(key=lambda r: r["snr_db"])
            threshold = None
            for i, r in enumerate(rows):
                if all(x["complete"] >= args.complete for x in rows[i:]):
                    threshold = r
                    break
            if threshold is None:
                text = f"> {rows[-1]['snr_db']:g}"
            elif threshold is rows[0]:
                text = f"<= {threshold['snr_db']:g}"
            else:
                text = f"{threshold['snr_db']:g}"
            table[(rep["mode"], scheme)][ch] = text

    print(f"SNR (dB) where >= {args.complete:.0%} of utterances arrive complete; "
          f"air = airtime per second of speech")
    for m in sorted(meta):
        print(f"Data2G {m[0]}, phonelink {m[1]}, {m[2]}")
    print()
    print("| Mode | Scheme | " + " | ".join(channels) + " | air |")
    print("|---|---|" + "---|" * len(channels) + "---|")
    for (mode, scheme), cells in sorted(table.items()):
        a = air[(mode, scheme)]
        print(f"| {mode} | {scheme} | " + " | ".join(cells.get(c, "") for c in channels)
              + f" | {sum(a) / len(a):.2f} |")


if __name__ == "__main__":
    main()
