#!/usr/bin/env python3
"""Deterministically generate v1 token codebook from radio-text speech corpus.

The generated codebook is frozen per protocol version: never silently regenerate
with a different eSpeak voice or build after publishing packets.
"""
from collections import Counter
from pathlib import Path
import json
from phonelink.espeak import Espeak

CORPUS = [
    "CQ CQ CQ calling CQ on twenty meters. This is AG7SU.",
    "This is alpha golf seven sierra uniform calling CQ.",
    "Alpha golf seven sierra uniform, good evening.",
    "Whiskey one alpha bravo charlie, you are five nine.",
    "Your signal is five by nine with some fading.",
    "You are five seven in Washington state.",
    "My location is Vancouver Washington.",
    "My grid square is Charlie November eight five.",
    "My antenna is a dipole at thirty feet.",
    "I'm running one hundred watts.",
    "I'm running five watts portable.",
    "Please repeat your callsign.",
    "Say again your power level please.",
    "Roger roger, I copied everything.",
    "Please send a signal report.",
    "Thanks for the contact. Seventy three.",
    "Seventy three and good DX.",
    "Standing by for any station.",
    "Break break emergency traffic.",
    "Mayday mayday this is an emergency.",
    "Requesting assistance on this frequency.",
    "The weather is cloudy with rain and wind.",
    "We have a power outage at this location.",
    "Switch to eighty meters after sunset.",
    "Move up five kilohertz, please.",
    "My frequency is fourteen point two seven five megahertz.",
    "I hear some interference on the band.",
    "There is heavy static and atmospheric noise.",
    "I'm operating a portable HF station.",
    "Please slow down and repeat that.",
    "Copy the message and acknowledge.",
    "The battery is at fifty percent.",
    "Stand by for a digital transmission.",
    "Check one two three four five.",
    "Testing the microphone. One two three.",
    "This is a phoneme link radio test.",
    "North south east west.",
    "Temperature is twenty five degrees Celsius.",
    "This station is listening.",
    "I have your call correct.",
    "What is your name and your location?",
    "Thanks, your audio is perfectly readable.",
    "QRZ, anyone calling?",
    "QRM and QRN are making copy difficult.",
    "The sunspot number is increasing.",
    "The propagation has improved tonight.",
    "Battery voltage is forty eight volts.",
    "The output power is about ten watts.",
    "Signal report is four four on forty meters.",
    "We should try another frequency.",
    "Can you hear me through the noise?",
    "Your audio is breaking up, please repeat.",
]
for digit in "zero one two three four five six seven eight nine".split():
    CORPUS.extend([f"Number {digit}.", f"I copy {digit}.", f"Please repeat {digit}."])
for phonetic in "alpha bravo charlie delta echo foxtrot golf hotel india juliett kilo lima mike november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu".split():
    CORPUS.extend([f"{phonetic}.", f"This is {phonetic}.", f"Copy {phonetic}."])


def train(utterances: list[str], max_tokens: int = 254) -> list[str]:
    # All printable ASCII bytes have guaranteed one-byte representations.
    vocabulary = [chr(i) for i in range(32, 127)]
    corpus = [list(s) for s in utterances]
    while len(vocabulary) < max_tokens:
        counts = Counter(pair for line in corpus for pair in zip(line, line[1:]))
        if not counts:
            break
        pair, freq = min(counts.items(), key=lambda item: (-item[1], item[0]))
        if freq < 2:
            break
        merged = "".join(pair)
        if merged in vocabulary:
            break
        vocabulary.append(merged)
        for i, line in enumerate(corpus):
            out, pos = [], 0
            while pos < len(line):
                if pos+1 < len(line) and (line[pos], line[pos+1]) == pair:
                    out.append(merged)
                    pos += 2
                else:
                    out.append(line[pos])
                    pos += 1
            corpus[i] = out
    return vocabulary


def main():
    voice = Espeak()
    speech = [voice.phonemize(s) for s in CORPUS]
    vocab = train(speech)
    path = Path(__file__).resolve().parents[1] / "phonelink/data/tokens.json"
    path.write_text(json.dumps(vocab, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    print(f"Generated codebook: {len(vocab)} tokens: {path}")


if __name__ == "__main__":
    main()
