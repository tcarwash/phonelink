"""Versioned one-byte phoneme token dictionary, with lossless escape fallback."""
from __future__ import annotations
import hashlib
import json
from importlib.resources import files
from functools import lru_cache


@lru_cache(maxsize=1)
def tokens() -> tuple[str, ...]:
    path = files("phonelink").joinpath("data/tokens.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not (0 < len(data) <= 254) or len(set(data)) != len(data):
        raise ValueError("invalid codebook")
    if any(not t or not isinstance(t, str) or len(t.encode("ascii")) > 64 for t in data):
        raise ValueError("invalid codebook token")
    return tuple(data)


def codebook_tag() -> int:
    raw = json.dumps(tokens(), ensure_ascii=True, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:2], "big")


@lru_cache(maxsize=1)
def _indices():
    ts = tokens()
    by_first: dict[str, list[tuple[str, int]]] = {}
    for idx, token in enumerate(ts, start=1):
        by_first.setdefault(token[0], []).append((token, idx))
    for options in by_first.values():
        options.sort(key=lambda pair: (-len(pair[0]), pair[1]))
    return by_first


def encode(phones: str) -> bytes:
    """Greedy longest-token match. 0 = escaped ASCII byte (not a phoneme ID)."""
    if not phones.isascii():
        raise ValueError("eSpeak phoneme wire representation must be ASCII")
    result = bytearray()
    pos = 0
    mapping = _indices()
    while pos < len(phones):
        choice = next(((part, idx) for part, idx in mapping.get(phones[pos], ())
                       if phones.startswith(part, pos)), None)
        if choice:
            part, idx = choice
            result.append(idx)
            pos += len(part)
        else:
            result.extend((0, ord(phones[pos])))
            pos += 1
    return bytes(result)


def decode(data: bytes) -> str:
    ts = tokens()
    out: list[str] = []
    pos = 0
    while pos < len(data):
        idx = data[pos]
        pos += 1
        if idx == 0:
            if pos >= len(data):
                raise ValueError("truncated literal escape")
            out.append(chr(data[pos]))
            pos += 1
        elif idx <= len(ts):
            out.append(ts[idx - 1])
        else:
            raise ValueError(f"invalid phoneme token {idx}")
    return "".join(out)
