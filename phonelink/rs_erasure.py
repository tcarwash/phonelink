"""Systematic Reed-Solomon erasure code over GF(256) for whole packets.

k data packets plus m parity packets; any k of the k+m recover all data
exactly. Packets are byte strings; shorter data packets are zero padded to
the parity length. Parity row for packet index ``r`` (r >= k) uses the
Cauchy coefficients 1/(r XOR i), so every k x k submatrix of the generator
is invertible (MDS). Erasures only: no error detection or correction; the
transport (Data2G codeword CRC) is responsible for discarding corrupt
packets.
"""
from __future__ import annotations

import numpy as np

MAX_PACKETS = 256

_EXP = np.zeros(512, dtype=np.uint8)
_LOG = np.zeros(256, dtype=np.int32)
_x = 1
for _i in range(255):
    _EXP[_i] = _x
    _LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
_EXP[255:510] = _EXP[:255]


def _mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return int(_EXP[_LOG[a] + _LOG[b]])


def _inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("zero has no inverse in GF(256)")
    return int(_EXP[255 - _LOG[a]])


def _scale(c: int, row: np.ndarray) -> np.ndarray:
    if c == 0:
        return np.zeros_like(row)
    out = _EXP[_LOG[row] + _LOG[c]]
    out[row == 0] = 0
    return out


def coefficient(row: int, col: int) -> int:
    """Generator coefficient for parity packet index ``row`` and data ``col``."""
    if row <= col:
        raise ValueError("parity row index must exceed every data index")
    return _inv(row ^ col)


def encode(data: list[bytes], parity: int) -> list[bytes]:
    """Return ``parity`` parity packets for the given data packets."""
    k = len(data)
    if k < 1:
        raise ValueError("at least one data packet required")
    if parity < 0 or k + parity > MAX_PACKETS:
        raise ValueError(f"k + parity must be at most {MAX_PACKETS}")
    if parity == 0:
        return []
    length = max(len(d) for d in data)
    rows = [np.frombuffer(bytes(d).ljust(length, b"\0"), dtype=np.uint8) for d in data]
    out = []
    for j in range(parity):
        index = k + j
        acc = np.zeros(length, dtype=np.uint8)
        for i, row in enumerate(rows):
            acc ^= _scale(coefficient(index, i), row)
        out.append(acc.tobytes())
    return out


def recover(k: int, received: dict[int, bytes]) -> list[bytes]:
    """Recover all k data packets from any k received packets.

    ``received`` maps packet index (data 0..k-1, parity k..) to bytes.
    Returned data packets are zero padded to the parity length when parity
    was needed, otherwise returned as received.
    """
    if not 1 <= k <= MAX_PACKETS:
        raise ValueError("invalid k")
    if any(not 0 <= i < MAX_PACKETS for i in received):
        raise ValueError("packet index out of range")
    if all(i in received for i in range(k)):
        return [bytes(received[i]) for i in range(k)]
    if len(received) < k:
        raise ValueError(f"need {k} packets, have {len(received)}")
    parity_rows = {i: v for i, v in received.items() if i >= k}
    length = len(next(iter(parity_rows.values())))
    if any(len(v) != length for v in parity_rows.values()):
        raise ValueError("parity packets differ in length")
    if any(len(received[i]) > length for i in received if i < k):
        raise ValueError("data packet longer than parity packets")
    chosen = sorted(i for i in received if i < k) + sorted(parity_rows)
    chosen = chosen[:k]
    matrix: list[list[int]] = []
    rhs: list[np.ndarray] = []
    for index in chosen:
        if index < k:
            matrix.append([1 if c == index else 0 for c in range(k)])
        else:
            matrix.append([coefficient(index, c) for c in range(k)])
        rhs.append(np.frombuffer(bytes(received[index]).ljust(length, b"\0"),
                                 dtype=np.uint8).copy())
    for col in range(k):
        pivot = next((r for r in range(col, k) if matrix[r][col]), None)
        if pivot is None:
            raise ValueError("singular system (should not happen for MDS code)")
        matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
        rhs[col], rhs[pivot] = rhs[pivot], rhs[col]
        f = _inv(matrix[col][col])
        if f != 1:
            matrix[col] = [_mul(f, v) for v in matrix[col]]
            rhs[col] = _scale(f, rhs[col])
        for r in range(k):
            g = matrix[r][col]
            if r != col and g:
                matrix[r] = [a ^ _mul(g, b) for a, b in zip(matrix[r], matrix[col])]
                rhs[r] = rhs[r] ^ _scale(g, rhs[col])
    return [row.tobytes() for row in rhs]
