#!/usr/bin/env python3
"""Export the frozen phoneme codebook into a freestanding Cortex-M0-safe C file."""
from pathlib import Path
from phonelink import codebook

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "k6"
HEADER = """/* Generated frozen Phonelink wire-version 1 codebook, MIT license.
 * This parses bytes into eSpeak-NG phoneme notation. It does NOT generate audio.
 * Deliberately no malloc, stdio, RTOS, libc, FPU, or global RAM buffers.
 */
#ifndef PHONELINK_CODEC_H
#define PHONELINK_CODEC_H
#include <stdint.h>
#define PL_MAX_FRAME_BYTES 268
#define PL_FRAME_OVERHEAD 13
/* Returns number of phoneme ASCII bytes written, or a negative error code.
 * Output is NOT NUL terminated. If insufficient capacity, returns -6.
 * The caller provides all storage; do not call with overlapping buffers.
 */
int pl_unpack(const uint8_t *frame, unsigned n, char *output, unsigned cap,
              uint16_t *seq, uint16_t *utterance, uint8_t *flags);
#endif
"""


def main():
    DEST.mkdir(exist_ok=True)
    (DEST / "phonelink_codec.h").write_text(HEADER)
    tokens = codebook.tokens()
    raw = b""
    offsets = []
    for token in tokens:
        offsets.append(len(raw))
        raw += token.encode("ascii") + b"\0"
    chars = ", ".join(str(b) for b in raw)
    offsets_str = ", ".join(str(x) for x in offsets)
    source = f"""/* Auto-generated: exact wire version 1 from data/tokens.json.
 * Do not hand edit. MIT licensed; independent of any radio firmware.
 */
#include "phonelink_codec.h"
static const uint8_t lexicon[] = {{{chars}}};
static const uint16_t token_offsets[] = {{{offsets_str}}};
#define TOKEN_COUNT {len(tokens)}
#define BOOK_TAG {codebook.codebook_tag()}U

static uint16_t be16(const uint8_t *p) {{
    return (uint16_t)((p[0] << 8) | p[1]);
}}
static uint16_t crc16(const uint8_t *p, unsigned n) {{
    uint16_t crc = 0xffff;
    for (unsigned i = 0; i < n; ++i) {{
        crc ^= (uint16_t)p[i] << 8;
        for (unsigned j = 0; j < 8; ++j)
            crc = (uint16_t)((crc << 1) ^ ((crc & 0x8000) ? 0x1021 : 0));
    }}
    return crc;
}}
int pl_unpack(const uint8_t *frame, unsigned n, char *output, unsigned cap,
              uint16_t *seq, uint16_t *utterance, uint8_t *flags) {{
    if (!frame || !output || !seq || !utterance || !flags) return -1;
    if (n < PL_FRAME_OVERHEAD) return -2;
    if (frame[0] != 'P' || frame[1] != 'L' || frame[2] != 1) return -3;
    const unsigned plen = frame[8];
    if (n != PL_FRAME_OVERHEAD + plen) return -2;
    if (be16(frame + 9) != BOOK_TAG) return -4;
    if (crc16(frame, n-2) != be16(frame+n-2)) return -5;
    unsigned need = 0;
    for (unsigned i=0; i<plen; ++i) {{
        uint8_t id = frame[11+i];
        if (!id) {{
            if (++i >= plen) return -7;
            ++need;
        }} else {{
            if (id > TOKEN_COUNT) return -7;
            const uint8_t *s = lexicon + token_offsets[id-1];
            while (*s++) ++need;
        }}
        if (need > cap) return -6;
    }}
    unsigned pos = 0;
    for (unsigned i=0; i<plen; ++i) {{
        uint8_t id = frame[11+i];
        if (!id) {{
            output[pos++] = (char)frame[11 + ++i];
        }} else {{
            const uint8_t *s = lexicon + token_offsets[id-1];
            while (*s) output[pos++] = (char)*s++;
        }}
    }}
    *seq = be16(frame + 4);
    *utterance = be16(frame + 6);
    *flags = frame[3];
    return (int)pos;
}}
"""
    (DEST / "phonelink_codec.c").write_text(source)
    print(f"Generated {len(raw)} codebook bytes, {len(offsets)*2} offset bytes; tag={codebook.codebook_tag():04x}")


if __name__ == "__main__":
    main()
