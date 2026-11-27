/* Generated frozen Phonelink wire-version 1 codebook, MIT license.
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
