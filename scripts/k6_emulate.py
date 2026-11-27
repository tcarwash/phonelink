#!/usr/bin/env python3
"""Execute actual Cortex-M0 Phonelink decoder ELF under Unicorn.

This uses the same CPU engine as Flux's K6 firmware emulator, but not the
whole K6 board or peripherals. Do NOT equate CPU simulation with RF success.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import struct

from unicorn import Uc, UC_ARCH_ARM, UC_MODE_THUMB, UC_MODE_MCLASS, UC_HOOK_CODE
from unicorn.arm_const import (
    UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2, UC_ARM_REG_R3,
    UC_ARM_REG_SP, UC_ARM_REG_LR,
)
from phonelink import wire

FLASH = 0x08000000
SRAM = 0x20000000
FRAME = SRAM + 0x100
OUTPUT = SRAM + 0x1000
SEQ = SRAM + 0x4000
UTT = SRAM + 0x4004
FLAGS = SRAM + 0x4008
STOP = FLASH + 0x1F000
STACK = SRAM + 0xFF00


def load_elf(mu, filename: str):
    raw = Path(filename).read_bytes()
    ident = raw[:16]
    if ident[:4] != b"\x7fELF" or ident[4] != 1 or ident[5] != 1:
        raise ValueError("need a little-endian 32-bit ARM ELF")
    hdr = struct.unpack_from("<HHIIIIIHHHHHH", raw, 16)
    entry, phoff, phentsize, phnum = hdr[3], hdr[4], hdr[8], hdr[9]
    for i in range(phnum):
        pt = struct.unpack_from("<IIIIIIII", raw, phoff+i*phentsize)
        typ, offset, vaddr, paddr, filesz, memsz, flags, align = pt
        if typ != 1:
            continue
        if not (FLASH <= vaddr and vaddr + memsz <= FLASH + 0x20000):
            # ELF toolchain emits an extra header-only PT_LOAD at 0x10000.
            # It contains no instructions or dictionary data.
            continue
        mu.mem_write(vaddr, raw[offset:offset+filesz])
        if memsz > filesz:
            mu.mem_write(vaddr+filesz, b"\0"*(memsz-filesz))
    return entry


def run(elf: str, packet: bytes):
    if len(packet) > 255:
        raise ValueError("packet too large for SRAM fixture")
    mu = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS)
    mu.mem_map(FLASH, 0x20000)
    mu.mem_map(SRAM, 0x10000)
    entry = load_elf(mu, elf)
    mu.mem_write(FRAME, packet)
    mu.mem_write(STOP, b"\x00\xbe")
    sp = STACK - 16
    mu.mem_write(sp, struct.pack("<III", SEQ, UTT, FLAGS))
    mu.reg_write(UC_ARM_REG_R0, FRAME)
    mu.reg_write(UC_ARM_REG_R1, len(packet))
    mu.reg_write(UC_ARM_REG_R2, OUTPUT)
    mu.reg_write(UC_ARM_REG_R3, 1024)
    mu.reg_write(UC_ARM_REG_SP, sp)
    mu.reg_write(UC_ARM_REG_LR, STOP | 1)
    cycles = [0]
    stopped = [False]

    def tick(_uc, addr, _size, _data):
        if addr == STOP:
            stopped[0] = True
            _uc.emu_stop()
        else:
            cycles[0] += 1

    mu.hook_add(UC_HOOK_CODE, tick)
    mu.emu_start(entry | 1, STOP | 1, count=1000000)
    if not stopped[0]:
        raise RuntimeError("decoder failed to return before instruction limit")
    signed_result = mu.reg_read(UC_ARM_REG_R0)
    if signed_result >= 0x80000000:
        signed_result -= 0x100000000
    rendered = bytes(mu.mem_read(OUTPUT, max(0, signed_result))).decode("ascii")
    seq = struct.unpack("<H", mu.mem_read(SEQ, 2))[0]
    utterance = struct.unpack("<H", mu.mem_read(UTT, 2))[0]
    flags = bytes(mu.mem_read(FLAGS, 1))[0]
    return {"status": signed_result, "phonemes": rendered, "seq": seq,
            "utterance": utterance, "flags": flags,
            "thumb_instructions": cycles[0], "model": "Cortex-M0 Unicorn; no peripherals"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--elf", default="build/k6/phonelink_codec.elf")
    ap.add_argument("--text", default="s,i:kj'u: DIs Iz 'ag s'Ev@n s'u:")
    args = ap.parse_args()
    frame = wire.packetize(args.text)[0]
    result = run(args.elf, frame)
    if result["phonemes"] != args.text or result["status"] != len(args.text):
        raise RuntimeError(f"K6-class emulation mismatch: {result}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
