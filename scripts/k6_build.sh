#!/usr/bin/env bash
# Freestanding Cortex-M0 build size / disassembly inspection.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build/k6
clang --target=arm-none-eabi -mcpu=cortex-m0 -mthumb -Oz \
  -fno-builtin -ffreestanding -fdata-sections -ffunction-sections \
  -Wall -Wextra -Werror -c k6/phonelink_codec.c -o build/k6/phonelink_codec.o
echo "ARM object sections:"
llvm-size build/k6/phonelink_codec.o
clang --target=arm-none-eabi -mcpu=cortex-m0 -mthumb -Oz \
  -fno-builtin -ffreestanding -nostdlib -fuse-ld=lld \
  -Wl,-Ttext=0x08002000 -Wl,-e,pl_unpack \
  -o build/k6/phonelink_codec.elf k6/phonelink_codec.c
echo "Cortex-M0 function ELF linked; NOT a flashable K6 image"
llvm-size build/k6/phonelink_codec.elf
