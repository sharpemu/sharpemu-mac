#!/usr/bin/env bash
# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
#
# Usage: build.sh [-o OUT_DIR] [guest ...] [-- extra clang flags e.g. -DWORKERS=13 -DDURATION_S=20]
# Builds PS5 executable images of the guests (e_type 0xFE10, OSABI 9 / ABI version 2, imports named NID#lib#module,
# DT_SCE_* module and library entries) with host clang + ld.lld + llvm-objcopy and ps5-image.py. With no guest names
# builds all of them: jobpool scream wakeping sleeplat baseline agcbuild tbbburst gpuflip.
# Output: OUT_DIR/<guest>.bin  (default OUT_DIR=../../artifacts/synth-guests next to this directory's repo root).
# Tools are taken from PATH, then from Homebrew's llvm / lld (macOS ships none of ld.lld, llvm-objcopy); CLANG,
# LLVM_OBJCOPY and OBJDUMP override them.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${SYNTH_OUT:-$(cd "$here/../.." && pwd)/artifacts/synth-guests}
guests=()
while [[ $# -gt 0 ]]; do
  case $1 in
    -o) out=$2; shift 2 ;;
    --) shift; break ;;
    *) guests+=("$1"); shift ;;
  esac
done
extra=("$@")
[[ ${#guests[@]} -gt 0 ]] || guests=(jobpool scream wakeping sleeplat baseline agcbuild tbbburst gpuflip)

# find_tool NAME: NAME on PATH, else from Homebrew's llvm or lld keg (Apple silicon or Intel prefix).
find_tool() {
  local d
  if command -v "$1" >/dev/null 2>&1; then command -v "$1"; return; fi
  for d in /opt/homebrew/opt/llvm/bin /opt/homebrew/opt/lld/bin /usr/local/opt/llvm/bin /usr/local/opt/lld/bin; do
    [[ -x $d/$1 ]] && { echo "$d/$1"; return; }
  done
  echo "build.sh: $1 not found (brew install llvm lld, or put it on PATH)" >&2
  exit 2
}
cc=${CLANG:-$(find_tool clang)}
objcopy=${LLVM_OBJCOPY:-$(find_tool llvm-objcopy)}
lld=$(find_tool ld.lld)
# check-shapes.py reads OBJDUMP; it runs on the image as lld wrote it, before ps5-image.py finish.
export OBJDUMP=${OBJDUMP:-$(find_tool llvm-objdump 2>/dev/null || find_tool objdump)}

mkdir -p "$out"
work=$(mktemp -d "${TMPDIR:-/tmp}/synth-guests.XXXXXX")
trap 'rm -rf "$work"' EXIT
for g in "${guests[@]}"; do
  src="$here/$g.c"
  [[ -f $src ]] || { echo "no such guest: $g" >&2; exit 2; }
  # -fasynchronous-unwind-tables + --eh-frame-hdr: SharpEmu finds function boundaries (for the spin-nap and
  # red-zone patchers) through .eh_frame_hdr, exactly like a real title. -O2 keeps the C-side loop shapes realistic.
  # ${extra[@]+...}: bash 3.2 (macOS) treats an empty array as unbound under set -u.
  rm -f "$work"/*.o "$work"/*.bin
  for f in "$src" "$here/common.c"; do
    "$cc" -target x86_64-unknown-linux-gnu -O2 -fPIC -ffreestanding -fno-stack-protector -fno-builtin \
      -fasynchronous-unwind-tables -Wall -Wextra -Wno-unused-function -Wno-constant-logical-operand \
      ${extra[@]+"${extra[@]}"} -c "$f" -o "$work/$(basename "$f" .c).o"
  done
  # Imports get their PS5 names (NID#lib#module) in the objects; ps5-image.py fails the build on an undefined symbol
  # that is not a known NID (a compiler helper such as __udivti3 would be an import no library exports).
  placeholders=$(python3 "$here/ps5-image.py" prelink --objcopy "$objcopy" --soname "$g" "$work/$g.o" "$work/common.o")
  # shellcheck disable=SC2086 # placeholders is a list of -Wl flags without spaces or glob characters
  "$cc" -target x86_64-unknown-linux-gnu -nostdlib -shared --ld-path="$lld" \
    -Wl,-e,_start -Wl,-z,now -Wl,-z,norelro -Wl,--hash-style=sysv -Wl,-z,max-page-size=0x1000 \
    -Wl,-z,common-page-size=0x1000 -Wl,--no-rosegment -Wl,--eh-frame-hdr -Wl,--unresolved-symbols=ignore-all \
    $placeholders "$work/$g.o" "$work/common.o" -o "$work/$g.bin"
  if [[ $g == jobpool ]]; then python3 "$here/check-shapes.py" "$work/$g.bin" --expect-jobpool >/dev/null || { echo "jobpool loop shapes drifted; run check-shapes.py" >&2; exit 1; }; fi
  # PS5 executable: e_type 0xFE10, OSABI 9 (FreeBSD), ABI version 2 (SharpEmu loads it as Gen5 at 0x800000000) and
  # the DT_SCE_* module/library entries. Only a finished image reaches OUT_DIR.
  python3 "$here/ps5-image.py" finish "$work/$g.bin"
  mv -f "$work/$g.bin" "$out/$g.bin"
  echo "built $out/$g.bin"
done
