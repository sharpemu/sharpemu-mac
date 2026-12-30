#!/bin/bash
# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
#
# Plays recorded frames through the GPU side without the game (docs/macos/frame-replay.md) and compares arms.
#
#   scripts/macos/replay-frames.sh <recording> [option ...] [-- arm] [-- arm] ...
#
# An arm is a list of NAME=VALUE settings; HOST=<path of a SharpEmu.FrameReplay, or of a folder with one> picks another build
# (default: this checkout's Release build of tools/SharpEmu.Tools.FrameReplay).
# Without arms the recording is played as it was made. With several, they are played in turn, then in reverse (ABBA).
#
#   --rounds n          how often each arm runs (default 1, with several arms 2)
#   --loops n           passes per run (default 30; the first 14, or half of fewer, do not count: the runtime still compiles)
#   --warm-up n         how many passes do not count instead; 0 counts all, for figures taken as the least over the passes
#   --limit seconds     how long one run may take (default 280, at most 300): it is ended then, and counts as failed
#   --out folder        logs, pictures and dumps (default artifacts/replays/<time>)
#   --data-root folder  where the replay keeps its pipeline cache (default artifacts/replays/data-root)
#   --pictures          writes the picture of the first and the last pass
#   --dump 0xA:0xN      writes that guest range as recorded, and after the first and last pass, images written back
#   --switch NAME=a,b   changes a live switch from pass to pass (A B B A) in one process: the closest comparison there is
#   --keep-busy         gives the GPU work of no use wherever the recording leaves it idle, so that its clock stays up
#   --encoders          compares the arms encoder by encoder: --keep-busy and SHARPEMU_METAL_V2_PROFILE_PASSES=1 for every arm
#   --hash              compares guest memory after the first pass, page by page, between the runs (replay-memory.py)
#   --warm              plays two passes of every arm first, uncounted, so that the pipeline cache has its programs; where compiling
#                       them takes longer than --limit, it goes on in a further run, 6 at most
#
# Every run holds the machine's device lock (SHARPEMU_DEVICE_LOCK, default ~/.sharpemu/device-test.lock) by itself and waits while a
# game runs or somebody measures, so runs of other work may come between two of them.
set -euo pipefail

usage() { sed -n '5,29p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }

[ $# -ge 1 ] || usage
root=$(cd "$(dirname "$0")/../.." && pwd)
recording=$1; shift
[ -f "$recording/header.json" ] || { echo "replay-frames: $recording has no header.json: no complete recording" >&2; exit 2; }
recording=$(cd "$recording" && pwd)
rounds=""; loops=30; limit=280; pictures=0; warm=0; hash=0; common=(); pass=()
out="$root/artifacts/replays/$(date +%Y%m%d-%H%M%S)"; data="$root/artifacts/replays/data-root"
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
  case "$1" in
    --rounds) rounds=${2:?}; shift 2 ;;
    --loops) loops=${2:?}; shift 2 ;;
    --warm-up) pass+=(--warm-up "${2:?}"); shift 2 ;;
    --limit) limit=${2:?}; shift 2 ;;
    --out) out=${2:?}; shift 2 ;;
    --data-root) data=${2:?}; shift 2 ;;
    --pictures) pictures=1; shift ;;
    --dump) pictures=1; pass+=(--dump "${2:?}"); shift 2 ;;
    --encoders) pass+=(--keep-busy); common=(SHARPEMU_METAL_V2_PROFILE_PASSES=1); shift ;;
    --switch) pass+=(--switch "${2:?}"); shift 2 ;;
    --keep-busy) pass+=("$1"); shift ;;
    --hash) hash=1; shift ;;
    --warm) warm=1; shift ;;
    *) usage ;;
  esac
done
[ "$limit" -le 300 ] || { echo "replay-frames: a run may hold the device for 300 s at most" >&2; exit 2; }

# Every "--" begins an arm; its words are kept one to a line (a setting's value has no line break).
arms=()
while [ $# -gt 0 ]; do
  shift
  arm=""
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do
    case "$1" in *=*) arm+="$1"$'\n' ;; *) echo "replay-frames: '$1' is no NAME=VALUE" >&2; exit 2 ;; esac
    shift
  done
  arms+=("$arm")
done
[ ${#arms[@]} -gt 0 ] || arms=("")
[ ${#arms[@]} -le 26 ] || { echo "replay-frames: 26 arms at most" >&2; exit 2; }
[ -n "$rounds" ] || { [ ${#arms[@]} -gt 1 ] && rounds=2 || rounds=1; }

mkdir -p "$out" "$data"
out=$(cd "$out" && pwd); data=$(cd "$data" && pwd)
[ ! -e "$out/results.txt" ] || { echo "replay-frames: $out holds results already" >&2; exit 2; }

find_host() {
  local at=$1
  [ -d "$at" ] && at="$at/SharpEmu.FrameReplay"
  [ -x "$at" ] || { echo "replay-frames: no SharpEmu.FrameReplay at $1; build tools/SharpEmu.Tools.FrameReplay (-c Release)" >&2; exit 2; }
  echo "$at"
}

# A replay holds about 11 GB. While other work pushes it out, a pass takes twenty times as long, and GPU and CPU times grow with it.
MOST_PAGED_MB=8192
NEED_FREE_MB=${SHARPEMU_REPLAY_FREE_MB:-7000}

lock=${SHARPEMU_DEVICE_LOCK:-$HOME/.sharpemu/device-test.lock}
busy() {
  [ -e "${SHARPEMU_GAME_LOCK:-$HOME/.sharpemu/gamelock}" ] || [ -e "$HOME/.sharpemu/quiet.lock" ] || [ -e "$HOME/.sharpemu/measuring" ] ||
    [ -n "$(find "$HOME/.sharpemu/gamelock.queue" -mindepth 1 -maxdepth 1 2>/dev/null | head -1)" ]
}
# MB a new process can have without anything being pushed out: free pages and file pages nobody used lately.
free_mb() { vm_stat | awk '/page size of/ { size = $8 } /^Pages (free|inactive|speculative|purgeable)/ { n += $NF } END { printf "%d", n * size / 1048576 }'; }
# Short of memory a run would hold the device for minutes and measure nothing, so it waits for memory without the device.
await_memory() {
  local until=$((SECONDS + 1800)) told=0
  while [ "$(free_mb)" -lt "$NEED_FREE_MB" ]; do
    [ "$told" = 1 ] || echo "replay-frames: waiting for ${NEED_FREE_MB} MB of free memory ($(free_mb) now), 30 minutes at most" >&2
    told=1
    [ "$SECONDS" -lt "$until" ] || { echo "replay-frames: still $(free_mb) MB free; close something, or lower SHARPEMU_REPLAY_FREE_MB" >&2; return 1; }
    sleep 5
  done
}
# The lock is the open file's: it goes with this shell, however that ends.
take_device() {
  mkdir -p "$(dirname "$lock")"
  while :; do
    while busy; do sleep 5; done
    await_memory || return 1
    exec 9>>"$lock"
    if lockf -s -t 20 9 2>/dev/null; then
      busy || return 0
    fi
    exec 9>&-
  done
}
leave_device() { exec 9>&-; }

# A player that is left behind keeps the GPU from everybody else.
player=""
# Asked of the shell, which knows its child: the number alone may be another process's by now.
playing() { [ -n "$player" ] && jobs -pr | grep -qx "$player"; }
end_player() {
  playing || return 0
  kill "$player" 2>/dev/null || true
  for _ in $(seq 60); do playing || return 0; sleep 0.5; done
  # Never by force: a process killed inside the GPU driver can take the machine down.
  echo "replay-frames: process $player does not end; the device stays with it until it does" >&2
  while playing; do sleep 1; done
}
trap end_player EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

letter() { printf '%b' "\\$(printf '%03o' $((65 + $1)))"; }

# MB the whole machine took back out of compressed memory and the swap file since it started.
paged() { vm_stat | awk '/page size of/ { size = $8 } /^Decompressions|^Swapins/ { n += $NF } END { printf "%d", n * size / 1048576 }'; }

# play <arm> <name of the log> <passes>; 3 when the time was up
play() {
  local index=$1 name=$2 passes=$3 host line settings=(${common[@]+"${common[@]}"}) options=()
  local log="$out/$name.log"
  host="$root/artifacts/bin/Release/net10.0/SharpEmu.FrameReplay"
  while IFS= read -r line; do
    case "$line" in "") ;; HOST=*) host=${line#HOST=} ;; *) settings+=("$line") ;; esac
  done <<< "${arms[$index]}"
  host=$(find_host "$host") || exit 2
  [ "$pictures" = 0 ] || options+=(--pictures "$out/$name")
  [ "$hash" = 0 ] || options+=(--hash-pages "$out/$name.pages")
  take_device || exit 1
  local before; before=$(paged)
  # Without the delay hot code is compiled again after 14 passes, not 36.
  env DOTNET_ROOT="${DOTNET_ROOT:-$HOME/.dotnet}" DOTNET_TC_CallCountingDelayMs=0 SHARPEMU_WINDOW_BACKGROUND=1 SHARPEMU_SHADER_PREWARM=0 \
    SHARPEMU_DATA_ROOT="$data" SHARPEMU_LOG_DIR="$out" \
    ${settings[@]+"${settings[@]}"} "$host" "$recording" --loops "$passes" \
    ${options[@]+"${options[@]}"} ${pass[@]+"${pass[@]}"} > "$log" 2>&1 9>&- &
  player=$!
  local deadline=$((SECONDS + limit)) result=0 late=0
  while playing && [ "$SECONDS" -lt "$deadline" ]; do sleep 0.5; done
  if playing; then
    echo "replay-frames: $name is not done after $limit s; it is ended" >&2
    late=1
    end_player
  fi
  wait "$player" || result=$?
  player=""
  leave_device
  [ "$late" = 0 ] || return 3
  line=$(grep -aF "[FRAME-REPLAY] RESULT" "$log" | tail -1) || true
  [ "$result" = 0 ] && [ -n "$line" ] || {
    grep -aF "[ERROR]" "$log" | head -5 | cut -c1-600 >&2
    echo "replay-frames: $name failed ($result); see $log" >&2
    exit 1
  }
  grep -aF "[FRAME-REPLAY] SWITCH " "$log" | sed 's/^.*SWITCH /  /' || true
  before=$(($(paged) - before))
  played="$name ${line#*RESULT } paged_mb=$before"
  [ "$before" -lt "$MOST_PAGED_MB" ] || echo "replay-frames: the machine was short of memory in $name ($before MB paged in): no measurement" >&2
}

for ((index = 0; index < ${#arms[@]}; index++)); do
  echo "$(letter "$index"): $(tr '\n' ' ' <<< "${arms[$index]:-as recorded}")"
done
if [ "$warm" = 1 ]; then
  for ((index = 0; index < ${#arms[@]}; index++)); do
    # What a run has compiled is kept when it is ended, so the next one gets further.
    for part in 1 2 3 4 5 6; do
      result=0
      play "$index" "warm-$(letter "$index")$part" 2 || result=$?
      [ "$result" = 3 ] || break
    done
    [ "$result" = 0 ] || exit 1
  done
fi
for ((round = 1; round <= rounds; round++)); do
  for ((step = 0; step < ${#arms[@]}; step++)); do
    if [ $((round % 2)) = 1 ]; then index=$step; else index=$((${#arms[@]} - 1 - step)); fi
    play "$index" "$(letter "$index")$round" "$loops" || exit 1
    echo "$played" | tee -a "$out/results.txt"
  done
done

# Columns: milliseconds and millions of instructions of a frame, the mean over an arm's runs. "+-": from its lowest to its highest run;
# a difference between arms that is smaller says nothing.
awk '{ arm = substr($1, 1, 1); n[arm]++
       for (i = 2; i <= NF; i++) { split($i, p, "="); if (p[1] ~ /_(ms|minstr)$/) { v = p[2] + 0; k = arm SUBSEP p[1]; sum[k] += v; if (!(k in low) || v < low[k]) low[k] = v; if (!(k in high) || v > high[k]) high[k] = v; if (!(p[1] in seen)) { seen[p[1]] = ++names; order[names] = p[1] } } } }
     END { printf "%-18s", "mean"; for (c = 65; c < 91; c++) { arm = sprintf("%c", c); if (n[arm]) printf "%11s%8s", arm, (n[arm] > 1 ? "+-" : "") } print ""
           for (i = 1; i <= names; i++) { printf "%-18s", order[i]
             for (c = 65; c < 91; c++) { arm = sprintf("%c", c); if (n[arm]) { k = arm SUBSEP order[i]; printf "%11.2f", sum[k] / n[arm]
               if (n[arm] > 1) printf "%7.1f%%", sum[k] ? 50 * (high[k] - low[k]) * n[arm] / sum[k] : 0; else printf "%8s", "" } } print "" } }' "$out/results.txt"
if [ "$hash" = 1 ]; then "$root/scripts/macos/replay-memory.py" "$out"; fi
if grep -aqF "[PASS-PROF] f=" "$out/A1.log"; then "$root/scripts/macos/replay-encoders.py" "$out"; fi
echo "$out"
