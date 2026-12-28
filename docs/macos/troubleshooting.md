<!--
Copyright (C) 2026 SharpEmu Emulator Project
SPDX-License-Identifier: GPL-2.0-or-later
-->

# macOS troubleshooting

Start with the log. Run the game with `--log-file` (see
[Running games](running-games.md#logs)) and read the lines tagged `[LOADER]` and
`[METAL-V2]`. When you report a problem, attach the log.

## SharpEmu does not start

**`Unsupported process architecture ...` (exit code 5).** The process is not
x86-64. On Apple Silicon use the `osx-x64` build and install Rosetta 2:

```sh
softwareupdate --install-rosetta
arch -x86_64 /usr/bin/true    # prints nothing when Rosetta works
```

**macOS refuses to open the app.** Release bundles are ad-hoc signed and not
notarized unless the publisher supplied a Developer ID and notarization
credentials ([Building](building.md#signing-and-entitlements)). If Gatekeeper blocks a
downloaded bundle, allow it in System Settings, Privacy and Security, or remove
the quarantine attribute:

```sh
xattr -dr com.apple.quarantine SharpEmu.app
```

**The app opens and the game does not.** Check that the game folder contains
`eboot.bin` and `sce_sys`, or that a `.zar` archive has `eboot.bin` at its root.
The CLI exits with code 2 when the `eboot.bin` path does not exist.

## Settings, saves and logs are not where I expect

Every log, trace and dump is under `user/logs/` in the data root, or under
`SHARPEMU_LOG_DIR` if you set it. The data root depends on how SharpEmu was started; see
[Running games](running-games.md#caches-and-data). From inside `SharpEmu.app` it is
`~/Library/Application Support/SharpEmu`. A copy of the app on an external drive
uses that folder too, unless a `portable.txt` file sits next to the bundle. The
GUI passes its data root to the game process, so both agree.

## The first run is slow, or the window shows a progress bar

The first run of a game compiles its shaders and builds GPU pipelines. While the
prewarm compiles what the first frames need, the guest is held and the window
shows the splash with a progress bar. Later runs reuse the caches in
`user/pipeline_cache/<title ID>/metal-v2/` and start much faster. To compile
everything for a title in one go, run it once with `--precompile-only`.

- To start the game before the bar is full, hold Enter or Cross for a second. The
  rest compiles behind the game for 90 seconds, and at the next start.
- To limit the hold, set `SHARPEMU_SHADER_PREWARM_WAIT` to a number of seconds. To
  start without it, set it to `0`. Frames then wait for shader compiles as they arise.
- To discard the caches, delete the title's `metal-v2` folder. They are rebuilt
  on the next run.
- A cache from another macOS version, GPU or SharpEmu translator version is
  ignored or removed automatically.

## The game stops with exit code 4

Exit code 4 means that the run failed, not that the game was closed. These are the
usual causes; the log names the one that applies.

**The GPU process ended.** The log says
`[GPU-SPLIT][ERROR] The GPU process exited unexpectedly. The guest is stopped.` and
`The game was stopped by an emulator failure`. The reason is in the GPU process's own
log, `<log>.gpuhost.log` with `--log-file`.

**The game stopped itself.** The log says `The game stopped itself with an error:` and names the
call (`abort()`, `sceKernelDebugRaiseException(...)`) and the thread. The game found something it
could not go on with. The cause is usually above that line: look for a `failed with 0x...` line of a
memory call, which names the call, its arguments, what is mapped around the address and how
much memory is left.

**The game made no progress.** The stall watchdog ends the process when, for 20 seconds (scaled up when the
machine's load average is high), the guest makes no import progress and the GPU
side it may be waiting for does nothing either: no command-stream slice, draw,
dispatch or write finishes, no shader the game needs compiles, and no shader
prewarm holds the game. A first frame that compiles shaders for a minute is
therefore not a stall. The log then says
`No import progress for 20s, but the GPU side is still working (...); continuing.`
once per period, and `[METAL-V2][COMPILE-SLOW]` names every compile of the game's
that took 2 seconds or more. Compiles stop counting once nothing has finished for
5 minutes.

Before it exits the watchdog logs an error and a snapshot. For a bug report, these
lines say what hangs:

- `Stall entry import`: the call the main guest code is in.
- `Stall guest clock`: whether the guest clock is held. While it is, no guest
  sleep, timed wait or audio push returns, so quiet guest threads are expected.
- `Stall GPU side`: when the GPU side last finished anything.
- `[METAL-V2][STALL-REPORT]`: the command stream, the item the GPU worker runs,
  the compiles, and what each queue waits for. With the GPU process, that process
  writes them; if it does not answer within seconds, the log says so.
  `in_flight[0]` is the oldest command buffer the GPU has not finished.
  `status=[committed]` with `kernel_started=no` means macOS has not started it,
  `gpu_started=yes` that it runs, and `cpu_barriers=[passed of]` how far it got.
  The buffers behind a stuck one look unstarted too, so judge by the first.
  macOS ends GPU work after about 5 seconds, so an older one with `failed=0` is
  not running. `memory:` is what the GPU and the Mac had at that moment.
- `[METAL-V2][IN-FLIGHT]`: the same lines, written while the GPU worker still
  waits, 5 to 6 seconds into it.

Set `SHARPEMU_STALL_WATCHDOG_SECONDS` to a larger value, or to `0` to turn the
watchdog off.

## Memory use and paging

Titles use a lot of memory. To see where it goes, set `SHARPEMU_LOG_MEMORY=1`:
the log then carries periodic `[MEM]` lines. On the `dotnet` line of each process,
`decompressions=` counts the pages macOS had to decompress for it; many of them
mean that memory is short. The `reach` line says how much of the guest memory kept
resident is unmapped or empty. The detiled image cache is sized
from the memory the host has free and shrinks under memory pressure. To bound it,
set `SHARPEMU_METAL_V2_IMAGE_BUDGET_MB` (at least 256). Close other large apps
before long sessions.

## Rendering problems

A black screen, missing objects or flicker can come from the translator, the
image cache or a missing feature. To narrow it down:

1. Look in the log for `[METAL-V2][WARN]` and `[METAL-V2][ERROR]` lines. Each
   warning is printed once. `A Metal submission failed` means the driver rejected
   a command buffer; the periodic `[METAL-V2][PERF]` line counts these as
   `failed=`.
2. `SHARPEMU_METAL_V2_TRACE=1` adds detail to the log.
3. `SHARPEMU_METAL_V2_DUMP_TARGETS=<dir>` (or `=1`) writes every render pass's color target
   and every presented frame as PNG, which shows where the picture is lost. It
   slows the game down.
4. `SHARPEMU_METAL_V2_IGNORE_TESTS=1` drops culling, depth and stencil tests, to
   tell a pass that drew nothing from one that was rejected.
5. `SHARPEMU_SHADER_MSL_DUMP_DIR=<dir>` (or `=1`) dumps translated shaders, with the guest
   instruction listing, for the hashes you name in `SHARPEMU_SHADER_MSL_DUMP_HASH`.
6. The code generation switches in [Configuration](configuration.md#shader-translation-and-caches)
   (for example `SHARPEMU_MSL_STRUCTURED=0`) undo one optimization each. If one
   fixes the picture, the cause is in that optimization.

Draws that use primitive shaders are dropped without a Metal 3 device. The log
says `Mesh render pipelines are unavailable on this device`.

## Slow performance

- Read the `[METAL-V2][PERF]` line. It reports GPU busy time, host waits and
  shader compile activity, among other counters, every two seconds.
- Metal has no last-provoking-vertex mode, so the backend reorders the vertices of
  such draws on the CPU. It does this only for draws whose pixel shader reads a
  flat or per-vertex input, and for point polygon mode. `rewrite_cpu_reads` on the
  PERF line counts the indirect records and index ranges read on the CPU for these
  draws. `rewrite_cpu_waits` counts the reads that waited for GPU work still
  writing those bytes. Each wait drains the queue and ends the render pass, so a
  rising count costs frame time. An indirect record read for the reorder is
  counted only here, not in `indirect_cpu` and `indirect_cpu_waits`, which count
  the indirect records read on the CPU for any other reason. `unrewritten_draws` counts draws that reached the
  host without the reorder and drew with the wrong flat vertex. It should stay at 0.
- `[METAL-V2][SLOW-WAIT]` lines name host waits longer than 20 ms. With
  `SHARPEMU_METAL_V2_WAIT_TRACE=1` they also name the shader being prepared.
- `SHARPEMU_METAL_V2_PROFILE_SHADERS=1` charges GPU time to shader hashes. It
  changes timing, so use the ratios, not the absolute frame rate.
- Compile stalls during play mean the caches are cold. See above.

## Controls do not respond

Keyboard input is delivered only while the SharpEmu window has focus, and
Command chords never reach the game. See [Running games](running-games.md#input).
Controllers are read through the GameController framework, so the controller must
be paired and connected to macOS.

## The performance display is missing

The default display is the Full panel in the top-right corner. Title bar mode shows
nothing in a borderless or full-screen window, which has no title bar. See
[Performance display](../performance-overlay.md). `SHARPEMU_OVERLAY=0` starts the
display hidden, and F1 shows it.

## Stopping a game

Close the window or press Command+Q. If you must stop the process from a
terminal, send SIGTERM (`kill <pid>`) and give it several seconds. Killing a
process with SIGKILL while the GPU has work in flight has been linked to kernel
panics in the IOGPU driver.
