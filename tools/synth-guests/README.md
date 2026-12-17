<!--
Copyright (C) 2026 SharpEmu Emulator Project
SPDX-License-Identifier: GPL-2.0-or-later
-->

# Synthetic guests and CPU harness

Small freestanding PS5-style guest programs that reproduce the wait/sync patterns that make Demon's Souls burn host
CPU in SharpEmu, plus a headless harness that measures what a run costs the host. They are the A/B bench for CPU fixes:
same guest, two emulator settings (or two builds), compare.

The guests are PS5 executable images that SharpEmu's loader accepts like a title's eboot, and run unchanged on any
SharpEmu host, Linux or macOS. The harness (`run.sh`, `ab.sh`, `compare.py`) is Linux-only (it uses `/proc` and `perf`).

### Image format

clang + ld.lld link each guest as an x86-64 shared object; `ps5-image.py` makes it a PS5 executable (build.sh runs it in
two steps, see its docstring). What the loader requires (`SelfLoader`: `ValidateElfHeader`, `ValidateDynamicTable`,
`IsPs5ImportName`) and what the guests carry:

* ELF header: `e_type` 0xFE10 (PS5 executable), `EI_OSABI` 9 (FreeBSD), `EI_ABIVERSION` 2 (PS5: loaded as Gen5 at
  0x800000000), `EI_VERSION` / `e_version` 1, `e_shentsize` 64. Section headers stay, so `objdump` still disassembles
  by symbol.
* Imports are named `NID#<library id>#<module id>` (ids in the NID alphabet, `B` = 1). `prelink` renames the bare-NID
  symbols in the objects before the link (`llvm-objcopy --redefine-sym`), so `.dynstr`, `.dynsym` and `.hash` are the
  linker's own. Each NID's export name and library come from the emulator's export registry (`[SysAbiExport]`
  `LibraryName`; `tools/re/nidmap.py` resolves every guest import to its name, library and module); the module is the
  system module that exports the library: `libKernel` in `libkernel`, `libSceAgc` in `libSceAgc`. `SharpEmuNap` is
  SharpEmu's own `libKernel` NID (`IdleNapExports`). A symbol missing from `IMPORTS` in `ps5-image.py` fails the build.
* Dynamic table: the standard tags lld writes (`DT_STRTAB`/`STRSZ`, `DT_SYMTAB`/`SYMENT` 24, `DT_RELA`/`RELASZ`/
  `RELAENT` 24, `DT_JMPREL`/`PLTRELSZ`, `DT_PLTREL` = `DT_RELA`, `DT_PLTGOT`, `DT_HASH`; no `DT_TEXTREL`, `DT_DEBUG`, or
  PS4 offset twin of any of them), plus `DT_SCE_MODULE_INFO` (0x61000043, this guest, id 0), one `DT_SCE_NEEDED_MODULE`
  (0x61000045) per module and one `DT_SCE_IMPORT_LIB` (0x61000049) per library (value `id << 48 | version << 32 |
  .dynstr offset`), and `DT_SCE_SYMTABSZ` (0x6100003F). lld cannot write SCE tags, so the link reserves their slots
  and strings with `-soname` / `--auxiliary=<name>` placeholders, and `finish` rewrites those entries in place.
* Not emitted, because the loader does not require them: `PT_SCE_PROCPARAM` (optional; the guests never call
  `sceKernelGetProcParam`), the `*_ATTR` tags and `DT_SCE_FINGERPRINT` (nothing reads them), and a fake-SELF wrapper
  (the loader takes a bare ELF). Defined symbols the guests export (`_start`, `memcpy`, ...) keep their plain names:
  the loader resolves them locally, and hiding them would change the generated code.

Specs referenced below are the P1 static model of DS (`p1-static-model.md`, section numbers).

## What each guest models

| Guest | Models | Source of the shape |
|---|---|---|
| `jobpool.c` | 13 `BPE JobWorkerThread CPU<k>` workers polling a scheduler laid out at DS's offsets: 8 groups, 15 Chase-Lev deques each, 256-slot external (B) and parked (A) arrays with lock words, `count[g][w]`, mailboxes, `dlLock`. A "game thread" (main) releases and re-parks jobs each 60 Hz frame, submits ready jobs into B and waits like DS's non-worker `WaitForCounter` (pause + `usleep(1)` per 1000 polls). | section 0, 1, 3, 5(a), 5(c) |
| `scream.c` | The Scream guard: 2x `scePthreadGetthreadid` plus a global `scePthreadMutexLock/Unlock` when the caller is not the synth thread, plus NCA pool-mutex jobs (4 mutex ops each). | section 2, 5(b) |
| `wakeping.c` | Event-flag ping-pong (`bpe::SyncEvent` semantics: attr 0x21, bit 1, `AND\|CLEAR_ALL`, no timeout) and a `scePthreadCond` variant; round-trip latency. | section 3 (event flags), 5(c') |
| `sleeplat.c` | `sceKernelUsleep(N)` for N in 0,1,50,100,250,1000,4000 back to back and with 2 ms gaps, then `scePthreadYield` the same two ways; per-call elapsed p50/p95/max. | section 6 (nap policies), 5(d) |
| `agcbuild.c` | AGC command-buffer building on render-job workers (lever L1): THREADS workers each build DCBs with `sceAgcDcbSet{Cx,Sh,Uc}RegistersIndirect`, the `sceAgcSet{Cx,Sh,Uc}RegIndirectPatch{SetAddress,AddRegisters}` / `SetCxRegIndirectPatchSetNumRegisters` calls DS makes on those packets, and a draw packet (`DcbDrawIndexAuto`, optionally `DcbDrawIndex`). The guest checks the DCB the exports wrote (cursor advance, PM4 header, address, count, before and after patching). | `src/SharpEmu.Libs/Agc` exports; DS imports in `re-ds/imports.tsv` |
| `tbbburst.c` | A burst of `THREADS` (12) joinable guest threads named `tbb_thead`, as Astro Bot starts them: each blocks on a start gate, computes a checksum, spins `SPIN_MS`, takes a shared mutex, sleeps 1 ms and reports. Pass/fail test, not a bench: prints `@@ tbbburst.verdict ok ran=12/12 joined=12` only if every thread ran, its checksum matches and every join returned its value; otherwise `verdict FAIL` and a deliberate null write so the run does not end `ORBIS_GEN2_OK`. | Astro Bot (PPSA21567) tester log: `tbb_native_worker unavailable` on macOS |
| `baseline.c` | Warm-up, then `sceKernelUsleep(100000)` for the whole measured phase: the emulator's idle floor. | - |
| `gpuflip.c` | The one guest that makes the GPU process (B) work. Pass/fail test, not a bench. Direct memory (`sceKernelAllocateDirectMemory` + `MapDirectMemory`, CPU+GPU read/write) for three 1920x1080 display buffers, `sceVideoOutOpen`, an event queue with `sceVideoOutAddFlipEvent`, `sceVideoOutRegisterBuffers2` (64-bit Gen5 format B8G8R8A8 sRGB, tiling 0); then per frame (`FRAMES=120`): a frame-dependent pattern written on the CPU, with `AGC=1` (default) a DCB built with `sceAgcDcbWriteData` (four known dwords) and `sceAgcCbReleaseMem` (bottom-of-pipe 64-bit label), submitted with `sceAgcDriverSubmitDcb`, the label polled and the four dwords verified; then `sceVideoOutSubmitFlip` (vsync), the flip event waited for and `sceVideoOutGetFlipStatus` checked (count, arg, buffer). Any wrong or missing value prints `@@ ERROR gpuflip_verify ...` and faults. | `src/SharpEmu.Libs/VideoOut`, `src/SharpEmu.Libs/Agc` exports |

The GPU staging-copy guest (e) is out of scope: Linux runs Vulkan, the Mac runs Metal.

### gpuflip: what it proves and how to run it

The other guests never start B's GPU worker or presenter. gpuflip does: `AGC=0` (step 1) only flips CPU-written buffers, which
starts the presenter and the flip path; `AGC=1` (default, step 2) also runs the command processor, the command thread, the
worker, the completion queue and the store ordering across the two processes (a label seen means the data written before it
landed). The pixels are written in the display tiling's layout (`SWIZZLE=1`, a port of the emulator's
`Gen5RenderTargetOffset` for 4-byte elements), so the window shows eight colour bars under the frame-index band; `SWIZZLE=0`
writes them linear and the window shows them scrambled (the control for the picture check below). A draw (a clear and a
triangle) is not part of it yet: `sceAgcCreateShader` would take a hand-assembled program with the header the scene tests
write, but the context state for a draw into a display surface is not written. Knobs: `FRAMES=120` `WIDTH` `HEIGHT`
`BUFFERS=3` `AGC=1` `SLOTS=4` `SWIZZLE=1` `WAIT_US=2000000` (a flip event or label later than this is an error) `HOLD_MS=300`
`VERIFY_CORRUPT=1` (test hook: expects wrong values, so the run must fail).

On macOS, `macrun.py` is the pass/fail runner (the CPU harness below is Linux-only):

```
python3 tools/synth-guests/macrun.py artifacts/synth-guests/gpuflip.bin [--env SHARPEMU_SANDBOX=1] [--sigterm-after 1.0]
```

It refuses to start while another `SharpEmu` or `SharpEmu.GpuHost` runs (waits up to `--wait-idle`), caps the run (`--timeout`
120 s, then SIGTERM; it never sends SIGKILL and reports a pair still alive 30 s later), and fails on: no `Result=ORBIS_GEN2_OK` / `@@ DONE` / exit 0, any `@@ ERROR`, fatal line or thread-left / could-not-stop
warning, a process of the pair still alive `--exit-grace` (5 s) after the end, or a crash report newer than the run (in `~/Library/Logs/DiagnosticReports` or `/Library/Logs/DiagnosticReports`). For gpuflip
it also reads the GPU process's exit line `[GPU-SPLIT] GPU host summary ... flips=N flips_presented=P ...` and requires
`P == N == frames` and, with `AGC=1`, B's `submissions` >= the guest's. `--sigterm-after S` sends SIGTERM S seconds after the
guest's `@@ MARK start` (inside the flip loop); then only the shutdown and the summary are checked (and the picture, if a
probe line was printed). macrun sets `SHARPEMU_WINDOW_BACKGROUND=1`: the window opens behind the others, windowed, never
takes focus, and the cursor is never held.

Picture check (gpuflip): macrun sets `SHARPEMU_PRESENT_PROBE=60x34` (`docs/macos/configuration.md`). The GPU process's
presenter then reads back each newly shown guest frame through its screenshot path (the frame drawn again with the present
pipelines at the drawable's size: after B's tiling decode, format conversion and scaling, without overlays) and, when its
window closes, prints `[METAL-V2][INFO] present_probe sequence=S presented=P grid=60x34 ... pixels=RRGGBB,...`: one pixel at
the centre of each cell of a 60x34 grid over the frame's area. Row 0 (y = 15.9) hits the centre of each 32x32 block of the
band's first block row: the 16 frame-index bits (white 1, dark grey 0x20 0), the red marker, then black; rows 2-33 sample
the bars. macrun requires `S == P == frames` (the window last drew the last flip and the samples come from it), the band to
decode to `frames - 1` (so a stale or wrong buffer, or a flipped image, fails), and every judged cell within 16 per channel
(`PICTURE_TOLERANCE`: bar channels are 0 or 255, which the sRGB decode and the 8-bit readback keep exact; the band's 0x20
grey would read about 0x04 or 0x63 after an sRGB/linear mix-up). Cells within 4 frame pixels of an edge, and the band's
lower block row, are not judged. A missing line, an HDR frame or a cropped cell (`none`) fails too. A `--sigterm-after` run
is judged on the picture only (any index, `S` may trail `P`), and only if the line was printed. `--env
SHARPEMU_PRESENT_PROBE=0` turns the check off (the result line says `picture=off`). The `SWIZZLE=0` build must fail this
check and nothing else. No screenshot of the screen is taken; F5, the pause menu and a held Share button still save
screenshots as before.

### jobpool NAP: DS's shipped idle nap (default on)

`DemonsSoulsIdleNapPatch` (src/SharpEmu.Core/Loader) is on by default for DS, so every job-pool A/B must start from it. `-DNAP=1`
(default) reproduces it with the same hooks and arguments: **T2** after every `RunJob` stamps the worker's slot `[S+0xF00+8w]` with
the TSC at job end; **T1** wraps the `ChooseJobToRun` call and, when no job was found, calls **T3** with the worker's slot; **T3**
(also replacing WaitForJobs' TSC read, so it sits inside the `pause` window just like the original `call`) does `rdtsc`, and if
`now - slot >= threshold` calls the private import `SharpEmuNap(nap_us)` (a host `usleep`, `IdleNapExports`), returning the pre-nap TSC.
The loader computes `threshold = idle_us x TscFrequency` and reads `SHARPEMU_DS_IDLE_NAP_IDLE_US` / `SHARPEMU_DS_IDLE_NAP_US` only for the
DS title, and the export reads no env, so here they are `-DNAP_IDLE_US=500 -DNAP_US=250` (the same defaults; the threshold uses
`sceKernelGetTscFrequency`, like the patch). `-DNAP=0` is `SHARPEMU_DS_IDLE_NAP=0`. Counters: per worker `naps`, `nap_ns`, `nap_max_ns`
(guest-observed time inside `SharpEmuNap`); the host side shows up as `clock_nanosleep` in `metrics.json`.

### jobpool: the instruction shapes that matter

The emulator's behaviour depends on the shape of the idle loops (the spin-nap patcher, `GuestRedZonePatcher.SpinLoops.cs`),
so the two hot loops are written in assembly (top-level `__asm__` in `jobpool.c`) to copy DS's exactly:

* `scan_slots` = ChooseJobToRun's slot scan (0x86ee12..0x86eeb7): `cmp [ptr],0; je next; lock cmpxchg [lock],ecx (1->2);
  jne next; call pred; ... xchg [lock],eax`. The `lock cmpxchg` closes a 32-byte call-free backward loop, so it is a
  locked-op loop eligible for `SHARPEMU_SPIN_NAP_LOCKED=1`; the `xchg`s sit in the loop's calling path and are not.
* `wait_for_jobs` = WaitForJobs (0x86eac0..0x86ec64): the only `pause` is followed by `call rdtsc_call` inside its
  96-byte window, so the default patcher rejects it as `non_loop` (like 0x86eb39).

`check-shapes.py guest.bin --expect-jobpool` re-derives both facts from `objdump` (build.sh runs it). Idle workers
poll while any parked job keeps `count[g][w] > 0`; with `PARKED=0` they sit in the pause loop instead, and after 2 s
without a job take `dlLock` on every pass (CPU0 does this in the default config because `AFFINITY=0x1ffe` excludes it).

### Which metrics are valid A/B metrics

`cores_busy` (total CPU) is **not** a valid A/B metric for the two guests that burn CPU on purpose, because the guest's own
busy-work hides the emulator's share. Every deliberate busy-wait goes through `spin_cpu` / `spin_until` (`common.h`), which
count only CPU ticks (a rdtsc gap >= 20 us is the thread being descheduled, not CPU), and each guest prints its totals as
`@@ gbusy comm=.. idx=.. work_ns=.. pace_ns=..` rows. The harness subtracts them: `emu_cpu_s = task_clock_s - guest_busy_s`
(total, and per thread: `threads[].guest_busy_s` / `emu_cpu_s`; guest threads are matched to host tids exactly by a start-up handshake: each thread in turn burns 80 ms of CPU between `@@ MARK ident_*` lines while everything else is idle and the harness records which tid's CPU grew; a row that cannot be identified, or whose busy time exceeds its CPU by more than 2%, gets `emu_cpu_s: null` and an `emu_untrusted` reason), with
`emu_cores`, `emu_cpu_us_per_job` (jobpool) and `emu_cpu_us_per_guard` (scream) next to the raw `cores_busy`.

| Guest | Valid A/B metrics | Not valid |
|---|---|---|
| scream | `emu_cpu_s`, `emu_cores`, `emu_cpu_us_per_guard`; `scream.gtid` p50/p95, `scream.lock` / `scream.unlock` percentiles; achieved `gtid_per_s`, `mutex_ops_per_s`; futex and ctx-switch rates | `cores_busy` (PACE=1 busy-waits to each deadline, so total CPU stays ~100% per thread whatever the emulator does; fewer parked waits even raise it) |
| jobpool | `emu_cpu_s`, `emu_cpu_us_per_job`, `jobs/s`, `parked_lat`, `lat`, `frame` percentiles; with NAP=1 also `cores_busy` (the workers no longer saturate the host), `naps/s`, `clock_nanosleep/s` | `cores_busy` with NAP=0 and 13 spinning workers (saturates at the core count) |
| agcbuild | `emu_cpu_us_per_draw`, `agcbuild.import.<name>` ns p50/p95/p99 (per-import guest-observed latency), calls/s, `agcbuild.verify` (must stay `bad=0`); NOT `cores_busy` (PACE=1 busy-waits) | `cores_busy` |
| wakeping, sleeplat, baseline | `cores_busy`, `task_clock_s`, latency percentiles, per-phase CPU (sleeplat's gapped phases include the guest's own 2 ms spin, which `emu_cpu_s` removes) | - |

Job bodies are CPU-time spins: under oversubscription a job takes longer wall-clock but the same CPU, like real work.

`-DLIGHT=1` is the unsaturated jobpool preset: `PRODUCER_HZ=4500` x `JOB_US=300` = ~1.35 cores of job work (default
15000 x 300 us = 4.5 cores, which together with 12 spinning pollers overloads an 8-core host and makes the closed
frame loop run behind). The pollers still spin (that is the behaviour under study), so `cores_busy` stays near the host size
until an emulator change stops them; compare `emu_cpu_us_per_job`.

### Machine size and oversubscription

13 workers + the game thread + emulator threads oversubscribe an 8-core host, as DS does on the Mac (more workers than
P-cores). Aggregate CPU therefore saturates around the core count, and per-worker CPU is below one core. To see "one core
per polling worker", run fewer workers than cores (`-DWORKERS=4`). The host may also be shared: every run records
`host_other_cores` (CPU used by everything that is not the emulator) and the harness waits up to `SYNTH_WAIT_QUIET`
seconds (default 60) for it to drop below 0.75 cores before launching. Check that field before trusting a number.

## Build

```
tools/synth-guests/build.sh                      # all guests -> artifacts/synth-guests/<guest>.bin
tools/synth-guests/build.sh jobpool -- -DWORKERS=13 -DPARKED=3 -DDURATION_S=20
tools/synth-guests/build.sh -o /tmp/g scream -- -DRATE=0
```

Needs clang, ld.lld, llvm-objcopy, objdump (GNU or LLVM; `OBJDUMP` picks it, build.sh prefers `llvm-objdump`)
and python3. On macOS: `brew install llvm lld` (build.sh finds them in Homebrew's kegs; Apple's clang compiles
fine). The emulator build is described in the repo docs (profile `linux`:
`dotnet build src/SharpEmu.CLI -c Release -p:SharpEmuBuildProfile=linux`); the harness looks for it at
`artifacts/profiles/linux/bin/Release/net10.0/linux-x64/SharpEmu` (override with `SHARPEMU_BIN` or `--bin`).
Build fails if a guest has an undefined symbol that is not a known NID (a compiler helper such as `__udivti3` would
become an unresolved import at run time) or if jobpool's loop shapes drift.

## Knobs (all `-D`; defaults in the source headers)

Common (`common.h`): `DURATION_S=20` measured seconds, `WARMUP_S=5` idle seconds before the measured phase (the
emulator's own JIT/tiering is still running for a few seconds after the guest starts), `GRACE_MS=500` (printed in the end marker; the harness invalidates a run whose perf/snapshot lag reaches it) workers keep
running after the end marker so the harness can snapshot them.

| Guest | Knobs |
|---|---|
| jobpool | `NAP=1` (DS default; 0 = off) `NAP_IDLE_US=500` `NAP_US=250` `WORKERS=13` `PARKED=3` (0 = pure pause path) `PRODUCER_HZ=15000` ready jobs/s (250 per frame; <= 256 fit array B; `-DLIGHT=1` presets 4500) `JOB_US=300` `FRAME_HZ=60` `AFFINITY=0x1ffe` `PIN_WORKERS=1` (pass `1<<k` as thread affinity) `FORK=0` (children a job pushes on its own deque) `DL_CHECK=1` `GROUP=0` |
| scream | `THREADS=15` `RATE=193000` guards/s (0 = flat out) `OWNER_PCT=50` `NCA_HZ=3500` `NCA_WORK_US=100` `CS_NS=500` `PERIOD_US=2000` `PACE=1` (busy-work to the deadline; 0 = usleep) `CONTENDED=1` (0 = one mutex per thread) |
| wakeping | `MODE=2` both (each half of the duration), `0` evf only, `1` cond only `PERIOD_US=0` (sleep between round trips) |
| sleeplat | `SWEEP_N="0,1,50,100,250,1000,4000"` `GAP_US=2000` `YIELD=1` `ONLY_N=<n>` `ONLY_GAP=0\|1` |
| gpuflip | `FRAMES=120` `WIDTH=1920` `HEIGHT=1080` `BUFFERS=3` `AGC=1` `SLOTS=4` `SWIZZLE=1` `WAIT_US=2000000` `HOLD_MS=300` `VERIFY_CORRUPT=0`; `WARMUP_S` defaults to 0 here |
| agcbuild | `THREADS=4` `DRAWS_HZ=50000` total draws/s (0 = flat out) `FRAME_DRAWS=512` (draws per DCB) `PACE=1` `PERIOD_US=2000` `REGS=4`; per-draw call counts `N_CX_IND N_SH_IND N_UC_IND P_CX_ADDR P_SH_ADDR P_UC_ADDR P_CX_ADD P_SH_ADD P_UC_ADD P_CX_NUM N_DRAW_AUTO` (1 each) `N_DRAW_INDEX` (0); the DS mix: `-DN_CX_IND=3 -DP_CX_ADD=6 ...`. `SHARPEMU_AGC_PACKET_STUBS=0` (run.sh `--env`) keeps the Dcb builders on the managed exports instead of native stubs |
| baseline | `SLEEP_US=100000` |

## Run one

```
tools/synth-guests/run.sh artifacts/synth-guests/jobpool.bin label [--env SHARPEMU_SPIN_NAP_LOCKED=1] [--bin DIR/SharpEmu]
```

Output goes to `$SYNTH_RUNS/<time>-<guest>-<label>/` (default `/home/xnetcat/Projects/sharpemu/ds-cpu/synth-runs`, not in
git): `guest.log` (everything the emulator printed), `perf.csv`, `metrics.json`. The harness starts counting at the
guest's `@@ MARK start` line and stops at `@@ MARK end`, so the emulator's startup JIT is excluded.

`metrics.json` (selected fields): `valid` / `invalid_reasons`, `emu_cpu_s`, `guest_busy_s`, `wall_s`, `cores_busy` (= `task_clock_s` / perf window; `cores_busy_proc` and
`cores_busy_threads` are cross-checks), `host_other_cores`, `threads` (per-thread CPU s, vcsw/nvcsw, `#k` = k-th thread of
that name by creation), `ctx_switches[_per_s]`, `cpu_migrations`, `futex`, `sched_yield`, `nanosleep`,
`clock_nanosleep` (+ `_per_s`), `instructions`, `cycles`, `ipc`, `phases` (CPU per `phase_start/end` for sleeplat/wakeping),
`spin_nap` and `patcher_log` (what the loader's spin-nap pass did), `guest_results` / `guest_flat` (the guest's own
counters), `startup_retries` (the loader sometimes fails with "Unable to reserve an import stub region"; the harness
reruns), `perf_window_s` / `perf_disable_lag_ms` (perf's enable/disable acks can lag on a saturated host).

Optional, they add work and so are for counts rather than CPU: `RUN_HLE=1` (`SHARPEMU_PROFILE_IMPORTS`: per-import calls/s in
`hle`), `RUN_GC=1` (`SHARPEMU_LOG_MEMORY`: GC counts, pause ms and allocation MB in `gc`, 1 s resolution).

Guest output protocol: `@@ <section> key=value ...` lines (`@@ MARK start|end|phase_start|phase_end`, `@@ jobpool.total`, ...)
written with one `_write(1, ...)` per line; the harness parses them.

## Everything at once

`run-all.sh [OUT_ROOT]` builds all guests plus the sanity variants (4 workers, pause-only, usleep-paced and flat-out Scream),
runs each once with `run.sh`, adds one `RUN_HLE=1 RUN_GC=1` Scream run, and prints `summarize.py`'s markdown table
(cores busy, top 3 threads, ctx/futex/yield per second, key guest counters). `check-shapes.py guest.bin` classifies every
`pause` / locked op in a guest the way the spin-nap patcher does.

## Run lock, identification log, verification

* `harness.py` (so `run.sh`, `ab.sh`, `run-all.sh`) holds `flock /tmp/sharpemu-bench.lock` (`SYNTH_LOCK_FILE` overrides) from before the
  emulator launches until it is gone, so bench runs from different callers never overlap; a waiting run prints a line and `metrics.json`
  has `lock_wait_s`. Running under `flock <lockfile> ./run.sh ...` also works (the inherited lock is recognised).
* `metrics.json` `ident_log` has one entry per identification turn (burn, snapshot lag, top-3 CPU growers across all host threads with tid
  and name, accepted/reason); `ident_map` has the accepted tids and `ident_refusals` the count. Guest threads park in a blocking event-flag
  wait (not a `usleep` poll, which yield-spins on Linux and leaked a parked thread's own CPU into its window).
* `agcbuild`: a run with `agcbuild.verify bad > 0` is invalid (the guest prints `@@ ERROR agcbuild_verify`, the harness also checks the
  counter). `-DVERIFY_CORRUPT=1` is a test hook that makes the check expect a wrong value.

## A/B

```
tools/synth-guests/ab.sh "-" "SHARPEMU_SPIN_NAP_LOCKED=1" artifacts/synth-guests/jobpool.bin 4
tools/synth-guests/ab.sh /path/to/build-A /path/to/build-B artifacts/synth-guests/scream.bin 6
python3 tools/synth-guests/compare.py <ab>/A <ab>/B [--all] [--grep REGEX]
```

`compare.py` drops failed / invalid runs and runs with `host_other_cores` > 0.5 (`--max-other`, `--keep-invalid`) and prints how many runs each side used.

`ab.sh` runs A B B A A B B A ... (N per arm, rounded up to even), one emulator at a time, then prints `compare.py`'s median and
min..max table (`*` marks non-overlapping ranges). An arm is an emulator build directory (a copy of the linux-x64 output),
an env spec, `-`, or `DIR:ENV...`.
