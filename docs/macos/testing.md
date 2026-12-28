<!--
Copyright (C) 2026 SharpEmu Emulator Project
SPDX-License-Identifier: GPL-2.0-or-later
-->

# Testing on macOS

There are three layers: the .NET test projects, Python tests for the build and
harness scripts, and a game harness that runs real games for a bounded time and
records evidence. Only the first two run in CI. The game harness needs game dumps
that are not in the repository.

## .NET tests

```sh
dotnet test SharpEmu.slnx -c Release
```

| Project | Covers |
| --- | --- |
| `tests/SharpEmu.Libs.Tests` | HLE and shared GPU engine: command stream, image requests, pipeline cache, video out. |
| `tests/SharpEmu.Gpu.Metal.Tests` | The Metal backend: image cache, transfers, guest windows, command-stream ordering, pipelines. macOS only. |
| `tests/SharpEmu.Gpu.Metal.LeakTests` | Native memory growth across many flushes, with tiered compilation off. macOS only. |
| `tests/SharpEmu.ShaderCompiler.Metal.Tests` | MSL translation, numerical execution of translated shaders, golden MSL output, an RDNA2 ALU conformance suite, and a sweep of every instruction in several operand forms. macOS only. |
| `tests/SharpEmu.ShaderCompiler.Tests` | The shared shader decoder and IR. |
| `tests/SharpEmu.Core.Memory.Tests`, `tests/SharpEmu.Host.Memory.Tests` | Guest memory and the macOS host memory layer. |
| `tests/SharpEmu.Cpu.Translation.Tests` | The x86-64 to ARM64 translator, compared with Rosetta. Needs an arm64 test process and Rosetta; `SHARPEMU_TEST_REQUIRE_ORACLE=1` fails instead of skipping. |
| `tests/SharpEmu.Application.Tests`, `tests/SharpEmu.Fonts.Tests`, `tests/SharpEmu.SourceGenerators.Tests` | Launcher logic, fonts, source generators. |

`tests/Fixtures` holds data the tests read, and `tests/SharpEmu.Application.Persistence.Worker`
is a helper process, not a test project.

Many tests that encode work on the Metal device, or use native host memory, run
only when `SHARPEMU_TEST_REQUIRE_DEVICE=1`. Without it such a test is skipped or
returns early and counts as passed, so a plain `dotnet test` stays green on a
machine without a usable GPU but does not exercise the device paths. To run them:

```sh
SHARPEMU_TEST_REQUIRE_DEVICE=1 dotnet test tests/SharpEmu.Gpu.Metal.Tests -c Release
SHARPEMU_TEST_REQUIRE_DEVICE=1 dotnet test tests/SharpEmu.ShaderCompiler.Metal.Tests -c Release
```

The device tests share one default Metal device, so their collections run one at
a time. Other gating variables, such as `SHARPEMU_TEST_REQUIRE_OWNED_NATIVE`
for the native host memory workers, are named in the test that reads them.

The host memory workers map real memory in a process of their own, so they are
opt-in. Without these variables `SharpEmu.Core.Memory.Tests` skips its only test
and `SharpEmu.Host.Memory.Tests` skips six. To run all of them in the native
arm64 build:

```sh
export SHARPEMU_TEST_REQUIRE_PVM_MAPPED_COPY_NATIVE=1 SHARPEMU_TEST_REQUIRE_MAPPED_COPY_NATIVE=1 \
  SHARPEMU_TEST_REQUIRE_MAPPED_PUBLICATION_NATIVE=1 SHARPEMU_TEST_REQUIRE_BACKING_NATIVE=1 \
  SHARPEMU_TEST_REQUIRE_OWNED_NATIVE=1 SHARPEMU_TEST_REQUIRE_GUEST_MIRROR_PROCESS=1 \
  SHARPEMU_TEST_EXPECT_ARCH=Arm64 SHARPEMU_TEST_EXPECT_KERNEL_PAGE=16384 \
  SHARPEMU_TEST_EXPECT_FRAMEWORK='.NET 10.0.3'   # the runtime that runs the tests
dotnet test tests/SharpEmu.Host.Memory.Tests -c Release -p:SharpEmuNativeArm64=true
dotnet test tests/SharpEmu.Core.Memory.Tests -c Release -p:SharpEmuNativeArm64=true
```

### Native x64 tests

On Apple silicon a plain `dotnet test` runs an arm64 testhost. Every test that
executes guest x86-64 code natively then returns early and counts as passed:
CPU direct execution, the guest TSC rewrite and its UD2 trap through the POSIX
fault bridge, the native mutex stubs, the spin-nap and red-zone patchers, and
the native host memory paths. To exercise them, run the suites with an x64 SDK
under Rosetta 2. Install the x64 SDK (same version as `global.json`) in its own
directory, for example
`dotnet-install.sh --version 10.0.103 --architecture x64 --install-dir ~/.dotnet-x64`,
build with the normal SDK, then:

```sh
DOTNET_ROOT=$HOME/.dotnet-x64 ~/.dotnet-x64/dotnet test tests/SharpEmu.Libs.Tests -c Release --no-build
DOTNET_ROOT=$HOME/.dotnet-x64 ~/.dotnet-x64/dotnet test tests/SharpEmu.Host.Memory.Tests -c Release --no-build
```

`DOTNET_ROOT=$HOME/.dotnet-x64 ~/.dotnet-x64/dotnet --info` must report
`Architecture: x64`. Expected on the main branch as of 2026-12-01: Libs.Tests about
12,660 tests with 0 failed and 11 skipped, and Host.Memory.Tests 494 tests with
0 failed and 6 skipped. A failure here that an arm64 run does not show is real.
CI runs the native subset
(`--filter "FullyQualifiedName~Cpu|FullyQualifiedName~Kernel|FullyQualifiedName~Pthread|FullyQualifiedName~Loader"`,
about 2,675 tests with 6 skipped) this way. Run the full x64 suites before
changing the loader, CPU direct execution, the kernel or pthread HLE, or host
memory.

Variables for the conformance suite, the throughput tests and the ARM64 translator:

| Variable | Effect |
| --- | --- |
| `SHARPEMU_TEST_ALTERNATE_FLOAT=0` | Runs the translator's tests as on a CPU without FEAT_AFP (M1 to M3). |
| `SHARPEMU_TEST_GUEST_ELF=<path>` | Compares the translator with Rosetta on the code of this decrypted ELF. |
| `SHARPEMU_TEST_GUEST_RANGE=<start>-<end>` | Only the code between these two hexadecimal addresses. |
| `SHARPEMU_CONFORMANCE_REPORT=<dir>` | Writes the per-opcode table and failures of the ALU conformance run. |
| `SHARPEMU_CONFORMANCE_CATEGORY=<a,b>` | Runs only those opcode categories. |
| `SHARPEMU_TEST_THROUGHPUT_ROUNDS=<n>` | Repeats the image-transfer throughput measurement. |

## Python tests

```sh
python3 -m unittest discover -s tests/scripts -v
```

These test the macOS build tooling: build metadata and provenance, the output
policy script, and `place-host-stack.py`.

The harness scripts have their own tests, run directly:

```sh
python3 -I scripts/macos/test-input-plan.py
python3 -I scripts/macos/test-ds-metrics.py
python3 -I scripts/macos/test-memstat.py
python3 -I scripts/macos/test-native-fault-trace.py
```

`tools/SharpEmu.DebuggerFrontend/tests` tests the debugger frontend.

## CI

`.github/workflows/workflow.yml` runs, on every push and pull request, in this
order:

1. REUSE compliance (`reuse lint`).
2. On a macOS runner: `dotnet restore SharpEmu.slnx`, then
   `python3 -m unittest discover -s tests/scripts -v`, then
   `dotnet build SharpEmu.slnx -c Release`, then
   `dotnet test SharpEmu.slnx -c Release`, then the native x64 subset of
   `tests/SharpEmu.Libs.Tests` with an x64 SDK under Rosetta 2 (see
   [Native x64 tests](#native-x64-tests)).
3. A CLI publish for `osx-x64`, then `scripts/macos/build-app.sh`, and an upload
   of the app bundle zip.
4. On a second macOS runner, for the native arm64 emulator: the whole of
   `tests/SharpEmu.Libs.Tests` with `-p:SharpEmuNativeArm64=true`, then
   `build-app.sh` with `SHARPEMU_MAC_NATIVE_ARM64=1`.

Pushes that only change Markdown or images do not start the workflow. CI does not
set `SHARPEMU_TEST_REQUIRE_DEVICE`, so the device-gated tests do not exercise the
device there. Run them locally before changing the Metal backend. Tags that match `v*` also
publish a release; see [Release use](../release-use.md).

## Game harness

The scripts below are developer tools. They launch a built `SharpEmu.app`, so
build one first ([Building](building.md)).

### `scripts/macos/run-game.sh`

```sh
scripts/macos/run-game.sh <game|path/to/eboot.bin> <tag> <seconds> [keyplan] [ENV=VALUE ...]
```

It runs one game for a bounded time and writes
`artifacts/runs/<timestamp>-<game>-<tag>/`:

- `game.log`, and `game.tlog` (the same lines prefixed with seconds since launch),
- `result.txt` (how the run ended), `run.env` (the settings used),
  `keys.log` (keys sent), `binary-provenance.json`,
- `footprint.log` (physical footprint and resident size once a second),
  `system-mem.log` (paging and memory pressure),
- `frame-times.txt` (one line per guest flip),
- screenshots, when a window-id helper is available (`SHARPEMU_WINID`).

Details:

- The build under test is `SHARPEMU_APP_DIR`
  (default `artifacts/macos/SharpEmu.app/Contents/MacOS`).
- The game aliases `ds`, `sarah`, `octo`, `poppy`, `quake`, `sh`, `superl`,
  `oregon` and `void` map to fixed folder names under `SHARPEMU_GAMES_DIR`
  (default `/Volumes/Untitled/games`). Pass a path to an `eboot.bin` to run any
  game.
- `seconds` is capped at 150. `SHARPEMU_GAME_ENTRY_RUN=1` raises the cap to 600
  and `SHARPEMU_GAME_SESSION_RUN=1` to 2400.
- The key plan is a comma list of `t:key[:hold]` entries, or `-` for none. It is
  delivered through `SHARPEMU_INPUT_FILE`, so the game needs no focus. Phases
  anchored to log lines or flip counts, and named markers, are described in
  `scripts/macos/input-plan.py`.
- Only one game runs at a time on the machine. The script takes a lock
  directory (`SHARPEMU_GAME_LOCK`), waits for other `SharpEmu` processes, and waits
  for the one-minute load average to drop below `SHARPEMU_MAX_LOAD` (default: the
  CPU count) for up to `SHARPEMU_LOAD_WAIT_SECONDS` (default 1800).
- `SHARPEMU_MEM_LIMIT_MB` (default 12288) stops the run when the physical
  footprint exceeds it.
- The game is stopped with SIGTERM, and with SIGKILL only if it is still alive
  10 seconds later. The script notes that a SIGKILL with GPU work in flight has been
  linked to an IOGPU kernel panic, so do not kill a running game by hand.
- `SHARPEMU_MEMSTAT=1` adds a de-duplicated memory breakdown (`memstat.log`). It
  needs `task_for_pid`: either a bundle built with `SHARPEMU_MAC_GET_TASK_ALLOW=1`
  or passwordless `sudo`. The `memstat` tool is built on demand
  (`scripts/macos/build-memstat.sh`).

### `scripts/macos/regress.sh`

```sh
SHARPEMU_APP_DIR=<build> scripts/macos/regress.sh <tag> [game ...]
```

Runs a fixed set of games (default `sarah quake void oregon`) through
`run-game.sh` with fixed key plans and prints one line per game: the median guest
frame rate over the second half of the run, the result, and the run directory.
Run a baseline build and a candidate build with the same games and compare the
lines and the final screenshots (`shot-final.png`).

### `scripts/macos/perf-bench.sh`

```sh
scripts/macos/perf-bench.sh <app-dir> <tag> [plain|prof] [ENV=VALUE ...]
```

One run of the `sh` game through `run-game.sh` with a fixed key plan, followed
by `perf_report.py` over the run directory. It writes `perf-report.md` and
`perf-report.json` for the measured window, and per-segment reports. `prof` mode
adds `SHARPEMU_PROFILE_RENDER=1` and `SHARPEMU_METAL_V2_PROFILE_PASSES=1`, which
cost frame time, so compare `prof` runs only with `prof` runs. The script waits
until no `dotnet build`, `dotnet test`, MSBuild or compiler server is busy, so
do not start a build while it measures.

### Live A/B

One game run can answer "is this site on the critical path?" and "does this switch change frame time?" with the
noise of one boot instead of the ±5% between boots: `SHARPEMU_LIVE_AB` flips live switches in A B B A windows while the
game runs, and `SHARPEMU_DIAG_DELAY` / the `delay.<site>` live switches add a known busy-wait at a named site
(variables, grammar and log lines: `docs/macos/configuration.md`, "Live switches, in-run A/B and the delay probe").
Seconds count from the guest process's start; pick a start at which the game is in the scene to measure (in these
Demon's Souls runs, whose save continues in the world, 150).

```sh
# Is the worker's time per draw on the critical path? 1 and 2 us per draw (~7 and ~14 ms per frame in the tunnel),
# two rounds of 0/1/0/2, 20 s windows: 8 windows from 150 s to 310 s.
SHARPEMU_GAME_ENTRY_RUN=1 scripts/macos/run-game.sh ds wdraw-slope 330 '0:rep:enter:8:2' \
  'SHARPEMU_LIVE_AB=150:20:2:delay.worker_draw=0/1/0/2'
# Negative control for the same run length: the same spin per frame on an idle thread (14000 us = 2 us x ~7000 draws).
SHARPEMU_GAME_ENTRY_RUN=1 scripts/macos/run-game.sh ds idle-slope 330 '0:rep:enter:8:2' \
  'SHARPEMU_LIVE_AB=150:20:2:delay.idle=0/7000/0/14000'
# Draw repeat off against on: three A B B A rounds of 20 s, 12 windows from 150 s to 390 s.
SHARPEMU_GAME_ENTRY_RUN=1 scripts/macos/run-game.sh ds repeat-ab 410 '0:rep:enter:8:2' \
  'SHARPEMU_LIVE_AB=150:20:3:SHARPEMU_DRAW_REPEAT=0|1'
python3 scripts/macos/live-ab-report.py artifacts/runs/*-ds-repeat-ab
```

The report prints, per process (`guest`: guest flip requests, what `frame-times.txt` holds; `gpuhost`: the worker's
published flips plus its busy, GPU and draw counts per frame) and per switch set: the mean of the A windows, of the B
windows, B - A, and B - A for every pair (A1/B1 and A2/B2 of each round) with whether all pairs agree; for a delay it
prints the slope (frame-time change per millisecond of delay per frame). It refuses, and leaves out of every mean, a
window whose change was never acknowledged by the process that owns the switch (`[LIVE-AB] ack ... ok=1`), was
acknowledged after the settle time, or whose delay was applied zero times; a refusal means that window measured the
wrong setting. Still look at the screenshots: a window spent in a menu or a load is not gameplay. Draws per frame must
match between A and B windows (the same view).

By hand, while a game runs: start it with `SHARPEMU_LIVE_CONTROL=<logs folder>/live.txt` (create the file first) and
append `set SHARPEMU_DRAW_REPEAT=0` or `measure 20 no-repeat` lines to it.

The hand-rolled time-sliced alternators (`SHARPEMU_RESOURCE_SLOT_REFRESH_AB_S`, `SHARPEMU_SPIN_NAP_AB_S`)
still work on their own and are not live switches yet.

### Other tools

| Tool | Purpose |
| --- | --- |
| `scripts/macos/games/ds.sh` | Scripted Demon's Souls runs on a private copy of a save, ending in `metrics.json` and `metrics.md` (`ds-metrics.py`). |
| `scripts/macos/perf_report.py` | Turns a run directory into the performance table; `--baseline` adds a before and after comparison. |
| `scripts/macos/live-ab-report.py` | Per-switch A/B means, per-pair differences and delay slopes from the `[LIVE-AB]` window lines of a run (see Live A/B above). |
| `scripts/macos/analyze_pass_profile.py` | Aggregates `[METAL-V2][PASS-PROF]` lines from a `game.log`. |
| `scripts/macos/analyze_dstrace.py` | Analyses a `DSTRACE` run directory. |
| `scripts/macos/footprint.py`, `memstat.py`, `memstat.c` | Physical footprint and de-duplicated memory sampling. |
| `scripts/macos/hud-detect.py` | Detects whether the Demon's Souls in-world HUD is on screen, from a screenshot. |
| `scripts/macos/read-native-fault-trace.py` | Reads the native fault trace of a stopped process. |
| `scripts/macos/metal-submit-latency.m` | Standalone probe of Metal command-buffer scheduling latency. |
| `tools/SharpEmu.Tools.ShaderDump` | Shader decode and dump tool; `check-corpus.sh` retranslates a recorded shader corpus through the Metal path and `xcrun metal`. |
| `tools/SharpEmu.Tools.ShaderCompileBench` | Shader compile benchmark. |
| `tools/SharpEmu.Tools.PackageCacheBench` | The same random reads of a real package, first from its drive and then from the package cache. |
| `tools/SharpEmu.Tools.MacWindowSmoke` | Manual smoke test of the native window and `CAMetalLayer`. |
| `tools/SharpEmu.Tools.UpdaterLive` | Manual run of the in-place updater against the published sharpemu-nightly releases, on a throwaway copy of a bundle (`catalog <sha>`, `update <bundle.app> <tag> [--flip-byte|--wrong-digest|--local-archive <zip>]`; `UPDATERLIVE_FAIL_LAUNCH=1` forces the rollback). Build it with `dotnet build -c Release -o <dir>` and run it from a copy under `<Some>.app/Contents/MacOS` so the `osx-x64-app` stream is chosen. Needs the network (GitHub only); not part of the test suites. |
