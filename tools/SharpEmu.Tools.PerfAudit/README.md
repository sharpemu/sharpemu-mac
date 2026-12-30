<!-- Copyright (C) 2026 SharpEmu Emulator Project
SPDX-License-Identifier: GPL-2.0-or-later -->

# Synthetic runtime benchmark suite

This packages the CPU/GPU audit harness previously kept under local artifacts.
It generates its own command streams, shader instructions, descriptors and buffers;
no game executable, captured shader or external asset is loaded (`prewarm` reads a
recorded list you give it). It runs on macOS and a native .NET 10 host. Device groups
use real Metal. The scene rig and its programs are the ones of
`tests/SharpEmu.Gpu.Metal.Tests/Scenes`, linked, not copied.
The executable has its own assembly name and cannot overwrite the Metal test DLL.

```sh
~/.dotnet/dotnet build tools/SharpEmu.Tools.PerfAudit -c Release -m:2 -p:UseSharedCompilation=false -nr:false
# Short runtime check (memory/lookup groups also use Metal); not a timing acceptance run.
~/.dotnet/dotnet artifacts/bin/Release/net10.0/SharpEmu.Tools.PerfAudit.dll pm4,plan,mat,queue,mem,lookup,misc,w8,xlate,wranges --quick
# Fabricated triangle through the real Metal backend.
~/.dotnet/dotnet artifacts/bin/Release/net10.0/SharpEmu.Tools.PerfAudit.dll smoke
# Warm translator comparison; run each source revision in alternating order.
~/.dotnet/dotnet artifacts/bin/Release/net10.0/SharpEmu.Tools.PerfAudit.dll xlate --warmup=5000
```

| Selector | Work measured |
|---|---|
| `pm4` | Register snapshots, command interpretation and index expansion |
| `plan` | Draw/dispatch planning with fabricated host services |
| `mat` | Resource materialization, cold/stale/hit/ring cases |
| `queue` | Command queue and worker handoffs |
| `mem` | Guest memory translation, protection and copying |
| `lookup` | Pipeline identities, keys and dictionary probes |
| `misc` | Monitor and other small runtime costs |
| `w8` | Staged range/cache behavior |
| `xlate` | Single, fragmented and strided guest view layouts |
| `wranges` | GPU-written range tracking |
| `labels` | Held-label overlap lookup, exact scan versus bounded page filter |
| `shmap` | Dictionary versus standalone dense shader-register map candidate; shared interface dispatch |
| `metal` | Raw Metal binding/encoding and submission timings |
| `e2e` | Generated textured draws through the interpreter and Metal backend |
| `gword` | Synthetic GPU-word wait path |
| `smoke` | One generated triangle and pixel readback |
| `front` | What the resolver and the command stream do at every draw: code compares |
| `frame` | Whole synthetic frames, threaded as in a title; see below |
| `prewarm` | The shader prewarm over a recorded list, by stage; see below |

`all` selects the original broad suite; `xlate`, `wranges` and `gword` are explicit
additional selectors. `e2e` accepts `--scenarios=ID,...`, `--soak=SECONDS` and
`--allocs`; inspect its source for scenario IDs. `--quick` reduces warmup and
sampling for smoke checks only. The normal harness uses five 150 ms samples and
700 ms minimum warmup; use `--warmup=5000` for comparisons. Report the process
architecture, runtime, source revisions, tiering/PGO and switches with results.

## Whole frames: `frame`

```sh
D=artifacts/bin/Release/net10.0/SharpEmu.Tools.PerfAudit.dll
lockf -k ~/.sharpemu/device-test.lock ~/.dotnet/dotnet $D frame --shape=ds
lockf -k ~/.sharpemu/device-test.lock ~/.dotnet/dotnet $D frame --shape=open --ab=SHARPEMU_TAKE_REPAIR=0,1
```

`ds` has the counts of Demon's Souls' frame in game: 7,100 draws, 1,000 dispatches, 69 compute
encoders, 54 passes (shadows, a depth prepass, a G-buffer of five and six targets, a post chain) in 39
submissions. `open` has those of an open-world title: 1,900 draws, half of them with counts a dispatch of
the frame wrote, 2,800 dispatches of 120 programs with many images and guest pointers, and three labels a
frame that the guest waits for before it submits the rest. The programs are ours; binding counts, not
content, are what they share with a title, and the targets are small (`--edge=512`), so GPU times are not
a title's. Half of the geometry draws write their user data alone, and a third find other words in their vertex buffer table than
the last time, as in Demon's Souls, and the programs are filled up to a title's length: the resolver compares a program's code at every draw.
The `resolves:` lines say how many jobs each way of answering took; compare them with `resolve_delta`, `resolve_memo` and
`resolve_shapes` of a title's log.

A guest thread writes and submits, the command stream thread parses, the resolvers plan, the worker's own loop
(`MetalV2Presenter.RunWorkerStep`) records, the GPU runs it and the flip copies the picture. Printed per
frame: CPU time and instructions of each thread, how long the guest waited and the worker was parked,
allocations and GC pauses, passes, encoders, barriers and command buffers, GPU busy and idle time, and the
time from the guest's submission to the GPU's start and to a label. The last line hashes the picture of
every window; `DIFFERS` between the arms is a wrong frame.

`--ab=SWITCH=a,b` alternates a live switch (`LiveSwitch.cs`) between windows of `--frames=12` frames,
A B B A, for `--seconds=40`, each window from a drained pipeline. Without it both arms are the same and the
difference column is the noise of the machine: read it first. Instructions hold on a busy machine; times do not.
`--inflight=1` lets the guest wait for each frame, which makes the submission-to-GPU time exact.

## The shader prewarm: `prewarm`

```sh
~/.dotnet/dotnet $D prewarm --list=<folder of shader-prewarm-*> --work=<scratch folder> [--stride=16] [--passes=3]
```

Runs the recorded compute shaders of a list (`<data root>/user/pipeline_cache/<title ID>/metal-v2`, copied
first) through the prewarm's own code with caches of its own in the work folder. The first pass is a start with
nothing on disk, the next ones are warm starts. It prints the thread time of each stage, checks that each pass
comes to the same source, then measures the check of the prewarm index and the planning it leaves for behind the
game. It compiles no Metal library. `--stride=n` takes every nth program. Lists are game data: keep them out of the repository.

Run one benchmark/build/test process at a time on a quiet machine; follow the
shared validation lock/queue when coordinating workers. Warm both arms, alternate
A/B/B/A, retain every sample and allocation count, and compare controls for drift.
The printed p95 is a percentile of run averages, not individual operation latency.
The scaled-cost column uses illustrative counts (6,331 draws / 2,700 dispatches);
it does not measure a game frame, predict FPS, or account for overlapping work.

On macOS, `SHARPEMU_BENCH_THREAD_CPU=1` additionally prints paired per-run
`ns_op` (calling-thread CPU time) and `wall_ns_op` samples. The regular summary
table continues to report elapsed wall time. CPU time uses Darwin's
`THREAD_BASIC_INFO` seconds/microseconds; it excludes descheduling and work on other threads,
including background resolvers, GC workers and the GPU. It does not remove
frequency, cache, JIT or core-placement effects. Retain both measurements and
unchanged controls when investigating a busy host; lower CPU time alone is not
evidence of higher game FPS. This diagnostic currently rejects non-macOS hosts.
The earlier `CLOCK_THREAD_CPUTIME_ID` implementation returned unscaled ticks
under Rosetta on the measured M4 host, despite its nanosecond API. Both native
and translated builds now use the explicit-unit Mach counters; do not interpret
old Rosetta clock samples as nanoseconds.

For the final cold-admission A/B experiment, use the dedicated
[materialization harness](../SharpEmu.Tools.MaterializationBench/README.md), whose
sampling and counters match the published final result. Historical measurements
were made with the corresponding historical source, not this newly packaged binary.
See [benchmark results and scope](../../docs/performance/benchmark-index.md).

The `labels` selector uses fixed parameters: 20,000 warmup pairs followed by four
alternating trials of 100,000 lookups for each list size and overlap shape. It
prints nanoseconds and allocations per lookup plus filter insertion/reset cost;
`--quick` does not alter this selector. To match the native ARM64 lookup experiment,
publish this tool for `osx-arm64` with `--self-contained true` and
`-p:PublishReadyToRun=false`, then run the resulting executable with
`DOTNET_TieredCompilation=0` and selector `labels`. The original measurement used
a standalone build of the same benchmark body linked to `MetalPageRangeFilter.cs`;
packaged-tool validation is recorded separately.

## The file table: `files`

    SharpEmu.Tools.PerfAudit files --work=DIR [--files=40000] [--warm=0]

A title resolves every asset path to an id and a size before its first frame (Demon's Souls: some 223,000 paths). The bench
writes a tree of small files to `DIR/app0` and resolves it in the three steps of the emulator: guest path to host path, host path
to size, both to an id. It reports time, instructions, cycles and allocated bytes a path for each step, twice: the second pass
is answered from what the first one remembered. Before it the directories are listed as at a start of the emulator; `--warm=0`
leaves that to the resolutions, as for a guest that gets ahead of the listing threads (`SHARPEMU_DIR_INDEX_BULK=0` is the
listing through .NET's enumerator). The guest's own code around the call is not part of it.
