<!--
Copyright (C) 2026 SharpEmu Emulator Project
SPDX-License-Identifier: GPL-2.0-or-later
-->

# Frame recording and replay

Plays a few recorded frames of a game again without the game, through the same command stream thread, program resolver, GPU worker and
Metal backend, in a tool of its own (`tools/SharpEmu.Tools.FrameReplay`). A speed idea is measured on whole frames in a minute or two, and
a wrong picture can be looked at again and again. The recording is what the guest gave the GPU side; programs are translated by the build
that replays.

## Record

Start the game with a folder and a live control file (the file must exist), then ask for the frames at the scene:

```sh
scripts/macos/run-game.sh <game> <tag> <seconds> <keyplan> \
  SHARPEMU_FRAME_RECORD_DIR=<folder> SHARPEMU_LIVE_CONTROL=<control file>
echo 'set SHARPEMU_FRAME_RECORD=4' >> <control file>
```

Without the folder nothing is recorded, and no code of the recorder runs. A recording is given up when it grows past 12 GiB
(`SHARPEMU_FRAME_RECORD_MAX_GB`) or leaves less than 40 GiB of the disk free.

The game stands still while guest memory is written (gigabytes; the log says how long it took), then runs on slowly for the recorded
frames. `[FRAME-RECORD][INFO] done: <folder>/frames-<time>-<pid>` ends it. `[FRAME-RECORD][ERROR] no recording: ...` says why there
is none, with every reason met; nothing half written stays. The frame rate of a run that recorded is no measurement.

One request is enough. A `[WARN] no start at frame boundary ...` line means that it goes on at the next frame, for 60 s at most, and
`the recording broke off` that it begins again, twice at most. Do not write the switch a second time meanwhile. A recording that stands
still is given up: when the game sends nothing for 20 s, when the frames take more than 180 s, or when no frame boundary
comes for 60 s after the request. The error then says what each queue waits for, and every page is let go.

## Replay

```sh
dotnet build tools/SharpEmu.Tools.FrameReplay -c Release
scripts/macos/replay-frames.sh <recording>
scripts/macos/replay-frames.sh <recording> --warm -- SHARPEMU_X=0 -- SHARPEMU_X=1
scripts/macos/replay-frames.sh <recording> --warm -- HOST=<folder of an old build> -- HOST=<folder of a new build>
scripts/macos/replay-frames.sh <recording> --encoders --loops 12 -- SHARPEMU_X=0 -- SHARPEMU_X=1
scripts/macos/replay-frames.sh <recording> --hash --pictures --dump 0x<address>:0x<bytes>
```

```sh
scripts/macos/replay-frames.sh <recording> --switch SHARPEMU_X=0,1
```

Each arm is a process of its own; two arms run ABBA. A build is the folder that holds `SharpEmu.FrameReplay`
(`artifacts/bin/Release/net10.0`): copy it elsewhere before the next build replaces it. The script takes the machine's device lock for each
run by itself (`SHARPEMU_DEVICE_LOCK`), waits while a game runs and until 7000 MB of memory are free (`SHARPEMU_REPLAY_FREE_MB`, 30 minutes at most), and ends a run after `--limit` seconds. The replay takes over the `SHARPEMU_*` settings of the recorded process unless
they are given, and says so. All other settings work as in the game: `SHARPEMU_METAL_V2_PROFILE_PASSES=1` for the pass profile
(`SHARPEMU_METAL_V2_PROFILE_SHADERS=1` is refused),
`SHARPEMU_METAL_V2_DUMP_TARGETS` for render targets, `SHARPEMU_LIVE_CONTROL` for live switches. The replay has a pipeline cache of its own in
`artifacts/replays/data-root` (`--data-root` names another folder). `--warm` fills it before anything counts: without it the first pass compiles
the frame's programs, and the first run of a new arm is slower than the later ones.

One line per pass and a `RESULT` line at the end:

| Field | What it is |
| --- | --- |
| `frame_ms` | From flip to flip on the GPU, the mean of a pass; the pass divided by its frames when they show nothing. |
| `pass_ms` | A pass from its first submission until the GPU is idle. |
| `gpu_ms` | Time the GPU was busy per frame, for the frames between the first flip and the last; the pass divided by its frames when they show nothing. For each of these frames the median over the passes, then their mean. |
| `gpu_least_ms` | The same with the fastest pass of each frame in place of the median. |
| `gpu2_ms`, `gpu3_ms`, ... | The median of the second recorded frame, the third, ... |
| `worker_cpu_ms`, `resolver_cpu_ms`, `stream_cpu_ms` | CPU time per frame of the GPU worker, all program resolvers, the command stream thread. |
| `worker_minstr`, `resolver_minstr`, `stream_minstr` | Millions of instructions the same threads ran per frame. On a busy machine these hold still where the times do not. |
| `unknown_answers` | Questions of the GPU side the recording has no answer to. |
| `paged_mb` | What the whole machine fetched from compressed memory and the swap file during the run (added by the script). A replay holds about 11 GB; past 8 GB of paging the script says that the run is no measurement. |
| `memory` | With `--hash`: guest memory after the first pass, as one number. Equal runs of most titles differ in it, because a frame depends in part on what the GPU finishes first. `--hash` therefore compares the runs page by page and names what differs between two arms while the runs of each arm agree. |

A run that fails, or takes longer than `--limit` seconds, ends with an error, and the script with it.

The first 14 of the 30 passes do not count: the .NET runtime still compiles the hot code (worker CPU falls by half meanwhile). Of 14
passes or fewer the first half does not count. The very first pass is slow whatever the caches hold, it finds the order (below). With several rounds the summary has a line `+-` under each arm, half the distance from its lowest to its highest round.
A difference between two arms that is not clearly larger says nothing. CPU times are lower than in the game, where the guest's
threads take the same cores; compare arm with arm, not a replay with a game.

In the replay the GPU waits for the CPU more than in the game, and where it idles its clock falls: the same dispatch can then take
twice as long. `--keep-busy` gives the GPU short pieces of arithmetic wherever the recording leaves it idle, from the second pass on. A commit of the recording's
work waits for the piece under way, and none starts before that work is finished; the line `kept busy` behind each pass says how much
time both had on the GPU nevertheless. The pieces count for no `gpu` field. `frame_ms` and `pass_ms` grow by the waits.

`--switch NAME=a,b` compares two values of a [live switch](configuration.md) within one process: the passes take them in the order
A B B A, and each group of four gives one difference. What else the machine does meets both alike, so on a busy machine this tells more
than two processes. The line of each figure has both medians, the median of the differences and their middle half.

`--encoders` compares the arms encoder by encoder, with `--keep-busy` and the pass profile for every arm. This is the figure for small
gains; `gpu_ms` of equal runs swings too much. An encoder's figure is the least over the passes that count. The table names the encoders
of 1 ms and more, the largest differences first, and puts `*` where the difference is more than the arms' own runs are apart.
`encoders.txt` in the output folder has all of them with every shader. Where an encoder ends depends in part on the timing. What was
not cut alike in every run stands in one row of its own. `replay-encoders.py <output folder>` prints the table again.

The pass profile names only the six most frequent programs of an encoder, so it does not tell what one program costs. For that every
dispatch gets an encoder of its own (this changes the scheduling: weights, no frame times), and `replay-programs.py` makes the table:

```sh
scripts/macos/replay-frames.sh <recording> --keep-busy --loops 8 --warm-up 0 --out <split> -- SHARPEMU_METAL_V2_PROFILE_PASSES=1 \
  SHARPEMU_METAL_V2_PROFILE_SPLIT_COMPUTE=1 SHARPEMU_METAL_V2_PROFILE_PASSES_MIN_US=0
scripts/macos/replay-programs.py <split>
```

A program's ms a frame are those of the least time each of its dispatches had over the passes, so all passes may count (`--warm-up 0`)
and a run whose time was up is of use with the passes it finished.

`--dump` writes the range three times: as it was recorded (`replay-start-0x<address>.bin`), and after the first and the last pass.

`--pictures` writes the last frame of the first pass and of the last (`replay-first.png`, `replay-last.png`). Every pass begins from the same memory.

## How it works

A recording begins at a frame boundary, with every queue between two submissions. `pages.bin` has guest memory (the pages that are not
zero, LZ4), `state.bin` the mappings, the queues' registers, the programs' headers and which metadata clears were taken already.
`events.bin` has, in order, what the guest's calls gave the GPU side, what its CPU stored, and where it could first see each label, interrupt,
flip and frame boundary.

The tool maps guest memory at the guest's addresses, takes the state over and gives the submissions to the backend as the title's calls
do. A store goes the way the guest's goes: a watched page is let go through the fault path first. `header.json` says by its protocol how
the records are laid out: 29 is a recording from the time when the GPU side was a process of its own, 30 one of a single process.

The replay is as fast as the GPU side allows. It waits only where the guest could have: a label seen in the recording has to be
there again before anything the guest did after it.

The recorder looks for labels every millisecond, and for stores less often when a look is expensive. A store the GPU waited for and
the label it answered with can so be recorded the wrong way round, label first. Never the other way. When the replay waits for a label
while the GPU stands at a word that one of the next recorded stores writes, those stores go first, in this and every later pass. The log
counts them.

A label may be gone when the replay looks, because later GPU work wrote over it. It counts as seen once the GPU work that wrote it is
finished, unless the guest stored to the same memory since.

A title fills in packets while the GPU already runs the buffer they stand in, and keeps the GPU from them by a gate: a `REWIND`, or
a label it waits for. A recording has the outcome of those stores and not each of them, and the replayed GPU may be further than the
recorded one was. So in the replay the guest goes first. A command stream passes a gate only while the guest waits for something no
stream has come to yet, and stands at a gate while the guest stores. For a flip, an interrupt or a call the streams pass one gate at a
time, each once the GPU has nothing left to do. This makes the GPU wait a little between two pieces of a frame, which `frame_ms` has
and `gpu_ms` has not.

Between two passes everything goes back to the first frame: mappings, registers, and all of guest memory, what the GPU wrote too.
A title keeps lists, counters and last frame's results in memory that only the GPU writes. So every pass is the recorded one. The images
are uploaded again in the first frame of each pass, which the game did not do; `frame_ms` and `gpu_ms` begin behind it.

## How a recording is made

At a frame boundary every queue finishes the submissions it was given, so none of them is inside one, wherever in a submission the
flip stood. When a queue cannot (it waits for something the guest does only later), the log says what each queue waits for and the
next boundary is tried. Then the GPU finishes, every image the cache owns is written back to guest memory, and memory and state are saved.

A guest store is found by watching pages, as the caches do: the first store into a watched page faults, the recorder keeps the page as it
was, compares it at each look, and watches it again once it stays the same. What changed to a value the GPU was told to write there is
the GPU's. The emulator stores for the guest through a view of the memory that no watch covers, so these stores say so themselves.

A thread's stack is never watched: these pages are compared at each frame boundary. What a game puts on a stack for the GPU to read
within a frame is seen at the frame's end only. A game that switches stacks itself, without `libSceFiber`, is not covered.

## What makes it fail, and what it cannot tell

It ends with an error and exit code 5, never with a guess, when a file is missing or cut short, when a structure the state holds is
laid out in a way this build does not know (`PlainGraph`: older layouts are named where they are read, `AllowShorter` and `AllowFormer`), when a store or a wait names memory the recording does not map, and when
something the recording saw happen does not come within 60 s of the last finished GPU work or compile, or the GPU stands still for 5 s without it. The message names what is
there instead, and what each queue waits for.

A label that packets write may be past the recorded value when the replay looks: a later recorded value then says that the GPU went
by. When nothing had written the earlier one, the log ends with a `WARNING` that names it: this build writes something else there.
For a label that no packet writes, a counter in a shader for example, this cannot be told: a value missed because the GPU was quick
looks like one that never came. When all recorded values of such a label only grow, a greater one counts as past it once the GPU has nothing
left to do. The log only counts these (`labels that no packet writes held a later value already`).

The header (`header.json`) and the log name what is known to be inexact:

- `Lost`: images whose content cannot be written to guest memory (multisampled ones, for example).
- `UnexplainedPages`: pages that changed with no known writer.
- `AmbiguousBytes`: guest stores into pages a GPU write also covers. They are replayed as stores of the guest.
- An image format that is widened on the host goes through its guest format once, as after any write-back.
- The display is always ready, so no display wait holds a queue, and the guest needs no time: frame times are those of the GPU
  side alone.
- The guest's threads, the title's audio and its file reads are not there. Nothing is said about their CPU time, and nothing about how they
  and the GPU side slow each other down.
- A build that needs another answer of the guest's libraries, or reads memory the recorded build never read back, can differ from the game.
  A gain is an estimate until a run of the game confirms it.

A recording holds the memory of a commercial game: it stays on the machine it was made on.
