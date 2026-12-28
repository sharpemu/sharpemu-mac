<!--
Copyright (C) 2026 SharpEmu Emulator Project
SPDX-License-Identifier: GPL-2.0-or-later
-->

# Game sandbox on macOS

The game sandbox limits what a running game can reach. It is off by default, as upstream ships it. Turn it on with
the launcher setting "Run games in a sandbox", or with `SHARPEMU_SANDBOX=1` on the command line. `SHARPEMU_SANDBOX=0`
forces it off. Upstream's Windows version uses an AppContainer. The macOS version uses Seatbelt (the kernel sandbox
behind App Sandbox), which each process applies to itself.

## What a sandboxed game can do

| | Guest process (A, x86-64 under Rosetta) | GPU process (B, arm64) |
| --- | --- | --- |
| Read | the emulator folder or app bundle, the .NET runtime, the game folder or image (`.zar`, `.pkg`, `.exfat`, by path), add-on content and DLC packages beside the game (by path), mods, the game's patch folder or package, the homebrew `modules/libSceLibcInternal.prx`, per-game settings | its own folder, the .NET runtime |
| Read and write | `user/savedata/<title>`, `user/pipeline_cache/<title>`, `user/screenshots/<title>`, the logs folder (other titles' `game_logs/<title>` excluded), `user/temp/<app>`, `user/sandbox-temp` (`TMPDIR`), `user/ampr-index`, `user/redzone_cache`, `user/package_cache`, `user/zar-cache`, `user/shader_seeds`, `user/overlay`, folders named by the `SHARPEMU_*_DIR` variables | `user/pipeline_cache/<title>`, `user/shader_seeds`, the logs folder, `user/sandbox-temp`, Metal's caches in `DARWIN_USER_CACHE_DIR` |
| Services | CoreAudio output, the DualSense HID route, fonts | Metal and its compiler service, the window server, the display link, GameController and HID |
| Refused | every other file of the user, starting a program, network (inbound and outbound), new shared-memory objects | game files, save data, every other file of the user, starting a program, network |

The plan is computed by `SandboxPlan` from the launch alone (`src/SharpEmu.HLE/Host/Sandbox/`), the same code
upstream's Windows sandbox uses, with the fork's paths: the archive cache and the logs live under the data root, and
every path is resolved first (`/tmp` is `/private/tmp`, a games folder can be a link to another drive). Without a
title id in `sce_sys/param.json`, the whole `user` folder is writable and a warning is logged.

## When the profile goes on

A Seatbelt profile cannot be lifted, and a sandboxed process can start no other process. So each process confines
itself only after the setup it needs from outside:

1. A plans the launch at startup (`SeatbeltSandbox.PrepareGuest`): it points `TMPDIR` and the caches at the planned
   folders and creates the writable ones.
2. A creates guest memory, serves it to B under a Mach bootstrap name, loads the game's modules, and starts the GPU
   process. Without the sandbox this happens at the first GPU call; with it, A starts B now (`BeforeGuestConfine`).
3. B connects the guest memory and builds the Metal backend, then applies its own profile (`ConfineGpuHost`). It
   never inherits A's grants.
4. A applies the guest profile right before the first guest instruction (`SharpEmuRuntime.Run`) and logs
   `[SANDBOX][INFO] guest process sandboxed=True`.

Each profile denies by default and imports the system baseline (`system.sb`). Paths are passed as profile
parameters, never spliced into the profile text. A profile that cannot be applied stops the launch with the
reason. There is no unconfined fallback. The sandbox also needs the GPU process: with `SHARPEMU_GPU_PROCESS=0` the
launch is refused.

## Violations

A file call the profile refuses fails with `EPERM`. The guest sees the same errno as without the sandbox. Where the
HLE turns that into a guest error (save data, kernel file calls, libc stdio, AvPlayer, the APR registry), the path is
logged once as `[SANDBOX][WARN] blocked access to <path>`, up to 50 paths (`SandboxAccessLog`). The kernel also
logs every denial to the unified log:
`log stream --predicate 'sender == "Sandbox" AND eventMessage CONTAINS "SharpEmu"'`.

The launcher reads both for a sandboxed game. It streams the unified log (no extra privileges needed) for the
emulator process and its children, and lists each refusal once in its console, up to 50. A program the game could
not start, and the first file the game itself was refused, each raise a short notice over the game window, once per
run. The game keeps running. At exit the console gives the count. A launch that fails because of the sandbox gets a
sheet that names the cause: exit 5 (the plan could not be set up, or `SHARPEMU_GPU_PROCESS=0`) or exit 3 (macOS
refused the profile, or the GPU host was not running when the game was confined).

`--sandbox-cleanup` only removes `user/sandbox-temp`. The launcher's "Clear sandbox files" button runs it. Seatbelt writes no grants or profiles to disk, so nothing else
is left behind.

## Proof without a game

`SharpEmu --sandbox-probe <eboot>` and `SharpEmu.GpuHost --sandbox-probe <title>` apply the real profiles to
themselves and print what worked and what was refused. `SeatbeltSandboxProbeTests` (in `SharpEmu.Libs.Tests`) runs
both. The guest probe checks:

- Reads of the game, the emulator and the runtime, and a lazy assembly load.
- Writes to the title's save, game-log, temp and log folders.
- Refused: another title's save and game logs, the game folder, the home folder, a file outside the plan, `/bin/ls`,
  and a loopback TCP connect.
- A generated x86-64 function, run and then patched (Rosetta translates new code under the profile).
- A `ud2` and a guard-page load, both recovered through the fork's POSIX fault bridge, before and after a managed null
  dereference on the same thread.
- A managed null dereference, the shared-memory mapping made before the profile, CoreAudio output, and the access
  log line.

The GPU host probe compiles MSL, builds a compute pipeline through Metal's compiler service, and writes a binary
archive into the title's pipeline cache. It is refused the game files, the saves, `/bin/ls` and TCP.

## Known limits

- Not checked with a real title yet: a full boot, a DualSense (HID audio route, Bluetooth), GameController
  enumeration and window interaction under B's profile, and paths that only a game touches.
  Watch the unified log for denials.
- Seatbelt checks paths. Another title's per-title folders are hidden. The shared caches (`user/ampr-index`,
  `user/redzone_cache`, `user/package_cache`, `user/zar-cache`) are common to all titles, as in upstream's plan.
- The debug server's listening socket exists before the profile goes on, but the profile refuses new connections.
- Crash capture (`SHARPEMU_CRASH_CAPTURE=1`) needs a helper process and is not available.
- A GNM (PS4) game's restart supervisor runs outside the sandbox. It only relaunches, and each relaunched game
  process confines itself.
- `sandbox_init_with_parameters` is a private libSystem call. It has been stable for many years and Chromium and
  WebKit use it. `sandbox-exec` (deprecated, and it applies at exec, before the setup) and App Sandbox (a signed
  container for the whole bundle, with no per-title save folder) were rejected.
