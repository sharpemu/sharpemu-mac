<!--
Copyright (C) 2026 SharpEmu Emulator Project
SPDX-License-Identifier: GPL-2.0-or-later
-->

# Game sandbox on macOS

The game sandbox limits what a running game can reach. It is off by default, as upstream ships it. Turn it on with
the launcher setting "Run games in a sandbox", or with `SHARPEMU_SANDBOX=1` on the command line. `SHARPEMU_SANDBOX=0`
forces it off. Upstream's Windows version uses an AppContainer. The macOS version uses Seatbelt (the kernel sandbox
behind App Sandbox), which the process applies to itself.

## What a sandboxed game can do

| | |
| --- | --- |
| Read | the emulator folder or app bundle, the .NET runtime, the game folder or image (`.zar`, `.pkg`, `.exfat`, by path), add-on content and DLC packages beside the game (by path), mods, the game's patch folder or package, the homebrew `modules/libSceLibcInternal.prx`, per-game settings |
| Read and write | `user/savedata/<title>`, `user/pipeline_cache/<title>`, `user/screenshots/<title>`, the logs folder (other titles' `game_logs/<title>` excluded), `user/temp/<app>`, `user/sandbox-temp` (`TMPDIR`), `user/ampr-index`, `user/redzone_cache`, `user/package_cache`, `user/zar-cache`, `user/shader_seeds`, `user/overlay`, Metal's caches in `DARWIN_USER_CACHE_DIR` (for the app, those in its own folder there), folders named by the `SHARPEMU_*_DIR` variables |
| Services | Metal and its compiler service, the window server, the display link, GameController and HID, CoreAudio output, fonts, reading user preferences |
| Refused | every other file of the user, starting a program (also through LaunchServices), network (inbound and outbound), new shared-memory objects, the clipboard, Apple events to other programs |

The plan is computed by `SandboxPlan` from the launch alone (`src/SharpEmu.HLE/Host/Sandbox/`), the same code
upstream's Windows sandbox uses, with the fork's paths: the archive cache and the logs live under the data root, and
every path is resolved first (`/tmp` is `/private/tmp`, a games folder can be a link to another drive). Without a
title id in `sce_sys/param.json`, the whole `user` folder is writable and a warning is logged.

Up to v0.0.10 the GPU work ran in a second process with a profile of its own, and the game's process had neither
Metal nor the window server. SharpEmu is one process now, so the game's code runs beside both. The files it reaches
are the same as before. The old GPU profile could open other programs: `(system-graphics)` grants the LaunchServices
database (`com.apple.lsd.mapdb`), and with it `LSOpenCFURLRef` starts any program, whatever the profile says about
`process-exec`. The profile takes that service back, and RunningBoard, which does the starting.

## When the profile goes on

A Seatbelt profile cannot be lifted, and a sandboxed process can start no other process. So the process confines
itself only after the setup it needs from outside:

1. It plans the launch at startup (`SeatbeltSandbox.PrepareGuest`): it points `TMPDIR` and the caches at the planned
   folders and creates the writable ones.
2. It creates guest memory, loads the game's modules, finishes the upkeep of all titles' saves (old folder layouts,
   interrupted undos) and makes the Metal backend (`BeforeGuestConfine`).
3. It applies the profile right before the first guest instruction (`SharpEmuRuntime.Run`) and logs
   `[SANDBOX][INFO] guest process sandboxed=True`.
4. It closes the connections to system services that were made before and that the profile refuses, and names them in
   the same line. Seatbelt is asked when a service is looked up, not when a message goes over an open connection, and
   AppKit is connected to LaunchServices, RunningBoard and the pasteboard once the window is up. `held-services.c` finds
   the process's XPC connections and asks the profile about each one (`sandbox_check`). When it cannot tell that it found
   them all, the launch fails.

The profile denies by default and imports the system baseline (`system.sb`). Paths are passed as profile
parameters, never spliced into the profile text. A profile that cannot be applied stops the launch with the
reason. There is no unconfined fallback.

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
sheet that names the cause: exit 5 (the plan could not be set up) or exit 3 (macOS refused the profile).

`--sandbox-cleanup` only removes `user/sandbox-temp`. The launcher's "Clear sandbox files" button runs it. Seatbelt
writes no grants or profiles to disk, so nothing else is left behind.

## Proof without a game

`SharpEmu --sandbox-probe <eboot>` applies the real profile to itself and prints what worked and what was refused.
`SeatbeltSandboxProbeTests` (in `SharpEmu.Libs.Tests`) runs it. It opens a window first, as a
game has one by then. It checks:

- Reads of the game, the emulator and the runtime, a lazy assembly load and a native library load.
- Writes to the title's save, game-log, temp and log folders.
- An MSL library, a compute pipeline through Metal's compiler service, and a binary archive in the title's pipeline
  cache.
- Refused: another title's save and game logs, the game folder, the home folder, a file outside the plan, `/bin/ls`,
  a program opened through LaunchServices, the clipboard service, a new shared-memory object and a loopback TCP
  connect.
- A managed null dereference, a shared-memory mapping made before the profile, CoreAudio output, and the access
  log line.

## Known limits

- Seatbelt checks paths. Another title's per-title folders are hidden. The shared caches (`user/ampr-index`,
  `user/redzone_cache`, `user/package_cache`, `user/zar-cache`) are common to all titles, as in upstream's plan.
- The debug server's listening socket exists before the profile goes on, but the profile refuses new connections.
- Crash capture (`SHARPEMU_CRASH_CAPTURE=1`) needs a helper process and is not available.
- A GNM (PS4) game's restart supervisor runs outside the sandbox. It only relaunches, and each relaunched game
  process confines itself.
- `sandbox_init_with_parameters` is a private libSystem call. It has been stable for many years and Chromium and
  WebKit use it. `sandbox-exec` (deprecated, and it applies at exec, before the setup) and App Sandbox (a signed
  container for the whole bundle, with no per-title save folder) were rejected.
