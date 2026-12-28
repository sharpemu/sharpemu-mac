<!--
Copyright (C) 2026 SharpEmu Emulator Project
SPDX-License-Identifier: GPL-2.0-or-later
-->

# Game sandbox on macOS

The macOS version cannot run a game in the sandbox at present. `SHARPEMU_SANDBOX=1` is refused with exit code 5,
and the launcher shows its sandbox setting only to those who had switched it on, so they can switch it off. A game is
never run unconfined after the sandbox was asked for. On Windows, upstream's AppContainer sandbox is unchanged.

The reason: the profile below confines the game but refuses Metal, its compiler service, the window server and
GameController. While the GPU work ran in a second process, that process had a profile of its own with exactly those
rights. SharpEmu is one process now, so the sandbox needs one profile that grants both sets, checked with real games.

## What is there

`SandboxPlan` computes from the launch alone what a game may reach (`src/SharpEmu.HLE/Host/Sandbox/`), the same code
the Windows sandbox uses, with the paths of the macOS version. `SeatbeltSandbox` turns the plan into a Seatbelt profile
(the kernel sandbox behind App Sandbox) that a process applies to itself and cannot lift:

| | |
| --- | --- |
| Read | the emulator folder or app bundle, the .NET runtime, the game folder or image (`.zar`, `.pkg`, `.exfat`, by path), add-on content and DLC packages beside the game (by path), mods, the game's patch folder or package, the homebrew `modules/libSceLibcInternal.prx`, per-game settings |
| Read and write | `user/savedata/<title>`, `user/pipeline_cache/<title>`, `user/screenshots/<title>`, the logs folder (other titles' `game_logs/<title>` excluded), `user/temp/<app>`, `user/sandbox-temp` (`TMPDIR`), `user/ampr-index`, `user/redzone_cache`, `user/package_cache`, `user/zar-cache`, `user/shader_seeds`, `user/overlay`, folders named by the `SHARPEMU_*_DIR` variables |
| Services | CoreAudio output, the DualSense HID route, fonts |
| Refused | every other file of the user, starting a program, network (inbound and outbound), new shared-memory objects |

The profile denies by default and imports the system baseline (`system.sb`). Paths are passed as profile parameters,
never spliced into the profile text. Without a title id in `sce_sys/param.json` the whole `user` folder is writable
and a warning is logged.

`--sandbox-cleanup` removes `user/sandbox-temp`. Seatbelt writes no grants or profiles to disk, so nothing else is
left behind.

## Proof without a game

`SharpEmu --sandbox-probe <eboot>` applies the profile to itself and prints what worked and what was refused.
`SeatbeltSandboxProbeTests` (in `SharpEmu.Libs.Tests`) runs it. It checks:

- Reads of the game, the emulator and the runtime, a lazy assembly load and a native library load.
- Writes to the title's save, game-log, temp and log folders.
- Refused: another title's save and game logs, the game folder, the home folder, a file outside the plan, `/bin/ls`,
  a new shared-memory object and a loopback TCP connect.
- A managed null dereference, a shared-memory mapping made before the profile, CoreAudio output, and the access
  log line.

`sandbox_init_with_parameters` is a private libSystem call. It has been stable for many years and Chromium and WebKit
use it.
