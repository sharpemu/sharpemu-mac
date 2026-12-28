<!--
Copyright (C) 2026 SharpEmu Emulator Project
SPDX-License-Identifier: GPL-2.0-or-later
-->

# Running games on macOS

SharpEmu is an experimental emulator. Compatibility and performance vary by game
and by Mac. Use only games you dumped from a console you own.

## Starting SharpEmu

**GUI.** Open `SharpEmu.app`, or run the `SharpEmu` executable with no
arguments. Add your game folders in the library settings, then select a game and
press Play. Environment variables can be set globally or per game in the GUI; see
[Configuration](configuration.md).

**Command line.** Pass the game's `eboot.bin` (or a `.zar` archive):

```sh
SharpEmu.app/Contents/MacOS/SharpEmu "/path/to/game/eboot.bin" --log-file
```

The CLI usage line, as printed by the program:

```text
SharpEmu.CLI [--strict] [--precompile-only] [--shader-prewarm-hold]
  [--shader-cache=<on|off>] [--shader-learn=<on|off>] [--trace-imports[=N]]
  [--cpu-engine=<native>] [--console=<ps5>] [--console-language=<language>]
  [--log-level=<level>] [--log-file[=<path>]]
  [--window-mode=<windowed|borderless|exclusive>] [--resolution=<WIDTHxHEIGHT>]
  [--display=<N>] [--refresh-rate=<HZ>] [--scaling=<fit|cover|stretch|integer>]
  [--vsync=<on|off>] [--hdr=<auto|on|off>] [--overlay=<on|off>]
  [--overlay-mode=<full|minimal|titlebar>]
  [--overlay-corner=<topleft|topright|bottomright|bottomleft>]
  [--debug-server[=host:port]] <path-to-eboot.bin|path-to-game.zar>
```

The GUI passes the saved video options to the game process with these same
flags. `--shader-cache`, `--shader-learn`, `--precompile-only` and
`--shader-prewarm-hold` control the shader caches; see
[Shader caches](#caches-and-data).

The process exits with a non-zero code when it cannot start: 1 for bad
arguments, 2 when the `eboot.bin` file does not exist, 3 when the video options
cannot be applied, and 5 when the host process is not x86-64.

## Game layouts

SharpEmu loads a game from a dumped application folder: the folder that
contains `eboot.bin`, with `sce_sys/param.json` (title, title ID, version),
`sce_sys/icon0.png` and the game's data and modules beside it. `/app0` is
mounted at that folder.

The library scans each configured folder recursively, to a depth of 8, for
`eboot.bin` files and `*.zar` archives.

A `.zar` is a read-only archive of a whole game folder, compressed in 64 KiB
blocks (the ZArchive format). It must contain `eboot.bin` at its root. Guest
reads come from the archive; `eboot.bin`, the modules and `sce_sys` are also
unpacked to a cache folder at `user/zar-cache/<archive name>` under the data
root, which is rebuilt if the archive changes. The GUI can pack a game folder
into a `.zar` (`src/SharpEmu.GUI/ZarPackDialog.axaml.cs`).

Game patches are described in [Game patches](../patches.md).

Mods are described in [Game mods](../mods.md). On macOS a mod's file names are
matched the way the game volume matches the game's own: without regard to case
on a case-insensitive volume (the APFS default), exactly on a case-sensitive one.

**Create shortcut** in a game's context menu puts `<game name>.app` on the
Desktop: a small application bundle with the game's cover as its icon, whose
launcher starts SharpEmu with `--shortcut <game path>`. The shortcut holds the
absolute paths of SharpEmu and of the game, so it stops working when either is
moved; delete it and create it again.

## Input

Keyboard input reaches the game only while the SharpEmu window has focus.
Command chords are left to the menu bar and never reach the guest.

| PS5 control | Keys |
| --- | --- |
| D-pad | Arrow keys |
| Cross / Circle | Z or Return / X or Escape |
| Square / Triangle | C / V |
| L1 / R1 | Q / E |
| L2 / R2 (digital) | R / F |
| Options | Tab or Backspace |
| Left stick | W A S D |
| Right stick | I J K L |

Game controllers are read through the GameController framework. The code
for DualSense lightbar, haptics and adaptive triggers is in
`src/platforms/macos/SharpEmu.Platform.MacOS/Input/`.

### Controller and keyboard mapping

**Options → Controllers** works on macOS as on Windows and Linux: pick the
controller the game uses (or keyboard only), rebind any PS5 input by pressing
the element to use, set stick dead zones, bind the two touch-pad halves, and
remap the keyboard. Every controller the GameController framework lists is
offered (DualSense, DualShock 4, Xbox, Switch Pro and the other pads macOS
supports); a controller it does not recognise does not appear, on the launcher
page or in the game.

GameController reports logical elements, so a macOS controller is presented in
a fixed layout: `b0`-`b16` are button A, B, X, Y, L1, R1, L3, R3, the
Create/Share (options) button, Options (menu), the home button, the touch-pad
click, the four paddles and the Xbox share button; `a0`-`a3` the sticks (Y grows
downward), `a4`/`a5` the triggers; `h0` the d-pad. The page shows the names
GameController gives these elements. A profile is keyed by an identity made from
the product category, the profile class and the element set (it begins with
`4743`), so it survives renaming the pad in Bluetooth settings, and two identical
pads share it.

The settings file is shared with the other platforms: profiles written on
Windows or Linux (SDL identities and indices) are kept unchanged on a Mac and do
not apply to its controllers, and the reverse; the keyboard layout and mouse
settings apply everywhere.

Changes made while a game runs reach it within 50 ms through a small file under
`user/input-channel/` that the game's sandbox may only read; dead-zone changes
made in the in-game menu come back to the launcher and are saved. The file is
removed when the game exits.

Window shortcuts:

| Key | Action |
| --- | --- |
| F1 | Show or hide the [performance display](../performance-overlay.md) |
| F2 | Cycle the performance display's preset |
| F3 | Edit the performance display's layout |
| F4 | Pause the performance display's graphs |
| F5 | Take a screenshot |
| F6 | Open or close the pause menu |
| F11 | Toggle native full screen |
| F12 | Record a Metal GPU trace of the next frames (needs `MTL_CAPTURE_ENABLED=1`) |
| Command+Q | Close the window |

Upstream opens the pause menu with F3; on macOS F1-F4 belong to the performance
display, so the menu is on F6 (the on-screen hint names the key that works). On a
controller, hold L1+R1+R3 for the menu and hold Share for a screenshot.

## Pause menu and screenshots

The pause menu stops the game at its next system call and stands the guest clock
still until it closes; the window shows the last frame dimmed, with the menu over
it (Resume, Screenshot, Full screen, Performance, Controls, Quit). The mouse,
the keyboard (arrows, Enter/Space/Z, Escape/Backspace/X) and the controller
drive it. The performance display stays on top of the paused frame and keeps its
own keys.

Screenshots are PNG files under `user/screenshots/<title ID>/` in the data root,
named `<title ID>_<yyyy-MM-dd_HH-mm-ss>.png` (`_2`, `_3`... when taken in the
same second); a notice with a thumbnail confirms each one. A screenshot holds
the game's frame only, as upstream's: no notices, no menu and no performance
display. An HDR frame is tone-mapped to SDR. With the two-process split the
window and the frame live in the GPU process and the file is written by the
guest process, inside the game sandbox, which grants that folder.

The `borderless` and `exclusive` window modes both use native macOS full screen.

## Performance display

Open **Options → Rendering** to choose the display mode. It is on by default, in
Title bar mode: the summary (FPS, CPU, GPU, elapsed time) is shown in the window
title. The on-screen Full and Minimal panels are not drawn by the Metal backend.
Details are in [Performance display](../performance-overlay.md).

## Logs

- With `--log-file` the CLI also mirrors the console to a file. Without a path
  it uses `user/logs/<title ID>-<yyyyMMdd-HHmmss>.log` under the data root.
  The reason of a crash (an unhandled exception or a fatal stop) is its last
  entry. When the file cannot be written any more, for example on a full disk,
  the console says so and the game goes on.
- The launcher's console keeps the first 1000 and the last 3000 lines of a run
  and says in between how many are missing. A line that keeps coming back is shown
  three times and then counted (`[LOG] Repeated 1,000 times so far: ...`), here
  and in the launcher's log file. The file of `--log-file` has every line.
- A game that fails one of its own checks runs `int 0x41`, which ends it on a
  PS5. SharpEmu skips the break and logs the call chain and the last imports that
  returned an error. 4096 breaks at one place within 10 seconds without a new
  frame (262,144 with new frames) end the game with the full report.
  `SHARPEMU_IGNORE_INT41=0` ends it at the first one,
  `SHARPEMU_IGNORE_INT41=always` never does.
- Everything diagnostic goes under `user/logs/` in the data root
  (`~/Library/Application Support/SharpEmu/user/logs` for the app bundle):
  run logs, `gui-crash.log`, and the subfolders `videoout`, `shader-dumps`,
  `msl-dumps`, `metal-targets`, `metal-bc-uploads`, `guest-images`,
  `shader-corpus`, `dstrace`, `game_logs/<title ID>` (the guest's `/devlog/app`
  and `/hostapp`), `capture_logs`, `image-snapshots` and `volume-uploads`.
  `SHARPEMU_LOG_DIR` moves the whole folder. The dump variables that take a
  path (for example `SHARPEMU_METAL_V2_DUMP_TARGETS`) also accept `1`, which
  writes to the default subfolder; an explicit path still goes where you name it.
- `--log-level` takes a level name such as `trace`, `debug`, `info`, `warn`,
  `error`.
- Log lines are tagged by subsystem. The Metal backend writes `[METAL-V2]`
  lines to the same stream; `[METAL-V2][PERF]` is a periodic counter line, printed
  about every two seconds. [Troubleshooting](troubleshooting.md) and
  [Configuration](configuration.md) list the switches that add detail.

## Caches and data

SharpEmu writes everything under one data root:

1. `SHARPEMU_DATA_ROOT`, if set, else `SHARPEMU_USER_DIR`, if set.
2. When running from inside `SharpEmu.app`: `~/Library/Application Support/SharpEmu`.
   Writing into a signed bundle would invalidate its signature. If a file
   `portable.txt` sits in the folder that contains `SharpEmu.app`, that folder is
   used instead.
3. Otherwise the directory of the executable, if it is writable or already has a
   `user` folder, else `~/Library/Application Support/SharpEmu`.

| Path under the data root | Content |
| --- | --- |
| `gui-settings.json` | GUI settings |
| `user/custom_configs/<title ID>.json` | Per-game settings |
| `user/custom_envs.json` | Global custom environment variables |
| `user/logs/` | Logs, traces, crash dumps and shader and frame dumps (`SHARPEMU_LOG_DIR` moves it) |
| `user/savedata/<title ID>/` | Save data (`SHARPEMU_SAVEDATA_DIR` moves it) |
| `user/patches/` | Game patches |
| `user/mods/<title ID>/` | Game mods, one folder each, and which are enabled |
| `user/package_cache/` | Package bytes kept from slow drives ([`SHARPEMU_PACKAGE_CACHE_GB`](configuration.md#package-cache)); safe to delete while no game runs |
| `user/redzone_cache/` | Red-zone patch plans, one per executable as loaded; safe to delete |
| `user/game-art/shortcut-splashes/` | Splash images shown while a shortcut starts its game |
| `user/zar-cache/` | Unpacked parts of `.zar` archives |
| `user/pipeline_cache/<title ID>/metal-v2/` | Metal shader and pipeline caches |
| `user/shader_seeds/<title ID>.seed` | Shader seed written by learn mode |

The Metal caches are keyed by the translator version, the macOS version and the
GPU, and are rebuilt when any of them changes. They are safe to delete. The first
run of a game compiles its shaders on the fly; later runs start faster. See
[Metal backend](metal-backend.md#shader-and-pipeline-caches) for what each cache
holds. macOS also keeps its own per-app Metal shader cache.

`--shader-cache=off` turns off the background compile of shaders the game has
not used yet. `--shader-learn=on` writes the shader seed when the session ends.
`--precompile-only` compiles every shader found for the title, holds the game
meanwhile, and exits when done; `--shader-prewarm-hold` holds the game until
that compile has finished and then lets it run.

## Requirements and limits

- Rosetta 2 on Apple Silicon (`softwareupdate --install-rosetta`); see
  [Building](building.md#why-the-host-process-is-x86-64).
- Official release and nightly builds update themselves from the update dialog;
  see [Updating](#updating). Local builds are "unofficial" and do not.
- The macOS build has no Vulkan, MoltenVK or SDL. Settings and diagnostics that
  name Vulkan or RenderDoc, and Windows-only diagnostics such as crash dumps,
  do not apply.
- Games that draw with primitive (NGG) shaders need a Metal 3 device, because the
  backend runs them as Metal mesh pipelines. Without one it logs that mesh render
  pipelines are unavailable, and the shared draw executor drops those draws.
- A title can use a large amount of memory. The guest address space is backed by
  purgeable host memory objects, and the image cache shrinks under memory
  pressure, but a Mac with little free memory can still page heavily.

## Updating

The update dialog lists the fork's releases (`sharpemu/sharpemu-mac`) and its
nightly builds (`osx-x64-app-<sha>` and `osx-x64-<sha>` in
`sharpemu/sharpemu-nightly`, only those whose notes say
`Source: sharpemu/sharpemu-mac`). SharpEmu.app installs the `.app` zip; a loose
copy started from the release tarball installs the tarball.

For SharpEmu.app, "Download and restart":

1. Downloads the zip over HTTPS from github.com (redirects only to GitHub's
   release CDN) into a hidden `.SharpEmu.app.update-<id>` folder next to the
   app, and checks its size and the SHA-256 that the GitHub release API lists.
   A build without a listed digest is not installed.
2. Refuses archives whose entries or symlinks leave the bundle, unpacks with
   `ditto`, checks the tree again, and runs `codesign --verify --deep --strict`.
   The new app must carry the installed app's signing identity: the same Team
   ID for a Developer ID build, or "ad-hoc with the same identifier" for an
   ad-hoc build (what CI produces today). Quarantine is removed from the new
   app only after these checks pass.
3. Starts a helper from a copy-on-write clone of the running app and quits.
   The helper waits until no process runs from the app (GUI, emulator, GPU
   host), swaps the two bundles in one atomic rename, and opens the new app.
   It deletes the old app once the new one has stayed up for five seconds;
   otherwise it swaps the old app back and opens it, and the dialog shows why
   the next time it opens.

The dialog offers only "Open download page", with the reason, when the app runs
from a disk image or a read-only volume, under App Translocation (quarantined
and opened in place from Downloads: move it to Applications first), or from a
folder your account cannot write to.

What the checks do not cover: with ad-hoc signatures the code signature proves
that the bundle is complete and unmodified, not who built it. The SHA-256 from
the GitHub API over HTTPS is what ties the download to this repository's
release, so anyone who can publish releases in `sharpemu/sharpemu-mac` or
`sharpemu/sharpemu-nightly`, or who controls GitHub's API responses, can ship
an update. Developer ID signing would pin updates to the fork's team.
