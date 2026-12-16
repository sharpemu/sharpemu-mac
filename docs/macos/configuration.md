<!--
Copyright (C) 2026 SharpEmu Emulator Project
SPDX-License-Identifier: GPL-2.0-or-later
-->

# macOS configuration

This page lists the environment variables that matter on macOS and for the Metal
backend. [The general variable reference](../sharpemu-gui-undocumented-env-vars.md)
covers the rest; its Vulkan and RenderDoc entries do not apply on macOS.

## Setting a variable

- In the shell before you start SharpEmu: `SHARPEMU_METAL_V2_TRACE=1 SharpEmu ...`.
- In the GUI, globally or per game, in the custom environment list. An entry is
  `NAME` (value `1`) or `NAME=value`. The launcher passes only names that start
  with `SHARPEMU_` and have a non-empty value.

The emulator reads almost every variable once, at start-up. Restart the game
after changing one.

Switches that are on by default are turned off with `=0`, and switches that are
off by default are turned on with `=1`. The code compares the exact string, so
other values (`true`, `on`) do nothing unless the table says otherwise.

Unless noted, a variable below was checked against the source in
`src/graphics/SharpEmu.Gpu.Metal/V2/`. The Metal variables are tuning and
diagnostic switches. The defaults are what the project ships and tests; change
them for measurements or to isolate a problem.

## Data location and host

| Variable | Default | Effect |
| --- | --- | --- |
| `SHARPEMU_DATA_ROOT` | see [Running games](running-games.md#caches-and-data) | Absolute path of the data root. Wins over everything else. |
| `SHARPEMU_USER_DIR` | unset | Alternative data root, used when `SHARPEMU_DATA_ROOT` is unset. |
| `SHARPEMU_SAVEDATA_DIR` | `<data root>/user/savedata` | Save data directory. |
| `SHARPEMU_LOG_DIR` | `<data root>/user/logs` | Folder for every log, trace, crash dump and dump below. The dump variables that name a folder accept `1` for their default subfolder there. |
| `SHARPEMU_SANDBOX` | unset (launcher setting "Run games in a sandbox", off by default) | `1` runs the game in the [game sandbox](sandbox.md): each process of the split confines itself with a Seatbelt profile (game and emulator read-only, its own save, cache, log and temp folders writable, no other user files, no program start, no network). A profile that cannot be applied fails the launch (exit 5 or 3). `0` forces it off over the launcher setting. Needs the GPU process (`SHARPEMU_GPU_PROCESS=1`, the default on Apple silicon). |
| `SHARPEMU_SANDBOX_SELFTEST` | unset | `spawn`: right after confining itself, the guest process tries to start `/usr/bin/true` once and logs `[SANDBOX][WARN] blocked process start`. |
| `SHARPEMU_OVERLAY` | unset | `0` starts the [performance display](../performance-overlay.md) hidden. |
| `SHARPEMU_GUEST_BACKING` | chunked | `shm` backs guest memory with one POSIX shared-memory object instead of 2 MiB purgeable memory objects. The default allows memory the guest frees to return to the OS. |
| `SHARPEMU_GEN5_LOW_PLACEMENT` | on | `0` makes the kernel place a PS5 (Gen5) title's mappings that it chooses the address of from `0x70_0000_0000` again, as before the upstream sync ae261989d. By default they start at `0x2_0000_0000`, where the PS5 kernel puts them (upstream #1242); macOS's guard region `[0xF_C000_0000, 0x70_0000_0000)` lies above that base and is skipped. |
| `SHARPEMU_GUEST_BACKING_SHAREABLE` | unset | `1` makes the guest backing shareable with another process, and keeps a shared table and log of guest views. This is groundwork for the two-process split (`SHARPEMU_GPU_PROCESS=1` sets it too). See [Guest memory for the two-process split](split-shared-memory.md). |
| `SHARPEMU_HLE_FAST_PATH` | on | `0` disables the native stubs for `pthread_self` and `pthread_getspecific`. They are also off while import or pthread tracing is active. |
| `SHARPEMU_HLE_FAST_MUTEX` | on | `0` disables the native lock and unlock stubs for `scePthreadMutexLock`/`Unlock` and `pthread_mutex_lock`/`unlock` (upstream's switch). By default a free mutex is taken, and a mutex the thread holds once is released, in guest code; recursion, contention, queued waiters and every other case go to the managed export. The stubs find the thread through the `SHARPEMU_HLE_FAST_PATH` block, so they are off with it, and while pthread tracing or `SHARPEMU_PERF_MUTEX` is on. |
| `SHARPEMU_AGC_STUB_WRITER` | on | `0` stops the native sceAgc packet stubs that advance a command buffer's cursor (`SHARPEMU_AGC_PACKET_STUBS`) from recording which guest thread wrote the buffer. By default each records the buffer and the thread in a host table after its stores, and `sceAgcDcbPushMarker`/`PopMarker`/`SetMarker` (and the Acb forms) from another thread skip that buffer (null result, `[AGC][WARN] Marker on command buffer ... skipped`, first 4 logged), as they already do when a managed export wrote it last; an ordinary export from another thread takes the buffer over. Without the record such a marker could take space inside the stub's packet. |
| `SHARPEMU_GUEST_TSC` | on | `0` keeps the guest TSC at the host counter's rate. By default, when the host reports BMI2, guest `RDTSC`/`RDTSCP` and `sceKernelReadTsc` count at the console's 1,594,023,850 Hz, which `sceKernelGetTscFrequency` reports. Rosetta 2 reports BMI2 only when SharpEmu starts with `ROSETTA_ADVERTISE_AVX=1`; without it the log shows `Guest TSC unavailable` and titles read Rosetta's counter (about 1 GHz) with that rate reported, as with `0`. |
| `SHARPEMU_TITLE_SCENE_RESOLUTION` | unset | Demon's Souls only (known build). Caps the game's internal scene size below the display: `900p`, `720p`, `540p` (any `<height>p`, 16:9) or `WIDTHxHEIGHT`, at least 640x360. The game renders the scene at that size and upscales it itself; the output, display buffers and UI keep their sizes. Lowers image quality for frame time: on a base M4 at a 1080p display, about 78 ms per frame uncapped, 69 ms at `900p`, 63 ms at `720p`, 55 ms at `540p`. Below `540p` the picture breaks and nothing more is gained. |
| `SHARPEMU_STALL_WATCHDOG_SECONDS` | `20` | Seconds without import progress before the stall watchdog acts. `0` disables it. |
| `SHARPEMU_FLIP_AHEAD` | off | Experimental. `1` tells the game a GPU flip is done once the flip is recorded and the flip before it has really finished on the GPU, instead of when the frame is shown, so the game can build its next frame while the GPU draws this one (at most one flip ahead). Each such frame is copied in the GPU stream into a presenter-owned texture (up to 7 textures the size of the display buffer), so what is shown is unchanged; a flip whose frame cannot be copied keeps the usual timing, and the refusal is logged once. Pacing, interrupts and labels are unchanged. Counters: `[VIDEOOUT][FLIP-AHEAD]` and the `flip_copy*` fields of `[METAL-PRESENT]`. |
| `SHARPEMU_METAL_V2_PRESENT_SNAPSHOT` | on | `0` presents a flipped display buffer directly instead of a copy of it. By default each flip's frame is copied in the GPU stream, at the flip, into a presenter-owned texture (one blit per flip; up to 7 textures the size of the display buffer, 4 in use on a 60 fps title), so a game that starts drawing its next frame into the buffer still on screen cannot show a half-drawn (black) frame. A frame that cannot be copied is presented directly and the refusal is logged once. |
| `SHARPEMU_FPS_LIMIT` | unset | The frame limit when the launch gives no `--fps-limit` (the launcher always gives it, from the Frame limit setting): frames per second, or `off`. The guest's flips are held to at most that rate, even above the screen's refresh rate (the presenter then shows the latest frame at each refresh). With no limit, VSync holds the guest to the higher of the screen's refresh rate (read from the window's screen) and the guest's own rate; VSync off leaves it free. A value that is neither a number nor `off` is reported and ignored. |
| `SHARPEMU_AGC_NATIVE_FLIP` | by backend | Which packet `sceAgcDcbSetFlip` and friends write for a GPU flip. Upstream's native flip packet (a release-memory naming a flip reserved in video-out) needs a backend that records the flip itself (`IGuestGpuBackend.RecordsNativeAgcFlips`); Metal and the two-process split do (`PrepareRecordedGpuFlip`, captured through the posted flips; split protocol 17). The form is chosen once at start and logged. `0` records the fork's NOP flip packet instead, `1` forces the native packet. |
| `SHARPEMU_MIN_GUEST_FPS` | on (4) | `0` turns off the guest frame pacer (upstream's `GuestFramePacer`). By default, once a frame has taken longer than 250 ms of wall time while the command stream (or the GPU work the blocked stream waits on) is still producing it, the guest clock stands still until that frame's flip, so a title whose scenes run on the clock plays them slowly instead of skipping them. Under the GPU process the hold is made there and stands the guest process's clock still too (split protocol 19). Counters: `guest_pacer=` in `[METAL-PRESENT]`. |
| `SHARPEMU_PAUSE_ON_COMPILE` | on | `0` keeps the guest clock running while the command stream waits for a shader program (the shared program cache, Metal's library compiles). By default the clock stands still for the wait, in the guest process too under the GPU process (split protocol 19). |
| `SHARPEMU_METAL_V2_ASYNC_FLIP` | on | `0` makes the command thread wait for the GPU worker at every GPU flip and frame boundary again. By default (upstream #1184's run-ahead flips) the flip's id is taken where the command thread parses it and the flip's reservation and frame copy are queued to the worker at the flip's place in the stream, and a frame boundary's commit is queued too and acknowledged from the worker once the frame is recorded, so the parser reads the next frame meanwhile. Flip completions, labels, interrupts, `WAIT_FLIP`, the frame copy (`SHARPEMU_METAL_V2_PRESENT_SNAPSHOT`) and the guest's `Done` keep their order; CPU flips still wait. Under the GPU process the id is one call to the guest process per flip (split protocol 13). Needs the command thread (`SHARPEMU_METAL_V2_COMMAND_THREAD`, on). |

## Input, audio and in-game overlays

| Variable | Default | Effect |
| --- | --- | --- |
| `SHARPEMU_DUALSENSE_AUDIO` | on | With exactly one DualSense connected, the pad speaker and the vibration actuators play through the controller: over USB as its 4-channel CoreAudio device, over Bluetooth as HID output reports with Opus audio. With none or several connected the pad speaker plays on the Mac's output and vibration ports drive rumble. `0` never opens the controller stream. |
| `SHARPEMU_HAPTIC_RUMBLE_GAIN` | `1` | Gain applied to rumble made from vibration-port audio (timed, 250 ms after the last sample). `0` turns that rumble off. |
| `SHARPEMU_UI_PALETTE` | launcher theme | Colour palette of the in-game overlays (on-screen keyboard, save data list, notifications). The launcher sets it from its theme. |
| `SHARPEMU_UI_LANGUAGE` | launcher language | Language of the in-game overlays; the launcher also passes the translated strings in `SHARPEMU_UI_STRINGS`. |
| `SHARPEMU_DEFAULT_PROFILE` | launcher setting | Text the IME dialog offers when the title gives none. Set from the launcher's default profile name. |
| `SHARPEMU_IME_AUTOFILL` | off | `1` finishes an IME dialog with the title's own text instead of opening the on-screen keyboard. `SHARPEMU_IME_DEFAULT_TEXT` does the same with the given text. |

## Metal memory

| Variable | Default | Effect |
| --- | --- | --- |
| `SHARPEMU_METAL_V2_GRANULE_MB` | `32` | Size of the windows guest memory is cut into. A power of two from 1 to 1024. |
| `SHARPEMU_METAL_V2_WINDOW_MB` | `1024` | Largest a window grows to hold one binding. 512 to 4096. |
| `SHARPEMU_METAL_V2_IMAGE_BUDGET_MB` | computed | Fixed byte budget for the detiled image cache, at least 256. By default the budget follows the memory the host has free. |
| `SHARPEMU_METAL_V2_SINGLE_COPY` | on | `0` never releases guest memory that a clean texture's Metal copy duplicates. Requires the chunked guest backing. |
| `SHARPEMU_METAL_V2_WHOLE_STALE_RELOAD` | on | `0` restores the old refusal: a GPU-written image whose every byte an alias has since written keeps its older texels instead of reloading them, and writes them back over the alias's bytes. For A/B comparisons only. |
| `SHARPEMU_METAL_V2_SAMPLED_DEPTH_CLEAR` | on | A one-layer, one-level depth surface sampled while its HTILE holds a pending clear reads the cleared value: the sample clears depth (stencil untouched) and consumes the clear (upstream cb790c35e). `0` samples the stale depth bytes. |
| `SHARPEMU_METAL_V2_MIXED_TEMPORARIES` | on | A pass drawing one-sample colour against multisample depth (EQAA) renders at the depth's sample count through multisample colour temporaries and resolves back: a colour pixel is written when any of its samples is covered, depth keeps every sample (upstream #1222 MixedSampleColorResolver). `0` draws such a pass at one sample against a one-sample depth proxy (pixel centre only, one depth value written to every sample). |
| `SHARPEMU_METAL_V2_FRAME_ALIASES` | on | An overlapping alias that the current frame or each of the two frames before it used stays cached when an overlap would release it, instead of being written back and rebuilt from guest memory every frame (upstream c30081163). Before the first presented frame the older 32-submission rule applies. `0` uses that rule throughout. |
| `SHARPEMU_METAL_V2_PARTIAL_MIP_CHAINS` | on | A streamed texture whose T# starts past mip 0 is described from that level (upstream's resident-mip textures, `ImageDescription.FirstLevel`). The image cache looks it up as its whole chain and, while the guest has not mapped that chain, never holds or reads a level before the binding's base level, whatever `SHARPEMU_METAL_V2_BASE_LEVEL` says. Image uploads read guest bytes as upstream does: every byte must be mapped (or partially resident PRT/AMM memory), else the GPU stops with `Could not read the mapped guest image backing`; `SHARPEMU_IMAGE_BACKING_HOLES=1` reads unmapped pages after a mapped first page as zero instead. `0` keeps whole-chain requests and reads image bytes as a binding does (the readable prefix, zeros after it). |
| `SHARPEMU_METAL_V2_STENCIL_USE` | on | A depth bind that neither tests nor writes stencil leaves its surface's stencil plane to the guest (upstream's `DepthTargetUse`): it takes no other image's bytes in that memory over and its writeback leaves the plane alone, so a colour texture the guest keeps there is not round-tripped through the depth image. `0` makes every bind of a surface with stencil claim its plane. |
| `SHARPEMU_METAL_V2_BINDLESS_UNMAPPED_NULL` | on | A bindless texture table entry whose image's first byte the guest has not mapped binds the null texture and is looked up again at every bind until the memory is mapped, as the Vulkan bindless heap skips such a record. The counter `BindlessUnmappedEntries` counts them. `0` uploads the entry, which stops the GPU with `Could not read the mapped guest image backing` unless the bytes are partially resident PRT/AMM memory. |
| `SHARPEMU_MANAGED_WRITE_LEASE_GATE` | on | An emulator write into guest GPU memory takes the managed-write lease (`GuestWriteReservations`) only after a backend that makes GPU claims has registered. The Vulkan buffer cache registers when it is built; the Metal backend makes no claims, so on macOS a managed write marks its pages before and after the copy, as before the lease existed. `0` makes every managed write take the lease, as upstream does. |
| `SHARPEMU_METAL_V2_STAGED_CACHE_MB` | `256` | Budget of the staged-range cache. |
| `SHARPEMU_METAL_V2_TRANSIENT_COMMIT_MB` | `256` | Transient staging a command buffer may hold before it is committed early. |
| `SHARPEMU_METAL_V2_RESIDENCY_SET` | off | `1` puts every guest window in an `MTLResidencySet`. |
| `SHARPEMU_METAL_V2_GUARD_WRITES` | off | `1` checks that GPU writes to guest memory stay inside the range their producer declared. Costs two 4 KiB reads per write. |
| `SHARPEMU_LOG_MEMORY` | off | `1` logs periodic `[MEM]` lines. `SHARPEMU_LOG_MEMORY_SECONDS` sets the interval (default 10). |

## Shader translation and caches

| Variable | Default | Effect |
| --- | --- | --- |
| `SHARPEMU_METAL_MESH_SHADERS` | on | `0` disables mesh pipelines for primitive-shader draws. |
| `SHARPEMU_METAL_DRAW_PARAMETERS` | on | `0` turns off draw parameters in translated vertex programs. By default a vertex program's instance index counts from the draw's base instance, and when an indirect draw names a user-data register for its base vertex or start instance, the program counts its vertex index from the base vertex and stores both bases there (the command processor no longer writes those registers). `0` gives the program Metal's ids, which include both bases, and stores nothing. |
| `SHARPEMU_METAL_NULL_BUFFER_FORMATS` | on | A null formatted V# (no address or no records) takes the format of the program's formatted sibling buffers, as upstream's Vulkan presenter does with null descriptors (`ResourceMaterializer.PredictNullBufferFormats`), so it does not compile a program variant of its own. Metal binds it with no address and a length of 0; its loads read zero and its stores are dropped. `0` keeps each null V# its own specialization. |
| `SHARPEMU_METAL_BINDLESS_HEAP` | on | `0` turns off the bindless heap. By default an image or sampler a program reads from a descriptor table at a record only the shader knows is read through the heap: the shader marks the records it reads, the host resolves each marked record's texture or sampler from guest memory, and the program reads it from a later draw on (the first read of a record returns zeros). `0` plans those tables as before (bindless image tables, at most 256 candidates, off-class candidates read null). |
| `SHARPEMU_METAL_V2_HEAP_EPOCH` | on | `0` compares a bindless heap view's records with guest memory only every 16 submissions. By default a view is compared again at the next draw that names it whenever guest memory may have changed under it: a guest submission began, a guest-label wait or rewind passed, or a command write, fill or copy landed on the records the held views reach. A record the guest rewrites between two submissions resolves for the later one instead of reading the old texture, or null, for up to 16 submissions. Record bytes a shader leaves on the GPU are still not seen. |
| `SHARPEMU_METAL_V2_HEAP_SCAN` | on | `0` resolves a bindless heap record only after a shader marked it and its submission completed. By default each held image view's records are compared with guest memory once a frame and once per heap memory epoch, and a record whose T# the guest wrote is resolved before any shader marks it (upstream's written-record scan), so a texture streamed into the heap is read by the first draw that samples it instead of null for that submission. A new or moved view of several records takes its current records as the baseline. A scan-made element that no longer names a mapped texture is dropped, and one whose lookup would replace an image the GPU wrote waits for a shader's mark. Record bytes a GPU write still owns are skipped until the next epoch. |
| `SHARPEMU_MSL_HEAP_REQUESTS` | on | `0` lets a heap read past its view only take the null element. By default it also reports, through the heap feedback's request words, how many records it needs, and the program's next views hold them (upstream 458c18e18): a heap view grows on demand instead of staying at the records the draw's V# names. Read by the MSL translator and the Metal host (part of the shader cache key through the translation switches). |
| `SHARPEMU_HEAP_BULK_READS` | on | `0` reads each bindless heap record on its own when the host compares a heap view's records with guest memory again. By default the records of a view are read in runs of nearby records (at most 64 KiB, gaps of at most 1 KiB), one guest read per run; a run that cannot be read (a page a GPU write may still own, an unmapped one) falls back to the per-record read for its records, and a record that resolved ends its run. Same name and default as upstream's switch. |
| `SHARPEMU_METAL_SHADER_CALLS` | on | `0` turns off linked shader calls, as before they were ported to Metal. By default a program that calls functions with `S_SWAPPC_B64` is compiled with its callees linked in: the call compares the caller's address and argument with the dispatch's call targets and runs the matching callee. With the bindless heap on, a program can also be linked with run-time call records: the host writes the table of each dispatch's records and resolves the images and samplers they hold into the heap, and a call to a callee the program lacks is marked so the program cache links it later. A call that no record names ends its wave and logs `[UNLINKED_CALL]`. `0` compiles the caller alone, which skips the call. The callee lists are kept in `pipeline_cache/<title>/metal-v2/linked`. `SHARPEMU_CALL_RECORD_SPANS=0` reads each record field by field instead of once per record (same result); `SHARPEMU_RUNTIME_CALL_RECORDS=0` links one copy of a callee per record instead of using run-time records. |
| `SHARPEMU_METAL_SHARED_CALL_BODIES` | on | `0` inlines one copy of a callee per record, as the call linker emits it. By default the copies of one callee at one call site of a program linked per record (`SHARPEMU_RUNTIME_CALL_RECORDS=0`, or a caller the program cache links per record) share one body: each record's entry stores its slot and branches into the last copy, and an instruction whose records bind different resources is emitted once per record under a test of the slot. The MSL source and the Metal compile then grow with the records' tests instead of records x callee size (64 records of a 34-instruction callee: 207 KB / 65 ms instead of 1282 KB / 206 ms). Same results either way. |
| `SHARPEMU_METAL_STABLE_IMAGE_BINDINGS` | on | `0` gives every program compact image bindings again. By default a program whose images fit Metal's per-stage argument-buffer limits (textures 1M; samplers 996 on Apple7/8, 500K on Apple9+, at most `maxArgumentBufferSamplerCount`) binds one texture per image slot, so one specialization serves every draw however its slots repeat descriptors (fewer shader compiles). Programs over the limits, and bindless, indirect, linked and dynamic-mip ones, keep compact bindings (one texture per distinct descriptor). The setting is part of the shader prewarm stamp: changing it re-prewarms once. |
| `SHARPEMU_RUNTIME_IMAGE_SWIZZLE` | on | `0` bakes each storage image's destination select into the translated program, one program per select. By default a store reads the image's channel map from shader data, which the host writes from the bound descriptor. |
| `SHARPEMU_METAL_FORMAT_LOAD_COMPONENT_BOUNDS` | on | `0` restores the old bound of a formatted buffer load whose format is fixed at translation: the whole element had to fit below the buffer's size. By default each selected component is checked at its own address, wrapping past 2^32 as on the hardware, so a component that wraps to the buffer's start is read, and the load reads its constants only when a selected component is out of range. An element that fits whole still takes one compare. Loads whose format is read at run time always check per component. |
| `SHARPEMU_METAL_SHADER_CLOCK_STEP` | on | Metal has no shader clock, so `S_MEMTIME`/`S_MEMREALTIME` read a per-invocation counter of their own reads (logged once per shader as `[MSL][WARN][SHADER_CLOCK]`). By default each read moves it 2^32 + 1, as upstream's SPIR-V fallback moves its high dword: a guest wait on the 64-bit difference for fewer than 2^32 ticks ends at its next read, and a wait on the low dword still sees one tick per read. `0` steps by 1, so such a wait runs one loop trip per tick. |
| `SHARPEMU_METAL_PIXEL_SUBGROUP_ARITHMETIC` | on | `0` turns off the wave32 row reductions in translated pixel shaders. By default, on a GPU with SIMD-group reductions (Apple7 and later, every Apple silicon Mac), a pixel shader's DPP row scan read at lane 15 or 31 is computed as a SIMD-group reduction over its row, so a row of the guest wave the fragment simdgroup holds no fragment of reads the identity as on the PS5. `0` keeps the scan's own lane reads. |
| `SHARPEMU_GRAPHICS_PARTIAL_LANES` | off | `1` makes pixel-shader lane reads (DPP, DPP8, PERMLANE16, V_READLANE) of a lane the fragment simdgroup never launched read the reading lane's own value, and treats such a lane as active when the guest EXEC mask has its bit. Off by default, as upstream: it changes every pixel shader with cross-lane operations. |
| `SHARPEMU_METAL_MESHLETS` | on | `0` disables the meshlet cache. |
| `SHARPEMU_METAL_V2_BINARY_ARCHIVE` | on | `0` disables the on-disk library and pipeline archives. |
| `SHARPEMU_METAL_V2_BINARY_ARCHIVE_BUDGET_MB` | `8192` | Size bound of the archives on disk. |
| `SHARPEMU_TRANSLATION_CACHE` | on | `0` stops keeping translated shaders on disk. By default each translation (MSL and its reflection) is kept in `pipeline_cache/<title ID>/metal-v2/translations`, up to 8 GiB per game, and a later session of the same build takes it from there instead of translating the program again. A new build, translator switch, device or OS uses a new folder. |
| `SHARPEMU_SHADER_ANALYSIS_CACHE_PATH` | per game | Folder of the scalar-graph cache of shader planning. By default `pipeline_cache/<title ID>/metal-v2/analysis`; `0` turns the cache off. |
| `SHARPEMU_METAL_V2_ASYNC_PIPELINES` | on | `0` builds pipeline states on the GPU worker thread. |
| `SHARPEMU_METAL_V2_RESOLVE_COMPUTE_PIPELINES` | on | A dispatch's compute pipeline starts compiling when the command stream resolves the dispatch, while earlier work is still being recorded, and the GPU worker takes that compile when it reaches the dispatch (upstream's resolve-time start). A failure of that early compile is not fatal: the worker compiles again and reports its own result. `0` starts the compile when the worker reaches the dispatch, as before. Only with `SHARPEMU_METAL_V2_ASYNC_PIPELINES` on. |
| `SHARPEMU_METAL_COMPUTE_COMPILE_WAIT` | on | A dispatch that must have its compute pipeline, and a linked module's bounded wait, wait on the compile still running for it (as upstream's host hands it out) instead of polling every millisecond. `0` polls as before. |
| `SHARPEMU_METAL_V2_ASYNC_LIBRARIES` | on | `0` compiles each shader library on the thread that needs it, not on the compile pool. |
| `SHARPEMU_METAL_V2_GRAPHICS_WAIT_OFF_CACHE` | on | A draw that cannot be left out while its pipeline compiles waits for the compile outside the shared pipeline cache's lock, so other draws' programs keep resolving. `0` builds the pipeline under the lock, as before. Only with `SHARPEMU_METAL_V2_ASYNC_GRAPHICS` on. |
| `SHARPEMU_RESOLVE_SHARDS` | `1` | Threads that resolve draw and dispatch programs ahead of the GPU worker, 1 to 8. With more than one, each has its own queue and its own part of the resolve memo, and a draw always goes to the same one. `1` is the single resolver; `2` measured no frame-time gain in Demon's Souls for more resolver CPU. Logged once at start; per-thread counts and the shared-lock wait are in the `shards=(...)` field of the `[METAL-V2][PERF]` prefetch counters. |
| `SHARPEMU_PREFETCH_EXACT_EFFECTS` | on | A dispatch or draw resolved ahead of a dispatch the host consumed as a kernel fill or copy is no longer refused for that alone: its take refuses it only when the fill's or copy's logged write covers what its resolution read (the same check as across any other dispatch). DCC and constant fills, image clears, metadata clears, image copies and CPU-predicted dispatches still refuse every dispatch and draw resolved ahead of them. The prefetch counters report `dispatch_effects=(...)` by kind and `exact_effects=(mode,refused,taken,draws,draw_refused,draw_taken)`, the jobs the old rule would have refused that the check refused or took. `dispatch` keeps the old rule for draws only; `0` refuses on every effect again. |
| `SHARPEMU_RESOLVE_UNSHARED_COMPUTE` | on | With more than one resolve shard, a dispatch whose kept program still holds, or whose kept program only needs new user data on a fast plan with a permutation already made, is answered on its own thread without the shared lock. `0` sends every dispatch through the shared lock. The `shards=(...)` counters split the shared-lock takes and wait by reason (`shared_by=`, `shared_wait_by=`) and count the dispatches answered without it (`unshared_compute=`) and why a rebinding still took it (`rebind_shared_by=`). |
| `SHARPEMU_METAL_V2_PIPELINE_LIMIT` | `8192` | Pipeline states kept before idle ones are released. `0` is unlimited. |
| `SHARPEMU_METAL_V2_MODULE_LIMIT` | `2048` | The same for shader modules. |
| `SHARPEMU_METAL_V2_SHADER_EVICTION` | on | `0` keeps every pipeline and module. |
| `SHARPEMU_SHADER_CACHE` | on | `off`, `0`, `false`, `no` or `disabled` turns off the background compile of shaders the game has not used yet. CLI: `--shader-cache=on\|off`. |
| `SHARPEMU_SHADER_LEARN` | off | `on` writes `user/shader_seeds/<title ID>.seed` when the session ends. CLI: `--shader-learn=on\|off`. |
| `SHARPEMU_SHADER_PREWARM` | on | `0` disables the prewarm and the background compile. |
| `SHARPEMU_SHADER_PREWARM_WAIT` | on | `0` stops the prewarm from holding the guest at its first frame. |
| `SHARPEMU_SHADER_PREWARM_HOLD` | unset | `complete` holds the guest until every recorded shader is compiled, linked computes too (by default those compile behind the game, as upstream's background linked lane). CLI: `--shader-prewarm-hold`. |
| `SHARPEMU_METAL_V2_LINKED_ADMISSION` | on | A linked compute record the shader prewarm compiles behind the game (not one the guest is held for) waits for upstream's linked compile admission before it compiles, and is retried until admitted, not dropped; the log names a deferral (`[METAL-V2][LINKED_ADMISSION]`, at most one line per 10 s). macOS has no commit limit, so the admission runs one such compile at a time. `0` lets every prewarm thread compile a linked record at once again. |
| `SHARPEMU_SHADER_PRECOMPILE_ONLY` | off | `1` holds the guest, compiles everything, then exits. CLI: `--precompile-only`. |
| `SHARPEMU_SHADER_PRECOMPILE_JOBS` | `2` | Threads of the background compile, 1 to 16. |
| `SHARPEMU_SHADER_PRECOMPILE_BUDGET` | `3000` | New libraries one session may store. |
| `SHARPEMU_SHADER_SCAN` | `shaders` | Which game files the background compile scans: `shaders`, `all` or `off`. |
| `SHARPEMU_SHADER_PRECOMPILE_COMPUTE` | off | `1` includes compute programs in the background compile. |
| `SHARPEMU_PREWARM_PROGRESS` | on | `0` hides the progress bar drawn over the splash during the prewarm. |
| `SHARPEMU_SHADER_MAX_STEPS` | `100000` | Step limit per translated shader invocation, so a wrong loop stops instead of hanging the GPU. `0` removes it. |
| `SHARPEMU_SHADER_MAX_STEPS_GRAPHICS` | off | `1` also applies the limit to loops in structured vertex and pixel programs. |
| `SHARPEMU_SHADER_MAX_STEPS_PER_LOOP` | on | Each structured loop counts its own steps from zero each time it is entered, so the limit applies to one loop at a time. `0` counts every loop of an invocation against one shared limit. |

The translator's code generation switches are read once per process. Each one
undoes an optimization to isolate a miscompile:

| Variable | Default | `0` (or the shown value) does this |
| --- | --- | --- |
| `SHARPEMU_MSL_STRUCTURED` | on | Emits a program counter dispatcher instead of structured control flow. |
| `SHARPEMU_MSL_REGALLOC` | on | Declares both full guest register files. |
| `SHARPEMU_MSL_REGINIT` | off | `1` zero-fills every declared register. |
| `SHARPEMU_MSL_EXECGUARD` | on | Keeps every per-lane EXEC guard. |
| `SHARPEMU_MSL_MOVREL` | on | Indexes the register file for relative moves. |
| `SHARPEMU_MSL_DWORDACCESS` | on | Assembles raw buffer dwords from bytes. |
| `SHARPEMU_MSL_CONSTANTTABLES` | on | Reads uniform tables through the device address space. |
| `SHARPEMU_MSL_LDSSIZE` | on | Declares all 32 KB of threadgroup memory. |
| `SHARPEMU_MSL_MASKBALLOT` | on | Materializes every wave ballot. |
| `SHARPEMU_MSL_HALF_BRANCHES` | on | Tests the whole wave64 (an exchange between its two simdgroups) at every forward `S_CBRANCH_EXECZ` of a one-wave compute group, instead of letting each half skip a body that only touches its own lanes. |
| `SHARPEMU_MSL_SPILLCOPY` | on | Reads spilled scalar registers through the lane exchange. |
| `SHARPEMU_MSL_PERSISTENT_FENCES` | on | Leaves `S_WAITCNT` a no-op in persistent-thread kernels. |
| `SHARPEMU_MSL_PERSISTENT_RECORDS` | on | Accesses multi-dword records of persistent-thread kernels dword by dword. |
| `SHARPEMU_MSL_BYTEBIAS` | off | `1` keeps the per-buffer byte bias. |
| `SHARPEMU_MSL_FUSE_MAD` | on | Emits the guest's legacy multiply-adds (`V_MAD_F32`, `V_MAC_F32`) as one fused operation in compute programs and pixel programs without depth export. Faster (about 5 ms of an 82 ms Demon's Souls frame) but not bit-exact for MAD/MAC: the guest rounds the product first. `0` restores the exact two-op form. |
| `SHARPEMU_METAL_V2_BUFFER_WORD_CONSTANTS` | on | With portable buffers (`SHARPEMU_METAL_V2_PORTABLE_BUFFERS`, on), each buffer stride and format word a program reads at run time is also a Metal function constant. A draw draws through its pipeline as before and, once a background compile has made it, through a variant whose functions have the draw's words folded in (same pixels, faster vertex stage). Up to 16 variants a pipeline; mesh, rectangle-list and tessellation pipelines stay generic. A variant built once is stored in the title's binary archive (each specialized stage's library file, the pipeline in its segment), so later starts load it instead of compiling. The periodic counter line reports `buffer_words=[...]`, with where built variants came from (`from_file`, `from_library`: this process's own library, `from_msl`: the module's MSL compiled again, `msl_compiles`), `pipelines_compiled`, `files_rejected`, `unresident` and the builders' `build_ms` / `wait_ms`. `0` restores the previous MSL exactly. |
| `SHARPEMU_METAL_V2_BUFFER_WORD_COMPUTE` | on | The same variants for compute pipelines: a dispatch runs the generic pipeline until a background compile has made the one with its words folded in (same results). Off whenever `SHARPEMU_METAL_V2_BUFFER_WORD_CONSTANTS=0`. `0` keeps every compute dispatch on its generic pipeline while draws keep their variants, so the two can be measured apart; it does not change the MSL. The periodic counter line reports `buffer_words_compute=[...]` (`generic_off` counts dispatches the switch kept generic). |
| `SHARPEMU_LOD_STATS` | guarded | `always` compiles the LOD statistics counters into every pixel pipeline. |

## Guest sleeps during host compiles

| Variable | Default | Effect |
| --- | --- | --- |
| `SHARPEMU_HOLD_SLEEPS_DURING_COMPILES` | on | While the GPU worker waits for a shader translation, library or pipeline compile of 50 ms or more, and for 5 s after the last such wait, a guest sleep of 100 ms or more (`sceKernelUsleep`, `nanosleep`, `sceKernelSleep`) that has run its time does not return yet, so a game's watchdog sees one long sleep instead of a hang; each held sleep returns after at most 5 s all the same. The launcher's banner follows the `[KERNEL][INFO][COMPILE_HOLD]` held/released lines. Under the two-process split the waits are in the GPU process and the sleeps in the guest process: the GPU process publishes its waits in the shared block and the guest process holds its sleeps and writes the lines (`split-protocol.md`, application block). The GPU process inherits the variable. `0` turns both halves off. |

## GPU command stream

| Variable | Default | Effect |
| --- | --- | --- |
| `SHARPEMU_METAL_V2_DEFERRED_LABEL_LANDINGS` | on | An end-of-pipe label that Metal defers to GPU completion still reports the submission it lands with, so another queue's soft wait (`SHARPEMU_END_OF_PIPE_SOFT_WAITS`) ends when that submission completes. `0` gives deferred labels no landing again: such a wait ends only at its cap. |
| `SHARPEMU_METAL_V2_DYNAMIC_STENCIL_OPS` | on | A draw's stencil operations and compare functions come from its own dynamic state, not from the draw its pipeline was first built for. `0` takes them from the pipeline again. |
| `SHARPEMU_DRAW_REPLAY` | on | A draw that repeats the command-thread item before it in all but its user data (same programs, descriptor words, vertex input and targets) binds what that draw bound, with its own user data patched into the push data, instead of preparing and binding again (`MetalRenderHost.Replay.cs`). The host refuses, and the draw takes the full path, when anything that binding stood on has moved: the command buffer, the render pass, the image cache's binding epoch or image set, a read-only buffer's or vertex stream's read-binding memo answer, or the stage object. Draws with written buffers, storage images, movie planes, bindless tables, device addresses or per-draw argument fields are never captured. The `[METAL-V2][TBDR]` line reports the engine's `draw_replays` / `replay_miss` and the host's `replay_host=(draws,captured,capture_refused=[...],miss=[...])`. Needs the command thread (`SHARPEMU_METAL_V2_COMMAND_THREAD`, on). `0` binds every draw in full. |
| `SHARPEMU_DISPATCH_REPLAY` | on | The same for a compute dispatch that repeats the one before it in all but its user data and thread limits: its shader data is built again from its own snapshot, and a dispatch that writes takes its buffers' whole binding chain again (a range other than the captured one rewrites the argument buffer, counted as `rebound`). Reported as `dispatch_replay_host=(...)` on the same line. `0` binds every dispatch in full. |
| `SHARPEMU_METAL_V2_TABLE_REPLAY` | on | A replayed dispatch of a program that reads a flattened resource table may carry a new table: the host rewrites the argument buffer with the new table instead of binding the dispatch in full (upstream c30081163). Counted as `table=` in `dispatch_replay_host`. `0` binds such dispatches in full. |
| `SHARPEMU_METAL_V2_INDEXED_RUNS` | on | A run of up to 32 indexed draws that differ only in their index offsets is encoded with the bindings of its first draw where every stage can share them (upstream's indexed draw runs). Runs are refused while predication or an occlusion query is open. Counted as `indexed_runs=(taken,draws,shared_stages,refused_stages)` on the `[METAL-V2][TBDR]` line. `0` records each draw on its own. |
| `SHARPEMU_DEFERRED_DISPATCH_RUNS` | on | Upstream's deferred dispatch runs and their worker threads. Hosts that defer whole work items, Metal among them, never create them; the switch matters only for hosts that record on workers. `0` turns them off everywhere. |
| `SHARPEMU_COMPUTE_TICKETS` | on | Upstream's worker rebinds for direct dispatches ahead of the command thread (`verify` checks each ticket against the command thread's own rebind). Like deferred runs they are not created for hosts that defer whole work. `0` turns them off. |
| `SHARPEMU_POSTED_WORD_COPY` | on | A bounded word-copy kernel whose source is final and whose destination holds no image or surface metadata is taken out of the dispatch path at its place in the stream. The counter line reports `word_copy=[posted=...,unsupported=...,image=...,busy=...,host_store=...]`. `0` runs every such kernel as a dispatch. |
| `SHARPEMU_METAL_V2_POSTED_WORD_COPY_HOST_STORE` | on | How a posted word copy is applied. Upstream's Vulkan host stores the words on the host, which is sound there because GPU readers take a copy of their bytes when recorded. Metal reads guest memory in place, so the store is taken only when no recorded or submitted GPU work remains (`host_store`); otherwise the copy is refused as `busy` and runs as its dispatch, which readers read through as a pending copy. `0` posts every copy as a held command-processor write instead, which costs Demon's Souls about 20 ms a frame. |
| `SHARPEMU_METAL_V2_CONCURRENT_OVERLAY_READS` | on | A look-ahead resolution, and the render thread's clean read, take words a pending command-processor write still owes from that write's overlay when it covers them whole, instead of abandoning the resolution or waiting for the GPU. Counted as `concurrent_overlay_reads` and `clean_overlay_reads`. `0` abandons and waits as before. |
| `SHARPEMU_DISPATCH_OVERLAP_HAZARDS` | on | A dispatch the stream marks as free to overlap the ones before it (no barrier between them) is ordered after them when it reads what one of them wrote, writes what one of them touched, or either side's accesses are not all known. The console overlaps such dispatches too, but a dependency its timing hides is a race on the host. Counted as `overlap_ordered=[hazard:...,unknown:...]`. `0` honours every mark. |
| `SHARPEMU_DISPATCH_OVERLAP_WRITES_APART` | on | Two marked dispatches that only write the same buffer bytes or the same image, with no read on either side, stay beside each other. `0` orders them. |
| `SHARPEMU_DISPATCH_OVERLAP_ATOMICS_APART` | on | Two marked dispatches whose shared buffer bytes both sides touch only through atomics (a counter chain) stay beside each other. `0` orders them. |
| `SHARPEMU_DISPATCH_OVERLAP_IMAGE_SPANS` | on | Two images conflict for the overlap check only where their guest bytes meet. `0` treats any image written beside any image read or written as a conflict. |
| `SHARPEMU_GUARD_READS_REFUSE_PENDING` | on | A branch predicate word of a shader that writes memory (upstream's branch blocks for writers) is answered from the pending command-processor overlay or pending copy when a GPU write still owes it, and otherwise refused, so the shader keeps both paths of that branch. Counted as `guard_refused` in `clean_under_write`. `0` makes the render thread wait for the GPU and the look-ahead abandon, about 90 waits every 2 s in Demon's Souls. |
| `SHARPEMU_METAL_V2_POSTED_WORD_COPY_EXACT_IMAGE` | on | A posted word copy is refused for an image only when an image's guest bytes lie in its destination. Sharing a page with an image is not enough (upstream 90d306cb1). `0` refuses any destination an image shares a page with. |

## PSSR upscaling (Pro mode)

A PS5 Pro title (and an MFSR v1 title on a base console) asks for super resolution in its command stream; the Metal
render host upscales the named colour image into the named output image there. The path taken per dispatch and the
reason for any lower path are logged once each (`[PSSR]`) and counted in the `pssr=[...]` field of the `[METAL-V2][PERF]`
line. See [Metal backend](metal-backend.md#pssr-super-resolution).

| Variable | Default | Effect |
| --- | --- | --- |
| `SHARPEMU_PSSR_UPSCALER` | `auto` | `auto` or `metalfx` (also `metalfx-temporal`): MetalFX temporal scaling, stepping down to MetalFX spatial scaling for a request it cannot take (no depth or motion vectors, a render offset, a motion-vector offset, view-space depth, a ratio outside 1-3x), then to the basic paths. `metalfx-spatial`: MetalFX spatial scaling first. `basic` (or `off`): upstream's jitter-compensated blit, or a plain scaled blit when the dispatch has no jitter. `dlss`, `fsr` and `xess` do not exist on macOS: they log a warning and use MetalFX temporal. |
| `SHARPEMU_METAL_V2_METALFX` | on | `0` keeps the Metal backend off MetalFX: every dispatch takes the basic path, whatever `SHARPEMU_PSSR_UPSCALER` says. |
| `SHARPEMU_PSSR_JITTER_SIGN` | `1,1` | `x,y`; a negative value flips the guest jitter on that axis before any path uses it (upstream's knob). |
| `SHARPEMU_PSSR_MV_SIGN` | `1,1` | `x,y`; a negative value flips the motion-vector scale on that axis (upstream's knob). |
| `SHARPEMU_PSSR_MV_JITTER_CANCEL` | on | When the guest says its motion vectors include the camera jitter (v900 packet), the temporal path removes the jitter change since the previous frame from every vector before MetalFX, which takes motion without jitter (what upstream asks FSR and XeSS to do with their jittered-motion flags). The first frame after a reset or a new scaler has no previous jitter and is left as is. `0` passes the vectors through unchanged. |
| `SHARPEMU_PSSR_HDR` | format | `1` tells the MetalFX spatial scaler the colour is HDR, `0` that it is not (linear when an sRGB image was decoded, perceptual otherwise); unset, the colour format decides (upstream's knob; other values log a warning and use the format). The temporal scaler has no such setting. |
| `SHARPEMU_PSSR_EXPOSURE` | packet | `texture` always uses a 1x1 exposure texture, `auto` always lets MetalFX compute exposure; by default the texture is used when it is 1x1 and the packet's auto-exposure flag is clear. |
| `SHARPEMU_PSSR_CAPTURE` | off | `1` (Pro mode only) lets F10 or the guest's `scePsmlMfsrRequestCapture` dump the inputs and output of the next dispatches as `.bin` + `.json` under `<log dir>/pssr-captures/` (F10: the next four dispatches of any context; the export: the frames it asks for, of its context). Under the two-process split the capture is kept and dumped in the GPU process, where the window and the images are: F10 is handled there, the guest's request and its `scePsmlMfsrIsCaptureInProgress` question cross as the `PssrCapture` call (`split-protocol.md`), and the GPU process learns the console model from the start record. The GPU process inherits the variable, so set it once for the emulator. |

## Diagnostics

| Variable | Effect |
| --- | --- |
| `SHARPEMU_METAL_V2_TRACE=1` | Verbose Metal host reporting, including the render-pass breakdown that follows the periodic counter line. |
| `SHARPEMU_METAL_V2_REPORT_UNBACKED=1` | Names ranges that had to be staged through the upload ring. Implied by the trace switch. |
| `SHARPEMU_METAL_V2_WAIT_TRACE=1` (or `SHARPEMU_METAL_V2_EOP_TRACE=1`) | Names, on each `[METAL-V2][SLOW-WAIT]` line, the shader whose resources were being prepared. |
| `SHARPEMU_METAL_V2_PROFILE_SHADERS=1` | Gives every draw and dispatch its own command buffer and prints GPU time per shader hash (`[METAL-V2][SHADER-PROF]`). It serializes the GPU, so only ratios are meaningful. |
| `SHARPEMU_METAL_V2_PROFILE_TOP=<n>` | Entries per profile report. Default 8. |
| `SHARPEMU_METAL_V2_PROFILE_PASSES=1` | Per-encoder GPU time (`[METAL-V2][PASS-PROF]`). Blit encoders (`k=blit`), the tiler's compute encoders (`k=tiler-compute`) and the host's other compute encoders (`k=host-compute`) are recorded too, named for the transfer that opened them, so `gap_us` is time no encoder ran; the `sub` line sums GPU time per kind (`kind_us=`). |
| `SHARPEMU_DIAG_SKIP_ALL_DRAWS_AFTER_S=<seconds>` | Diagnostic. From that many seconds after the GPU process translated its first draw, every draw is dropped before it is resolved or recorded; dispatches, labels and flips go on. Shows the frame time a draw path of no cost would leave. The picture is wrong by design; logged once when it starts. |
| `SHARPEMU_DIAG_TRACE_COMPUTE=<hash,...>` | Diagnostic. The first four dispatches of each listed compute program (hex hashes) print `[METAL-V2][DIAG] ComputeInputs` lines: groups, indirect arguments, user data, the 128 bytes each user-data pointer reaches and the V#s in them, the program's buffers and device-address ranges (at most 512 bytes each). Bytes a GPU write still owns are read after it lands. |
| `SHARPEMU_DIAG_WATCH_ADDRESS=<address,...>` | Diagnostic. Before every dispatch, 16 bytes at each address are read, and a change since the previous dispatch is printed with both dispatches' program hashes. |
| `SHARPEMU_DIAG_WATCH_USER_DATA=<hash>,<high>,<low>` | Diagnostic. Each dispatch of that program adds the address `user_data[high]:user_data[low]` to the watched addresses (at most 64). |
| `SHARPEMU_PROFILE_RENDER=1` | Per-phase timing of the draw translation path on the GPU worker, reported at each flip. |
| `SHARPEMU_METAL_V2_DUMP_TARGETS=<dir>` | Writes each render pass's color target and each presented frame as PNG. Waits for the GPU after each dump. `1` writes to `metal-targets` under the logs folder. |
| `SHARPEMU_METAL_V2_DUMP_MAX=<n>` | Maximum dumps. Default 240. |
| `SHARPEMU_METAL_V2_DUMP_EVERY=<n>` | Dump one frame's targets every `n` flips. |
| `SHARPEMU_METAL_V2_DUMP_AFTER_SECONDS=<n>`, `SHARPEMU_METAL_V2_DUMP_AFTER_FLIPS=<n>` | Hold dumps back until the game has run that long, or flipped that many times. |
| `SHARPEMU_MSL_HALF_BRANCH_REPORT=1` | Prints, for each forward `S_CBRANCH_EXECZ` of a wave64 compute program, whether each half may take it alone and the first reason it may not (`[MSL][HALF-BRANCH]`). Works with the shader corpus replay. |
| `SHARPEMU_SHADER_MSL_DUMP_DIR=<dir>` | Writes each translated program as `<stage>-<hash>.metal` with a `<stage>-<hash>.gen5` listing of the guest instructions. `1` writes to `msl-dumps` under the logs folder. |
| `SHARPEMU_SHADER_MSL_DUMP_HASH=<hashes>` | Restricts the dump to a comma-separated list of shader hashes. |
| `SHARPEMU_METAL_V2_IGNORE_TESTS=1` | Drops culling, depth and stencil tests from every draw, to tell an empty pass from a rejected one. |
| `SHARPEMU_METAL_V2_CONSERVATIVE_READS=1` | Host reads of guest memory wait for all recorded GPU stores instead of only overlapping ones. |
| `SHARPEMU_METAL_V2_WAIT_ON_COMMAND_BUFFER=1` | Waits for a command buffer with `waitUntilCompleted` instead of the shared event. |
| `SHARPEMU_METAL_V2_POLL_COMPLETIONS=1` | Polls the shared event instead of using a completion handler. |
| `SHARPEMU_FRAME_TIMES=<path>` | Writes one timestamp line per guest flip. `1` writes `frame-times-<timestamp>.txt` under the logs folder. |
| `SHARPEMU_INPUT_FILE=<path>` | Test automation: the file lists the keys held right now; it is polled every 30 ms and works without window focus. |

### Finding what overwrote guest memory

These cost nothing until the game faults. When it does, the crash report names
the writes that covered the bytes you asked about.

| Variable | Effect |
| --- | --- |
| `SHARPEMU_FAULT_DUMP=<label>=<expr>:<len>,...` | At a guest fault, dumps `len` bytes at each expression. An expression is a register or number with `+`/`-` offsets, and `[x]` reads the pointer at `x` (`e0=[[rbp]-0x360]:0x1000`). A label starting `find` also searches all mapped guest memory for those bytes; one starting `save` writes them (up to 64 MiB) to a file instead. |
| `SHARPEMU_FAULT_SAVE_DIR=<dir>` | Where `save` labels write `fault-<label>-<address>.bin`. |
| `SHARPEMU_FAULT_ALIASES=1` | For each dumped range, prints its backing offset and every other guest view of the same backing. |
| `SHARPEMU_FAULT_FIND_ALL=1` | `find` labels list every hit, not only the first few. |
| `SHARPEMU_FAULT_DUMP_REPEAT_MS=<ms>` | Repeats the dump after that long, to show bytes still changing. |
| `SHARPEMU_GPU_WRITE_RING=1` | The GPU process keeps a ring of its writes to guest memory (image write-backs, fills, copies, shader stores of 16 bytes or more) with time, submission and producer, and prints the ones over each dumped range, by address and by backing. `SHARPEMU_GPU_WRITE_RING_ENTRIES=<n>` sets its size. It also records what a managed write found and waited for (`gpu:store-enter`, `gpu:store-return`, `gpu:store-landed`, each with 16 bytes sampled at +0x20000 of the write). |
| `SHARPEMU_HLE_WRITE_RING=1` | The same ring in the game process for file reads and `memcpy` made by the emulator's libraries, with the file and offset or the copy's source; a copy into a dumped range adds its source to the search. AMPR reads also record the sampled bytes as the fill starts and ends (`hle:ampr-fill-start`, `hle:ampr-fill-end`). `SHARPEMU_HLE_WRITE_RING_MIN=<bytes>` drops smaller writes: recording every small copy changes thread timing enough to hide a race. |
| `SHARPEMU_FAULT_RING_PRODUCER=<text>` | Adds the ranges of recorded writes whose producer contains the text (a file name, for example) to the search. |
| `SHARPEMU_WRITE_RING_TAIL=<n>` | Also prints the last `n` records of each ring. |

The Metal source also reads many narrower switches that exist to bisect a
single optimization (for example `SHARPEMU_METAL_V2_FLUSH_COALESCE`,
`SHARPEMU_METAL_V2_FOLD_CLEARS` and `SHARPEMU_METAL_V2_KERNEL_FILLS`, all on by
default). They are listed in `MetalV2Diagnostics.cs` and next to the code that
reads them, and are not supported settings.
