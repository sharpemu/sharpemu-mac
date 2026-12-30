<!--
Copyright (C) 2026 SharpEmu Emulator Project
SPDX-License-Identifier: GPL-2.0-or-later
-->

# Metal backend

This is an overview for contributors. It describes how the guest's GPU work
becomes Metal work, and where to look in the source. The backend is the
`SharpEmu.Gpu.Metal` package in `src/graphics/SharpEmu.Gpu.Metal/V2`. The
shader translator is `src/SharpEmu.ShaderCompiler.Metal`. A macOS build links
these two and nothing from Vulkan; see [Building](building.md#output-policy).

Behaviour switches are in [Configuration](configuration.md).

## Overview

The shared engine in `src/SharpEmu.Libs/Gpu` decodes the guest's command
buffers and decides what to draw. It talks to a backend through three
contracts:

| Contract | Defined in | Role |
| --- | --- | --- |
| `ICommandStreamHost` | `src/SharpEmu.Libs/Gpu/GpuCommands/ICommandStreamHost.cs` | What the packet interpreter needs: memory fills and copies, end-of-pipe labels, flips. |
| `IRenderHost` | `src/SharpEmu.Libs/Gpu/Rendering/IRenderHost.cs` | What `RenderExecutor` needs: render targets, pipelines, draws, dispatches, barriers. |
| `IShaderPipelineHost` | `src/SharpEmu.Libs/Gpu/Pipelines/IShaderPipelineHost.cs` | What the shader pipeline cache needs: compile and bind programs. |

The command translation layer builds its executor only when one object
implements all three, so `MetalRenderHost` is one class spread over many partial
files (`MetalRenderHost*.cs`, `MetalCommandStream.cs`). The backend object that
the application registers at start-up is
[`MetalV2Backend`](../../src/graphics/SharpEmu.Gpu.Metal/V2/MetalV2Backend.cs)
(`IGuestGpuBackend`). `src/SharpEmu.CLI/GpuComposition.cs` registers the Metal
package at start-up, and the package registers that backend.

```text
guest threads          GPU worker thread                         completion thread
-------------          -----------------                         -----------------
AGC/GNM exports   ->   CommandStreamQueue + packet interpreter   MTLSharedEvent wait
 (src/SharpEmu.Libs)   RenderExecutor -> MetalRenderHost         runs end-of-pipe work,
                         MetalImageCache, MetalGuestMemory         interrupts and flip
                         MTLCommandBuffer encoding                 completions in order
                                |                                         ^
                                v                                         |
                          commit (serial N) -------- signals event N -----+
                                |
                                v
                   window thread: CAMetalLayer present of the flipped texture
```

## Threads

| Thread | Source | Work |
| --- | --- | --- |
| Guest threads | `src/SharpEmu.Libs/Agc` | Submit command buffers. They never encode Metal work. |
| `SharpEmu Metal v2 GPU worker` | `MetalV2Presenter.cs` (`RunWorker`) | Runs the command stream and records everything into the current `MTLCommandBuffer`. Wakes on new work, parks when idle. |
| `SharpEmu Metal completion` | `MetalGpuWorker.cs` (`MetalCompletionQueue`) | Waits for command-buffer completion and runs the work that depends on it. |
| Window thread | `MetalV2Presenter.cs` (`PresentFrame`) | Owns the window and `CAMetalLayer`, and presents. On the CLI path this is the process main thread. |
| `SharpEmu Metal v2 flip pacer` | `MetalV2Presenter.cs` (`RunFlipPacer`) | Promotes finished frames at the window's drawable cadence. The guest's flip event and buffer release follow presentation. |
| Compile threads | `MetalPipelineCompiler.cs`, `MetalLibraryCompilePool.cs`, `MetalShaderPrewarm.cs` | Build pipeline states and libraries away from the worker. |

Other threads reach the worker through `MetalGpuWorkerRelay`, which orders work
before the next command-stream slice without waiting for the GPU. Each worker
pass runs inside an autorelease pool (`MetalAutoreleasePool`), because the
thread has none of its own.

## Metal 4 and the classic API

On macOS 26 and later, on a device of the Metal 4 family, the backend records with the Metal 4 API
(`MTL4CommandQueue`, `MTL4CommandBuffer`, `MTL4ArgumentTable`). Before that, or with `SHARPEMU_METAL4=0`, it records
with the classic one. The rest of the backend does not know which: it works with three small values, `MetalQueue`,
`MetalCommandBuffer` and `MetalEncoder`, which carry either a classic object or its Metal 4 counterpart, and
`MetalQueue.Create` chooses once per queue.

What the classic API does unasked is this fork's own work on the Metal 4 side:

| Source | Role |
| --- | --- |
| `Metal4Queue.cs` | The queue, its residency sets, reusable recordings, memory for small constants. |
| `Metal4Recording.cs` | What one command buffer needs while it records: one argument table per stage, constants, and every object the work names. |
| `Metal4Commands.cs` | A native command buffer and its `MTL4CommandAllocator`, pooled by the queue. Every native command buffer takes 0.5 to 2.3 MiB of its own, so each goes back as soon as the GPU is done with it. |
| `Metal4Resources.cs` | Keeps what recorded work names resident and alive until the GPU is done with it. |
| `Metal4CommandBuffer.cs` | One submission. Metal 4 events belong to the queue, so an event in the middle splits it into several native command buffers, committed together. |
| `Metal4Encoder.cs` | Bindings as GPU addresses and resource IDs, and order: every encoder starts with a barrier on everything the queue was given before, and dispatches of a serial encoder have one between them. |
| `Metal4Feedback.cs` | Completion, GPU times and errors of a commit. |

A resource that no residency set holds reads as zero and swallows writes, without an error, so work must name what it
reaches through a pointer (`UseResource`), as the classic API asks too. The guest memory windows come from residency
sets of each command buffer that uses them, never from the queue's: a queue keeps everything in its sets wired.

Metal 4 has no form of real tessellation. Passes with it run on a classic command buffer inside the submission, ordered
against the rest by an event (`MetalCommandBuffer.ClassicHandle`). `SHARPEMU_METAL_V2_ENCODER_STATUS=1` keeps the whole
backend on the classic API, because Metal 4 does not say which encoder failed.

Sparse textures are of another kind there (`MetalSparseMapping.cs`). A residency set does not hold a texture of a classic
sparse heap, which reads as zero once it has been left alone for a few seconds. The Metal 4 side makes placement sparse
textures instead, picks the heap tiles of each layer itself, and has the queue map them, after waiting for the work before.
Naming such a texture or a view of it names the heap too: the GPU faults on tiles whose heap is not resident.

Rectangle lists are plain triangles on both APIs: six vertices a rectangle, for which the vertex program runs at the
rectangle's three guest vertices and derives the fourth corner (`Gen5MslRectangleList`). It fetches the vertex
attributes itself (`Gen5MslVertexFetch`), converting as Metal's vertex descriptor does.

## Command processing

`CommandStreamQueue` (`src/SharpEmu.Libs/Gpu/GpuCommands`) holds the guest's
queues and the PM4 interpreter. On each worker pass `RunWorkerStep` runs the
relay's commands, then up to 64 command-stream slices. Draws and dispatches go
through `RenderExecutor` into `MetalRenderHost`, which records them straight into
the current command buffer.

A command buffer is committed when the stream asks, when an end-of-pipe
completion needs it, on a flip, after 2048 recorded commands, before a host wait
for the GPU, and for a few other reasons (`MetalFlushCause` in
`MetalRenderHost.cs`). The periodic `[METAL-V2][PERF]` line breaks flushes down
by cause. Several guest submissions can share one command buffer
(`SHARPEMU_METAL_V2_FLUSH_COALESCE`).

Metal binds resources per encoder, while the shared executor records them before
a render pass opens. The host therefore keeps the pending draw state in fixed
fields and applies it at draw time. Render and compute encoders stay open across
compatible work, because on a tile-based GPU every render-pass end stores and
reloads the attachments. Operations that only observe an image must not end the
pass, and a guest cache flush is recorded as a scoped memory barrier when a pass
is open.

Relevant files: `MetalRenderHost.cs`, `MetalRenderHost.Rendering.cs`,
`MetalRenderHost.Descriptors.cs`, `MetalRenderHost.Pipelines.cs`,
`MetalCommandStream.cs`, `MetalPassLoads.cs`, `MetalPassStores.cs`.

## Guest memory

On Apple silicon the GPU and CPU share memory, and the backend makes guest memory
the GPU's memory. `MetalGuestMemory` wraps the guest's direct-memory backing as
no-copy `MTLBuffer` windows (`newBufferWithBytesNoCopy`). Vertex, index,
constant, storage and indirect bindings are then `(window, offset)` pairs and
nothing is copied. GPU stores land in guest memory directly.

Naming a no-copy buffer in a command buffer makes the driver wire all of its
pages for that command buffer, so the windows are kept small:

- The backing is cut into non-overlapping windows of about one granule (32 MiB by
  default). A range inside one window binds it. A range across a cut moves the
  cut (`MetalWindowPartition`, `MetalWindowSet`).
- A range that is backed but not contiguous in the backing is read through a
  guest view, a no-copy buffer over a private mapping of the same pages in guest
  order (`MetalGuestMemory.GuestViews.cs`). It is not made over the guest's own
  mapping: Metal gives the GPU a buffer read-only, without an error, when one of its
  pages is read-only at creation, and watched guest pages are.
- Anything else is staged through a per-submission upload ring
  (`MetalStagingPool`, `MetalStagedStorage`, `MetalStagedRangeCache`).
- Windows are `hazardTrackingModeUntracked`. A submission names only the windows
  its own resolves touched.
- Shader programs that follow raw 64-bit device addresses translate them with two
  loads from a flat table (`MetalFlatAddressTable`, `DeviceAddressFlatLayout`,
  `Templates/address_flat_prelude.msl`), made from the sorted ranges of
  `MetalDeviceAddressTable`. `SHARPEMU_MSL_FLAT_ADDRESSES=0` searches those ranges
  instead (`Templates/address_search_prelude.msl`). `MetalRenderHost.DeviceAddressReach.cs`
  learns which windows such programs reach and names them in later submissions.

The guest backing itself is chunked purgeable memory by default
(`src/platforms/macos/SharpEmu.Host.MacOS/Memory/MacHostViews.Chunked.cs`).
Single-copy textures (`MetalSingleCopy.cs`) use it: when a clean texture's Metal
copy can give its guest bytes back exactly through a retile, the covered chunks
are emptied, and restored the moment anything else wants them.

Host reads of guest memory (label polls, indirect arguments, DMA sources) must
not wait for the GPU unnecessarily. `MetalGpuWriteRanges` records the guest byte
range of each recorded GPU store with the serial that finishes it, and a read
waits only if it overlaps a range that has not completed. `MetalPendingWriteOverlay`
and `MetalRenderHost.LabelOverlay.cs` answer reads of pending command-processor
writes and end-of-pipe labels without a wait. `MetalGuestWriteGuard` is a debug
check that GPU writes stay inside their declared ranges.

## Images and textures

`MetalImageCache` stores images by guest address range:

- Lookup goes through a page-owner table. The key is the `ImageRequest` and
  `ImageDescription` built by shared code in `src/SharpEmu.Libs/Gpu/Images`.
- CPU writes are caught by the shared `PageGuard` write watch
  (`src/SharpEmu.HLE/GpuMemory/PageGuard.cs`) and mark an image CPU-dirty. A
  dirty image is refreshed on the GPU.
- Render targets, storage images and depth images the GPU writes are marked
  GPU-modified. They are written back to guest memory lazily, when a buffer
  binding, an image of another layout or a CPU read overlaps them.
- A request with a compatible layout gets an `MTLTexture` view, reinterpreting
  the format when bytes per texel match.

Tiled guest surfaces never pass through the CPU. `MetalImageTransfer` moves
every image between guest memory and Metal textures with the compute kernels of
`MetalTiler` (MSL source in `MetalTilerShaders.cs`, layout math in
`MetalTextureLayout.cs`), into a linear staging buffer and then a blit per
subresource. That path also covers depth, stencil and block-compressed formats.

Memory limits:

- `MetalImageBudget` sizes the cache from the memory the host has free and the
  kernel's memory-pressure level, and evicts images that are idle
  (`MetalImageCache.Budget.cs`). Eviction writes the texture back first.
- Large array textures are tile-backed only where the guest put data
  (`MetalImageCache.Sparse.cs`). A sampled-only texture is allocated from the
  descriptor's `BASE_LEVEL` down, because titles that stream textures release the
  finer levels and the GPU never samples them (`MetalImageCache.BaseLevel.cs`).
- `MetalHostMemory.cs` reads the host's memory state for the budget.

Other cache behaviours (DCC metadata, depth twins, kernel fills, alias handling)
are in the other `MetalImageCache.*.cs` files.

Packed 16-bit colour targets (5_6_5, 5_5_5_1, 1_5_5_5, 4_4_4_4) are rendered
into Metal's native packed formats (`MetalRenderHost.FormatSupport.cs`), so an
export is rounded once to the nearest code of each field (ties to even, after
the half-precision step Apple's colour pipeline takes for these targets). This
differs from upstream on purpose: upstream's Vulkan
backend draws them through an RGBA8 proxy and packs afterwards
(`PackedColorShaders.cs`), rounding each export twice (unorm8, then
`floor(code / 255 * max + 0.5)`), which can land one code lower or higher. The
fork's rule is pinned on the device by
`PackedFormatQuantizationSceneTests.ExportedValuesAreRoundedOnceToTheNearestCode`.

## PSSR super resolution

A PSSR dispatch (`SuperResolutionPacket`, PM4 NOP marker 0xE5A) reaches `ICommandStreamHost.DispatchSuperResolution`
(`MetalRenderHost.SuperResolution.cs`) and runs on the worker in stream order. The output image is bound as a storage
image (which takes GPU ownership and marks it written, as a guest compute write does), the inputs as textures; the open
pass ends (`PassEndCause.SuperResolution`) because MetalFX encodes on the command buffer. `MetalSuperResolution.cs`
then takes the first path that fits: MetalFX temporal scaling, MetalFX spatial scaling (on the colour sampled where the
jitter moved it), upstream's jitter-compensated blit, a plain scaled blit (`MetalJitterBlit.cs`). MetalFX works on
scaler-owned private textures: a compute pass that waits on the host's encoder fence copies the inputs in, MetalFX's
encoders follow it through Metal's tracking of those textures (on Metal 4, through a fence of the scaler's own), and a
second compute pass copies the result into the guest output and updates the fence. Scalers are rebuilt when the context, input or output size, colour precision,
exposure mode or reactive mask change, and start without history; they are released after 120 flips without a
dispatch. MetalFX takes the guest jitter as it is and the guest motion-vector scale as it is (both pinned by
`MetalSuperResolutionDeviceTests`).

MetalFX has to know whether a larger depth is nearer. The projection in the request says so when there is one. The MFSR2
form of a request carries none (its matrix and planes are zero); then the direction is the one most of the game's draws
tested depth with, on a depth buffer of the size of the request's (`DepthTestsRunReversed`).

In PS5 mode with `SHARPEMU_PSSR_QUALITY` the request still names the game's full output, unless a display patch made
that the planned one, while `SuperResolutionPlan` (from the screen's size, at most the display the game is told it has)
says how far to scale. When the plan covers the request (`SuperResolutionPlan.Covers`), MetalFX stops
at the planned output (`MetalSuperResolutionFrame.ScaledWidth/ScaledHeight`) and the second compute pass expands that to
the game's output (kernel `sr_expand`, which keeps each source pixel sharp and blends only the output pixels that
straddle two of them). A dispatch that steps down to a basic path is blitted to the whole output directly.

The capture dump (`MetalSuperResolutionCapture.cs`) writes upstream's file layout.

### Frame interpolation

With `SHARPEMU_FRAME_INTERPOLATION=1` a flip that follows a temporal upscale brings a second picture: the frame halfway
between the previous flip and this one, made by `MTLFXFrameInterpolator` (`MetalFrameInterpolator.cs`). It is encoded at
the flip (`MetalRenderHost.FrameInterpolation.cs`), after the flip's copy and in the same command buffer, from the two
finished pictures, the depth and motion vectors the temporal scaler was given, and the camera of the PSSR request (field of
view and aspect from the projection, near and far plane). A request in the MFSR2 form has no camera; MetalFX then keeps its
own values, which the log says once. Motion vectors are in input pixels from the current position to
the previous one, as for the scaler (pinned by `MetalFrameInterpolatorTests`). MetalFX keeps a history, so the first frame
after a cut or a gap is encoded too, but not shown. For the next one or two it can still return the newer picture itself.

When the upscaled image is itself a display buffer, what the game draws on it before the flip is its HUD: the picture is
copied right after the upscale, and MetalFX interpolates that and puts the HUD of the newer frame on top. Otherwise the
HUD is part of the picture and is interpolated with it.

The presenter (`MetalV2Presenter.GeneratedFrames.cs`) shows the generated frame when video-out lets the flip reach the
display, and the flip itself half of the last flip interval later. The guest is told its flip was shown at the first of the
two, so its frame rate and buffer use do not change. A flip still waiting when the next one is due is dropped, so the
frames on screen never go back in time. Every reason for a flip without a generated frame is an entry of
`MetalInterpolationRefusal`, counted in the `interp=[...]` field of the PERF line.

## Synchronization

Each committed command buffer gets a serial. The serial is signalled on one
`MTLSharedEvent` when the command buffer finishes. The completion thread waits on
the event and, in serial order, runs end-of-pipe label writes, interrupts and
flip completions. A global Objective-C completion block
(`MetalCompletionSignal.cs`) wakes it, so it does not poll.

The worker waits for the GPU only when it has to: a host read that overlaps an
unfinished GPU write, and a few other host paths. Each wait is counted by reason
(`MetalWaitReason`), and the periodic counter line reports them. A wait that
takes more than 20 ms logs `[METAL-V2][SLOW-WAIT]`.

A flip hands the cached image's `MTLTexture` to the window thread together with
the serial it needs. The window thread presents once that serial has completed.
The frame never travels through the CPU. HDR output uses an extended-range
drawable (`MetalV2HdrOutput.cs`, `MetalV2Presenter.Hdr.cs`).

## Shader translation

`SharpEmu.ShaderCompiler` decodes guest shader instructions into an IR
(`Gen5ShaderTranslator.cs`, `Gen5ShaderIr.cs`). `SharpEmu.ShaderCompiler.Metal`
turns a compile request into Metal Shading Language source
(`Gen5MslTranslator*.cs`), which the host compiles with `MTLDevice` at run time.

- Resources reach a shader through one argument buffer per stage. Its layout
  mirrors the binding layout (`Gen5MslArgumentLayout.cs`). The host fills it
  directly.
- `Templates/*.msl` hold the fixed helper code ("preludes") that a translated
  module includes on demand: format loads, buffer offsets, coherent loads, pair
  atomics, 64-bit float, ray-box intersection and mip statistics.
- Control flow is emitted structured (`if` and `while`) when the program's
  control-flow graph allows it (`Gen5MslTranslator.Structured.cs`), and with
  labelled breaks, which express any graph, when it does not
  (`MslLabelledControlFlow.cs`). The program-counter dispatcher is left for the
  mesh programs neither can take, for programs that would nest more than 110
  levels deep, and for `SHARPEMU_MSL_STRUCTURED=0` or
  `SHARPEMU_MSL_LABELLED_FLOW=0`: it is one loop around the whole program, and
  Metal's compile time grows with the square of the program inside a loop. Guest
  registers are declared only as far as the program uses them.
- Primitive-shader (NGG) programs become Metal mesh functions
  (`Gen5MslTranslator.Mesh.cs`) and run as mesh render pipelines
  (`MetalRenderHost.MeshIndirect.cs`, `MetalMeshletCache.cs`).
- A step cap on translated loops stops a mistranslated loop from hanging the GPU.
- `Gen5MslCodegenOptions.cs` lists the code generation switches. Most of them are
  optimizations that an environment variable turns off for bisecting.
- `Gen5MslDump.cs` writes translated MSL and the guest instruction listing for
  a shader hash. See [Configuration](configuration.md#diagnostics).

`MetalV2Backend.TryCompileProgram` calls the translator.
`MetalRenderHost.Pipelines.cs` builds the pipeline states, keyed by
`MetalPipelineStateKey`, and the shared shader pipeline cache keeps the compiled
programs.

## Shader and pipeline caches

Compiling MSL and pipeline states is the slowest part of a first run, so the
backend layers several caches. All of them are per title, under
`user/pipeline_cache/<title ID>/metal-v2/` in the data root, except the macOS
system cache.

| Cache | Source | Content |
| --- | --- | --- |
| Binary archive | `MetalBinaryArchive.cs` | The title's own `MTLBinaryArchive` files: one file per compiled library, which stands in for the MSL front end (and holds the pipeline binary for a compute program), plus segment files of render pipelines. Files carry a trailer and checksum, are bounded in size (8 GiB by default) and are discarded when the device, macOS version or format changes. |
| Prewarm lists | `MetalShaderPrewarm.cs`, `MetalLibraryPrewarm.cs` | Programs a session compiled. The next start compiles them again before the guest needs them, and holds the guest at its first frame until the first frame's programs are ready. A progress bar is drawn over the splash meanwhile. |
| Static precompile | `MetalStaticPrecompile.cs`, `MetalShaderPrecompile.cs` | Programs the game has not used yet, found in the shader inventory and in the game's files, compiled in the background behind the game. `--precompile-only` runs it to completion. |
| Device-address reach, data-load slots | `MetalRenderHost.DeviceAddressReach.cs`, `MetalDeviceDataLoadsStore.cs` | Small per-title profiles learned from a previous run. |
| macOS shader cache | the system | The driver's own per-app cache, which makes a repeated compile of the same source cheap. |

`MetalCompileScheduler` orders the driver's compiler between the game's own
compiles and the background work, so the background work yields to the game.
`MetalPipelineCompiler` builds pipeline states off the worker thread; a draw
whose pipeline is not ready is held or left out rather than blocking the worker.
`MetalRenderHost.ShaderCache.cs` releases idle modules and pipelines past a
limit.

## Tests

The Metal tests, including the device-gated ones, are described in
[Testing](testing.md).
