# Two-process split: wiring contract (Phase 2)

Status: implemented behind the flag, 2026-10-24 (SharpEmu.GpuSplit; transport protocol 7). Design: `SPLIT-PLAN.md`
(repo-external draft), Phase 0 rates: commit `fc963f02`, shared memory: `docs/macos/split-shared-memory.md`,
transport: `src/SharpEmu.GpuRemote`.

Flag: `SHARPEMU_GPU_PROCESS=1`. Off by default; nothing changes without it.

## Roles

| Process A (x86-64 under Rosetta, `SharpEmu.CLI`) | Process B (native arm64, `SharpEmu.GpuHost`) |
|---|---|
| Guest CPU, HLE exports, kernel event queues, VideoOut state machine | GPU worker: command interpreter (`SharpEmu.Libs` GPU engine) + Metal v2 render host + image cache |
| Owns guest memory, page protections (`mprotect`), the write-fault signal handler | Guest memory through the shared backing (`GuestReplica` at guest address + K, `GuestViewTable`) |
| `GuestGpuMemory` + `PageGuard` used by the fault handler (no watches of its own) | Its own `GuestGpuMemory` over `RemoteGuestAddressSpace`; its `PageGuard` asks A to apply protections |
| `SplitGpuSession`: `RemoteGpuBackend` (`GuestGpu.Register`), `RemoteImageStore`, `RemoteGpuQueueRelay` | `SplitGpuHost` (the `GpuProcessClient` service): the real `MetalV2Backend`, called from the loops |
| Input from B's events into the HLE pad/keyboard state (`HostWindowInput`) | The window, `CAMetalLayer`, present loop, input capture (AppKit on the main thread) |

A starts B at the first read of `GuestGpu.Current` (by then the runtime has made the shareable backing):
`SplitGpuComposition` replaces `MetalGpuBackend.Register` in `GpuComposition`. B composes the Metal backend once A's
`SplitStart` arrives (`GpuHostMain.ComposeMetal`). `SHARPEMU_GPU_HOST_BACKEND=probe` composes a test backend instead
(no Metal, no window; `SplitCrossProcessTests`).

## Measured rates that shape it (Phase 0)

GTA street / Wukong intro: write faults 7-87/s and 1-3/s (synchronous is fine); managed writes ~1.2M/s and
150-290K/s (must be filtered locally in A); shader-header lookups ~100K/s and 9-19K/s (must be local in B);
page watches 100-2600/s (batch); submissions 30 and 200-350/s; SubmitDone/flips ~15/s; mapping changes <= 1/s.

## Messages

All records are little-endian blittable structs (`GpuSplitMessages.cs`) on the transport rings; synchronous calls use
`SyncCallTable` both ways: A → B (`SyncCalls`, signal-safe on the A side) and B → A (`ReverseSyncCalls`, ordinary B
threads). Add new kinds at the end of the enums; bump `GpuRemoteProtocol.Version` (now 27; the history is in its
remarks).

Revision 7 combines frame-boundary messages, input-change/display reservations and
the pending-writeback page summary. Independent revisions 4, 5 and 6 are rejected
on attach because their shared layouts differ. Both processes must use revision 7.

Revision 12 adds the display refresh-rate notice, the console model in the start record, the PSSR capture call and
the host compile-stall state in the application block (below). A revision-11 peer is refused on attach (layout) and in
the hello exchange; both processes must use revision 12.

Revision 13 adds the `AllocateFlipId` reverse call and `ReserveFlipRequest.AllocatedId` (below), for the Metal host's
posted flips (`SHARPEMU_METAL_V2_ASYNC_FLIP`). The request record grows by eight bytes, so a revision-12 peer is
refused on attach and in the hello exchange; both processes must use revision 13.

Revision 16 makes the `ShaderHeader` and `FusedProgram` records carry the descriptor snapshots A captured when the guest
registered the shader (below). The guest owns a shader's descriptors only for the registering call (UFC 6 builds them
on its stack), so B must not read them from guest memory later. Both records grow and gain variable-length tails, so a
revision-15 peer is refused on attach and in the hello exchange; both processes must use revision 16.

Revision 17 carries native AGC flips (upstream #1210, `sceAgcDcbSetFlip`'s release-memory packet): the reverse calls
`FindAgcFlip` and `ReleaseAgcFlip`, and the AGC display buffers' holds in the application block (below), which B's
display waits read. A revision-16 peer is refused on attach and in the hello exchange; both processes must use
revision 17.

Revision 18 adds `FpsLimit` to the video options in the start record (upstream #1233), so B's copy of the options
carries the frame limit (`--fps-limit`, `SHARPEMU_FPS_LIMIT`). A paces flips by it (`FlipPresentableAt`), and B's flip
pacer already sleeps until that time through `NextFlipPresentTimestamp`. The start record grows from 88 to 96 bytes, so
a revision-17 peer is refused; both processes must use revision 18.

Revision 19 adds the notices `GuestClockHeld` and `GuestClockReleased`. B's guest clock holds (its shader compile waits,
`SHARPEMU_PAUSE_ON_COMPILE`, and the guest frame pacer, `SHARPEMU_MIN_GUEST_FPS`) reach A, whose clock the guest reads:
B sends one notice at each outer pause and resume of its clock (`GuestClockHold.Forward`), in order, and A's reader holds
A's clock (`GuestClockHold.Pause`/`Resume`) at once, not on the guest-call thread. A's hold is one pause however many B
sends, and it is given back when B releases it, the session ends or B is lost. The TSC state B's clock keeps is not
carried: B runs no guest code. A revision-18 peer is refused; both processes must use revision 19.

Revision 20 adds the system UI (upstream #1212: the pause menu and screenshots). The menu, `Screenshots` and the PNG
write are A's (`SplitSystemUi`, its own thread, like the window thread in one process); the window, the presenter and the
keys are B's (`SplitSystemUiWindow`, the window's `SystemUiWindow.Sink`). New records, kept together after
`SubmitCommandBytes`: `SystemUiRequest` (30) and `PausedFrame` (31) A → B, `CapturedFrame` (32) and `SystemMenuPointer`
(33) B → A; notices 9-13 (`ToggleSystemMenu`, `TakeScreenshot`, `FullscreenState`, `PerformanceOverlayState`,
`HostDisplayScale`). No new calls: the reverse opcodes stay at 15. Frames cross in pieces on the rings: 256 KiB A → B,
64 KiB B → A (a quarter of the 256 KiB B → A ring; a 4K frame is 33 MB, about 500 pieces). Unlike host frames and
overlay layers, these pieces do not hold the writer's gate for the whole frame: one sender per frame kind writes them in
order and takes the gate per piece, so guest GPU traffic, B's protection requests and replies, and the window's records
pass between them (the receivers assemble one frame of each kind at a time, which other records do not disturb). A frame
header is checked before anything is allocated: sides 1..16384, total exactly width × height × 4 and at most 160 MiB
(`FramePieceMessage.IsValidFrame`); anything else is refused and reported. There is no side channel for bulk bytes: the
only shared memory between the processes is the channel region holding the rings (`GpuRemoteChannel`), so frames use
the rings, as host frames and overlay layers do. The
overlay layer record grows by `Order` and `HorizontalOffset` (56 bytes), its `Id` is the layer's stable id (no longer
its index), and `Visible` 2 moves a layer B holds without its pixels (a banner sliding). A revision-19 peer is refused;
both processes must use revision 20.

Revision 21 adds immersive keyboard and mouse and the controller settings (upstream #1244). The pad is read in B (its
window owns `MacGameControllerGamepad`, which applies the bindings, dead zones and touch-pad halves); `MouseLook`, the
system menu, the system dialogs and the pad state the guest reads are A's (`SplitInput`); the window's half is
`SplitInputWindow`, the window's `InputWindow.Sink`. `GamepadStateWire` grows by `InputProfile` (the keyboard profile
B's bindings chose) and three reserved bytes. New records after `SystemMenuPointer`: `MouseMotion` (34) B → A and
`InputSettings` (35) A → B; control `MouseCapture` (6) A → B; notice `ActiveController` (14) B → A. A runs upstream's
capture rule (immersive mouse on, no menu or dialog taking input, B's window focused) so `MouseLook` counts the mouse as
held only while B can hold it; B holds the cursor while A wants it, its window has focus, and neither the menu nor the
performance overlay's edit mode needs the cursor. No new calls. A revision-20 peer is refused; both processes must use
revision 21.

Revision 22 widens the guest address space both processes track from 1 TiB to 2 TiB (`TrackerLayout.SpaceBytes`). On
macOS 27 the host keeps `[0xF_C000_0000, 0x70_0000_0000)`, so a title that reserves most of the application area in one
piece (Unreal asks for `0xC0_0000_0000`) is placed at `0x70_0000_0000` and its frame buffers and PRT aperture lie above
1 TiB, up to `0x15C_0000_0000` (`GuestMemoryLayout.ShiftedUserAreaEnd`). B's replica of the guest range covers
`[0, 0x200_0000_0000)` and the two page bitmaps of the application block double (64 MiB of address space each, the block
128 MiB, touched only where pages are watched or pending). No message changes; a revision-21 peer is refused because
the block's layout differs.

Revision 23 adds B's GPU progress in the application block (below), which A's stall watchdog reads before it ends a
silent guest, and the `StallReport` query. A revision-22 peer is refused on attach and in the hello exchange; both
processes must use revision 23.

Revision 24 names who makes a guest write in `CpuWriteRequest` (the kind of writer and its thread, for the warning when a
write waits long for a GPU write-back) and lets B answer `Again`: the write must be announced once more before it lands. A
revision-23 peer is refused; both processes must use revision 24.

Revision 25 carries PS5-mode upscaling (upstream #1267) in `SplitStart`: the quality in effect, in the former reserved
field, and the plan's render and output size at the end of the record. A decides both when it loads the game, before B
starts. A revision-24 peer is refused; both processes must use revision 25.

Revision 27 adds `CreatedShader` (36, A → B, below). `sceAgcCreateShader` runs in A and the shader inventory is open in B,
so until then no created program reached the background precompile with the split on. A revision-26 peer is refused.

### Start

| Record | Fields | Semantics |
|---|---|---|
| `SplitStart` (A → B) | view log sequence, window options, HDR flag, console flags, service name, title id, upscaling quality, planned render and output size | B connects the guest memory (`SplitGuestMemory.Connect`), builds its address space and `GuestGpuMemory`, installs the seams, composes the backend. The title id is fixed before guest code runs and is answered locally in B from then on. Console flags bit 0 (`GpuSplitConsoleFlags.Pro`) is A's `ConsoleHardware.IsPro` (the launcher's console model): B configures its own `ConsoleHardware` with it before it composes the backend, so what B decides by the model (PSSR, `PsmlExports.CaptureEnabled`) matches A. The upscaling quality is 0 for off, else `SuperResolutionQuality` + 1; B adopts it with the plan (`SuperResolutionSettings.Adopt`) and fails the start on a quality it does not know. |
| `SplitReady` (B → A) | status, replica base, error text | A attaches its proxies only after this. A throws `GpuProcessException` with B's error text otherwise. |

On attach A replays every span registered so far (`GuestGpuMemory.AttachSpanObserver`), every shader header and every
fused program.

### A -> B, asynchronous (ring)

| Message | Fields | Semantics |
|---|---|---|
| `SubmitCommandStream` | queue, address, dwordCount, submissionId, viewLogSequence | B first `GuestReplica.Sync(viewLogSequence)`, then `SubmitCommandStream`. |
| `FlipRequest` | videoOutHandle, displayBufferIndex, address, width, height, pitch, hdrRequested, flipRequestId | `TrySubmitGuestImage`. A takes it as accepted when it sends; a refusal comes back as a `FlipEvent(Refused)` record, which A applies as `MarkFlipPresented` (the order against the export's own `CompleteFlip` does not matter). |
| `CpuWrite` | address, size | A managed write that has landed, only for ranges the GPU-interest summary marks. B calls its stores' `MarkCpuWriteLanded` in ring order, before any later submission. |
| `ShaderHeader` | codeAddress, headerAddress, code size, scratch dwords, input-semantics count, direct-resource count, flags (has user data, user data readable, has direct offsets), table lengths + the 0x60 header bytes, input-semantic dwords, direct-resource offsets (u16) | Mirrors `AgcExports._shaderHeadersByCode` into B (lookups stay local in B) with A's `ShaderDescriptorSnapshot` (`AgcBackendServices.MirrorShaderSnapshot`): B never captures a descriptor from guest memory. A sends the snapshot its table holds when the registration is reported; a later registration of the same code sends its own. Encoded by `SplitConvert.ToWire`, a length mismatch is refused (`InvalidDataException`). |
| `CreatedShader` | codeAddress, headerAddress, the guest thread that created it, header length + the AGC header as `sceAgcCreateShader` found it (before the call relocates it) | Protocol 27. B's shader inventory (`ShaderInventory.CaptureForwarded`) takes it as a creation of its own, with the code read from shared guest memory, so B's background precompile (`MetalStaticPrecompile`) hears of the programs the game creates. The thread keeps the pairs apart: a geometry program followed by a pixel program on one thread is a pair. |
| `FusedProgram` | entry, entryHeader, continuation, continuationHeader (zeros: unregistered), original entry address, entry and continuation sizes, continuation scratch dwords, flags (scratch present, SH registers present), register count + the entry's SH register pairs | Mirrors `Gen5ShaderTranslator`'s fused-program registry, which B's command streams read, keyed by B's address space, with the `FusedProgramDescriptor` the registering call captured. An unregistration carries no descriptor. |
| `Control` | EnsureStarted(w,h), HideSplashScreen, RequestClose, CountShaderCompilation, TextInput(on), MouseCapture(on) | One-way calls of `IGuestGpuBackend`. RequestClose also requests B's session shutdown. TextInput follows A's `SystemDialogInput.WantsText` (the IME keyboard is up): B's window then turns key presses into typed text. MouseCapture (protocol 21): width 1 while A's game side wants the cursor held (`MouseLook.Enabled`, no `SystemDialogInput.MenuActive` or `Capturing`), 0 when it stops; at the start and on every change; any other width is refused, counted and reported and the cursor is not held. |
| `HostFrame` | width, height, total, offset + piece | `Submit` of a CPU frame (splash, video), in pieces of 256 KiB written back to back. |
| `OverlayLayer` | id, visible, revision, surface size, place, size, total, offset + piece | An in-game overlay layer (IME keyboard, save data list) A painted for B's drawable (`SplitOverlayLayerSender`), in pieces of 256 KiB written back to back; visible 0 hides it. B's presenter draws it over every frame (`RemoteOverlayLayers` is its `OverlayLayerOutput.Source`). |
| `GamepadOutput` | rumble, trigger rumble, adaptive triggers, lightbar | To the pad, which lives with B's window. |
| `VideoOptions` | window options | Options configured after the start. |
| `SystemUiRequest` | kind, serial | Protocol 20. `CaptureFrame` (serial names the request; B asks its presenter once however often A asks), `CancelCapture`, `ClearPausedFrame` (the menu closed: B presents guest frames again), `ToggleFullscreen` and `TogglePerformanceOverlay` (run on B's window thread at its next poll: AppKit). |
| `PausedFrame` | width, height, HDR, total, offset + piece | Protocol 20. The menu's dimmed backdrop, in 256 KiB pieces; B shows it (`PresenterFrameCapture.ShowPausedFrame`) once every piece arrived, and B's window counts the menu as open while it shows. |
| `InputSettings` | length + UTF-8 JSON | Protocol 21. A change made in A's in-game menu (`LiveInputSettings.Apply(.., sendToLauncher: true)`) when A has no launcher channel (a CLI launch); with a launcher the change goes A → launcher → channel file → B instead. At most 64 KiB; the length must match the record, the bytes must be strict UTF-8 and parse as `InputSettings` (`InputSettings.TryParse`); anything else is refused, counted and reported, and nothing applies. B applies it without sending it on. |
| `FrameBoundary` | ticket | The ordering half of a split `SubmitDone` (`BeginSubmitDone`): B queues the boundary behind the submissions before it and keeps its wait for `WaitFrameBoundary`. A sends it under its submission gate and waits after releasing it. |

### A -> B, synchronous (`SyncCalls`)

Calls marked *barrier* carry the number of split records A had written; B serves them once its ring thread handled that
many, so they come after A's earlier records.

| Opcode | Request | Response | Semantics |
|---|---|---|---|
| `SubmitDone` (barrier) | - | IdleOutcome | B's `SubmitDone`: returns at the frame boundary. With A's session shutdown requested A sends `RequestClose` and answers `Cancelled` itself. |
| `WaitFrameBoundary` (barrier) | ticket | IdleOutcome | The waiting half of a split `SubmitDone`: runs the wait B kept for the `FrameBoundary` record of that ticket. |
| `BracketBegin` | kind, barrier (AfterPendingCommandStreams only) | bracket id | `GuestGpuMemory.RunMappingChange` / `Unregister` in A (kind MappingChange: the relay's `TryRunAfterPendingWork`) and `RunAfterPendingCommandStreams` (kind AfterPendingCommandStreams). B parks its GPU worker (`WorkerBracket`: B's own `RunMappingChange` / `RunAfterPendingCommandStreams` hand the worker a park loop); A then runs the work itself, as the GPU queue thread (`RemoteGpuQueueRelay.IsGpuQueueThread`). |
| `BracketEnd` | bracket id, viewLogSequence | - | B syncs its replica that far on the parked worker and lets it go. |
| `Fault` | kind, address, size | handled, restoration version | From A's signal handler (`RemoteImageStore.MarkCpuWrite`, allocation-free). B runs its stores' fault path, then waits until A applied every protection B requested so far: the guest retries the access as soon as this answers. Every write fault crosses (the page faulted because B protected it). When no store handled it, B answers its guard's write-restoration version of the page: a watch removed before the fault reached the store. A retries the store once per version when the page is writable (one process's `TryRetryReleasedWrite`, from B's guard). |
| `CpuWrite` | address, size | handled | A managed write before it lands, when both the interest and pending-writeback summaries mark it (all interested pages count as pending until B publishes the pending summary live): B's `MarkCpuWrite` (the cache publishes a GPU-written image before the write lands over it). From A's reverse-call threads and from inside a bracket it is sent as a `CpuWrite` record instead (there B's worker cannot take the writeback: the in-process cache's rule for a store from the worker). No barrier. |
| `SpanRegister` / `SpanProtect` / `SpanUnregister` | address, size, protection, bracket id | (handled) | B's `GuestGpuMemory` follows A's spans and permission ledger (`IGuestSpanObserver`, `RemoteImageStore.Unregister`). B's page guard owns the host protections of every span: A's `Register` / `NoteProtected` apply none of their own when the call succeeds (A's watch-less guard would hand back, for a moment, rights B's watches took); on a failed call A applies the plain guest protection. An unregistration inside a bracket runs on B's parked worker. B waits for the protections it requested before it answers, so they land before A unmaps, remaps or lets the guest go on. |
| `SpanUnregisterList` | bracket id, count, then up to 31 (address, size) | - | `SpanUnregister` of several ranges in one call and one stop of the worker (`RemoteImageStore.Unregister` of a list). |
| `Query` | which | value | Performance counters, HDR output support, mesh pipelines. |
| `PssrCapture` | kind (Request, InProgress), frames, context id | value | The guest's `scePsmlMfsrRequestCapture` (value = the export's result: 0, or busy while a capture is pending) and `scePsmlMfsrIsCaptureInProgress` (value 1/0). The capture state lives in B, where the images are and where the backend's PSSR dispatch takes it (`PsmlExports.BeginCaptureFrame`); A's `PsmlExports.CaptureRelay` sends the calls. A call rather than a `Control` record because the export returns busy and a later in-progress question must see the request. F10 in the game window does not cross: B's `MacHostWindow` calls `PsmlExports.RequestCaptureFromWindow` itself. |

`IsGpuGuestImageAvailable` and `RegisterKnownDisplayBuffer` are constants in Metal v2 and are answered in A.
`TryCompileProgram` and `GetDepthOnlyFragmentShader` run only in B (the command streams that use them run there).

### B -> A, asynchronous (ring)

| Message | Fields | Semantics |
|---|---|---|
| `ProtectRequest` | sequence, address, size, guest access, access, flags | B's `PageGuard` (watch arm/drop, ledger changes). A applies it at once on its inbound thread (`TryApplyDerivedProtection`, skipping memory A no longer registers) and raises the shared protection counter (below). A request that takes rights away waits in B until it is applied; one that gives them back does not (the fault path waits instead). |
| `Interrupt` | eventId, contextId | `EndOfPipeEvents.Deliver` in A, for an interrupt raised on B's ring thread. Elsewhere interrupts are calls (below). |
| `FlipEvent` | kind, flipRequestId | Flip steps sent from B's ring thread (a refused `FlipRequest`). Elsewhere flip steps are calls (below). |
| `VideoOutNotice` | kind, text | CancelOutstandingFlips, PresentationWindowClosed, ReportPresentedFrame, SelectedGpuName, TypedText (`SystemDialogInput.OnText` in A), DisplayRefreshRate (text: decimal hertz; B's `MacHostWindow` publishes the window screen's `maximumFramesPerSecond` into B's `HostVideoHost`, whose `DisplayRefreshRateChanged` sends it at the start and on every change; A publishes it into its own `HostVideoHost`, so `sceVideoOutIsOutputSupported` offers 119.88 Hz only on a screen of 119 Hz or more, unless `SHARPEMU_GUEST_REFRESH_RATE` overrides). |
| `OverlaySurface` | width, height | B's drawable size, at the start and on every change: A paints the overlay layers for it. |
| `Input` | focus, pressed keys, gamepad state and name | B polls its `HostWindowInput` every 4 ms and sends it when it changed; A applies it to its own `HostWindowInput`. |
| `VideoOutNotice` 9-13 | kind, text | Protocol 20, queued to A's menu thread. `ToggleSystemMenu` (the menu key, F6 on macOS) and `TakeScreenshot` (F5) from B's window; `FullscreenState` and `PerformanceOverlayState` ("1"/"0", at the start and on every change, read at each window poll); `HostDisplayScale` (invariant decimal: the window's `backingScaleFactor`, at the start and on every change; A sets `OverlayStyle.HostDisplayScale`, which sizes banners and hints). |
| `CapturedFrame` | width, height, HDR, SDR white level, total, offset, serial + piece | Protocol 20. B's capture of the next presented frame (guest frame only, no overlays), in 64 KiB pieces sent from a pool thread (B's window thread never waits on the ring); total 0: the capture failed. A delivers it to the waiting callbacks only when the serial is A's latest request (a late frame for a cancelled request is dropped). When the session ends or B is lost A answers a waiting capture with no frame and the menu closes, releasing the guest pause and its clock hold. |
| `SystemMenuPointer` | action, x, y, window width, height | Protocol 20. Pointer moves, clicks and wheel steps in B's window while the menu is open, in content-view points (top-left origin) with the view's size, for `SystemMenu.Pointer` in A. |
| `MouseMotion` | counts x, y, uptime ns, event count | Protocol 21. Relative motion (`-[NSEvent deltaX/deltaY]`, y down) while B holds the cursor, summed over at most 4 ms per record (no displacement is lost; a clamped remainder goes in the next record), stamped with the newest event's time on the uptime clock both processes' `Stopwatch` reads. A refuses non-finite counts, more than 1,000,000 counts, zero events, a time not on the uptime clock or more than 1 s ahead, and adds the rest to `MouseLook` with the event's time (never in the future). |
| `VideoOutNotice` 14 | kind, text | Protocol 21. `ActiveController`: `guid\tname` of the controller B reads (`LiveInputSettings.Controller`), empty for none; at the start and on every change. A sets its `LiveInputSettings.Controller`, which the in-game menu's dead-zone controls use. A refuses a GUID that is not up to 64 ASCII letters, digits and dashes, or a name over 256 bytes or with control characters (B replaces them with spaces and cuts the name). |

A's inbound thread applies protections itself and hands everything else to an event thread, in order, so a slow event
(an event-queue lock, the video-out lock) never holds up a protection.

### B -> A, synchronous (`ReverseSyncCalls`)

What B's GPU code asks of A's video-out state (`VideoOutBackendServices.Bridge` in B is `RemoteVideoOutBridge`):
`TryReserveFlip` (with A's HDR flag), `IsFlipDone`, `CanPresentFlip`, `NextFlipPresentTimestamp`, `TryGetDisplayBuffer`,
`GetFlipEventCount`, `ReleaseNoBufferFlip`, `IsFlipPresentationPending`, `IsHdrOutputRequested`, `QueryString`
(window title), `FlipEvent` (CompleteOnGpu, Presented, Discarded, Cancelled, Completed: applied before the call
returns, so the presenter's next question sees it) and `TriggerInterrupt` (B's `EndOfPipeEvents.Redirect`): the GPU's
completion thread raises interrupts and flip steps in the order the GPU finished them, and as calls they reach the guest
in that order. `Stopwatch` timestamps cross unchanged: both processes read the same clock. A serves them on four
threads. A reverse call is never retried (a flip reservation must not happen twice), so it waits as long as A's own
long calls do.

`AllocateFlipId` (protocol 13) is the command thread's: with `SHARPEMU_METAL_V2_ASYNC_FLIP` (default on) B takes a GPU
flip's id where it parses the flip and queues the flip's capture to its worker, which later calls `TryReserveFlip`
with `AllocatedId` set to that id. A records the id under its video-out lock (`VideoOutExports.AllocateGpuFlipId`,
the buffer counts as flipped for `IsFlipDone` from then on) before the call returns, so the reservation that names
it, made only after B has the answer, always reaches A after it, whichever of A's threads serves the two calls. A
reservation naming an id A does not hold (cancelled by `CancelOutstandingFlips`, or never handed out) throws in A and
B's worker cancels the flip. Completions (`FlipEvent`) are unchanged: the worker queues the flip's end-of-pipe work
after the capture, so they still reach A in GPU completion order.

`FindAgcFlip` and `ReleaseAgcFlip` (protocol 17) are the command thread's too. `sceAgcDcbSetFlip` reserves its flip in
A (`VideoOutExports.ReserveAgcFlip`, a GPU-queued flip whose packet carries the id's low byte in its interrupt context
and the buffer's label address). When B's interpreter reaches the packet it asks A for the flip the context and label
name (`FindAgcFlip`, zero: no flip, the packet is an ordinary release-memory), waits for a flip slot, and releases it
(`ReleaseAgcFlip`: A gives it the next release order and publishes the hold before it answers, with the flip's buffer,
mode and argument). B then captures it under that request (`MetalRenderHost.PrepareRecordedGpuFlip`; posted to the
worker with `SHARPEMU_METAL_V2_ASYNC_FLIP`) and records its end-of-pipe completion, which reaches A as the other flips'
`FlipEvent`s do. The display waits (`sceAgcDcbWaitUntilSafeForRendering`'s pad packet, polled while it suspends) make no
call: they read `CurrentEopOrder` and the buffer's hold from the application block.

### The rule that keeps the threads apart

B's ring thread never calls into A: a guest thread holding the video-out lock may be blocked writing into a full A -> B
ring, and a call from the ring thread would need that lock. So what the ring thread runs that would ask A (the title id,
the HDR flag, the GPU name) is answered from copies or sent one way, and a flip refused there is a record. The
bridge refuses (and reports) a call from the ring thread.

## Memory

- B attaches the guest backing (`MacOSHost.ConnectGuestMemory`), maps it as a mirror, maps the `GuestViewTable`
  read-only and attaches a `GuestReplica` at guest address + K (`SplitGuestMemory`). `RemoteGuestAddressSpace`
  implements `ICpuMemory`, `IGuestBackedSpace`, `IGuestAddressSpace` and `IGuestDerivedProtectionAddressSpace` over it:
  bytes through the mirror via the table (`GuestMirrorTranslator`), `TryResolveBackingAlias` = mirror addresses,
  `BackingAliasRange` = the mirror, `TryResolveBackedHostView` = the replica (synced first), protections = requests to A,
  allocation members unsupported (the GPU side never allocates guest memory), `ProtectionPageSize` = 4 KiB (A's).
  Writes B's GPU code makes go through B's own `GuestGpuMemoryHook`, as a write through the guest space does in one
  process.
- B follows the view log at every submission, every bracket end, every host view, and every 100 ms: the log also
  carries every protection A applies, and a replica a whole ring behind remaps its whole window.
- In split mode, A maps module data pages (`.rodata`, `.data`, `.bss`), the guest allocator arena with the VideoOut
  labels, and HLE data from the backing (`SplitBackingLayout`, see `split-shared-memory.md`). Code, stacks, TLS and the
  HLE libc heap stay private to A. A B access to private memory fails, and the first 16 are reported with the address
  (`[GPU-SPLIT][WARN] GPU read of guest 0x... failed: not in the shared backing`). In A, `SplitPrivateAccess` names any
  private range the GPU path reads.

### The application block (`SplitSharedState`)

- **Protection acknowledgement** (offset 0, a `SharedCounter`): A raises it to a `ProtectRequest`'s sequence once that
  request and every one before it is applied; B waits on it. (The first contract had a `ProtectAck` ring record; a
  shared counter means B's waits never depend on A's ring writers, which may be blocked on a full ring.)
- **GPU-interest summary** (offset 4096, 64 MiB of address space, touched only where watches are): one bit per 4 KiB
  page below 2 TiB (`TrackerLayout.SpaceBytes`), set while the page carries a `PageGuard` watch in B (`IPageWatchObserver`, under the guard's block
  lock; 16 words per 4 MiB block). B sets a bit before the watch's protection is requested, with a full barrier; A
  filters managed writes with it, so a write next to a watched page (command buffers sit beside the images they draw
  to) does not block. `SHARPEMU_SPLIT_STATS=1` adds `ManagedWriteInterest` (writes that hit a set bit),
  `ManagedWriteCall` (the blocking `CpuWrite` calls, with their average time) and `ProtectWait` (confirmation waits,
  average time) to the `[SPLIT-X]` line.
- **Host compile stall** (offset 256, four 64-bit words: sequence, waits in progress, joined start, last end). B's
  `HostCompileStall.Shared` (its `Publisher`) writes the state of its compile waits here on every `Begin` and scope
  end; A's `HostCompileStall.Shared` (its `Remote`) counts them as its own while it holds a long guest sleep (usleep,
  nanosleep, `sceKernelSleep` of 100 ms or more), polling every 4 ms while it holds one. No message crosses per compile.
  One writer (B, under its stall's lock): the sequence is odd while it writes and A retries a read that saw it change.
  The held and released `[KERNEL][INFO][COMPILE_HOLD]` lines and `HostCompileStall.Shared.IsHolding` are A's, so the
  launcher's banner follows A's log unchanged. `SHARPEMU_HOLD_SLEEPS_DURING_COMPILES=0` (inherited by B) turns both
  halves off.
- **GPU progress** (offset 384, four 64-bit words: last work, compiles running, compiling since, sampled at; protocol 23). A's
  stall watchdog must not end a guest that waits for a frame B is still working on. B's command stream and worker count
  what they finish (`GuestGpuProgress`: slices that walked packets, draws, dispatches, writes, copies, labels; compiles
  the game waits for count while they run), and a thread of B's dates and publishes it every 250 ms, so no thread that
  does the work writes here. Waiting is never progress: not the retries and commits of a blocked stream, nor a B thread
  that waits for another. The dates are Stopwatch timestamps, one clock for both processes. Compiles count up
  to the time of the sample, so a B that is stopped leaves its last state and A's watchdog ends the run a period later,
  and at most 5 minutes after the last thing that finished, so a compile that hangs does not keep it alive either. Before it does, the call `Query(StallReport)`
  has B write what its stream, worker, compiles and queues are doing; A gives up on an answer after 3 seconds.
- **AGC display buffers** (offset 512, `AgcBufferStateTable`, 1072 bytes; protocol 17): a sequence word, the last
  release order a recorded flip took, then four port slots (the video-out handle, then per display buffer the smallest
  release order of a pending recorded flip the stream released and the smallest id of a pending unrecorded or
  unreserved flip, zero for none). That answers `IsAgcBufferSafe(handle, index, before, order)` for any thresholds
  exactly as A's flip requests do. One writer (A, under its video-out lock, on every change of a pending flip's state,
  before the call that changed it returns); B's reads retry while the sequence is odd or changed. A port slot is freed
  when the port closes; a zeroed slot holds nothing (every buffer safe, as for a port that does not exist).

## Teardown and failure

- B exits when A exits (parent watch). A's `Shutdown` record on a clean session end exits it with code 0.
- When B dies, the transport fails every pending and later call promptly; `SplitGpuSession` detaches its proxies (the
  memory manager stops waiting for a GPU worker), gives every span its plain guest protection back (B's watches would
  otherwise turn guest stores into faults nothing resolves), and stops the guest through the same shutdown as a closed
  window, but with exit code 4, after `[GPU-SPLIT][ERROR] The GPU process exited unexpectedly. The guest is stopped.`
  When the player closed the window first, B's end is part of that and the exit code stays 0.
- Every wait has a timeout and checks the peer state: ring writes 10 min (reported after 30 s), frame boundary,
  brackets, span changes and reverse calls 10 min (B's own waits inside them 9 min, so B answers first), faults and
  managed writes 60 s, protection waits 30 s. A park nobody ends lets B's worker go after 11 min.
- B's ring thread hands `RequestClose` (which joins the GPU worker) to a thread of its own.
- B's console is A's console (inherited); B tees it into `SHARPEMU_GPU_HOST_LOG`, which the CLI sets to
  `<log>.gpuhost.log` when it runs with `--log-file`.

## Watch protections wait once

A watch change (`AddWatch`, `AddWatchMask` and their removals) sends every protection it needs and waits for A's
acknowledgement once, after the page guard released its block locks (`IProtectionBatchSpace`; the shared counter is
cumulative, so the last request's number covers the rest). A change that found its pages already watched by another
thread, whose protection that thread has not confirmed yet, waits for that thread's number too. Protections made
outside a watch change (ledger changes, `TryProtect`) still wait where they are made. `SHARPEMU_SPLIT_BATCH_PROTECT=0`
waits at each protection, as before.

## Not carried yet

- Host movies (`MoviePresentationServices`: frames A's decoder hands the presenter) do not reach B's presenter.
- `TraceGpuFlip` (diagnostics) does nothing in B.
- Private guest memory (above).
- Fast paths: `CanPresentFlip`/`NextFlipPresentTimestamp` cost a round trip per presenter pass (mirror the pacing state); managed
  writes under a watch are a call each.
- Known windows, not closed yet: managed writes made inside a bracket reach B as records and may be handled after the
  worker resumes; the shutdown no longer orders B's watch teardown before A releases its page guard (A's guard holds no
  watches, and A acknowledges late requests without applying them).
