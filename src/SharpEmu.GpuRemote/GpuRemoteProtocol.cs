// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.GpuRemote;

/// <summary>Versioning of everything both processes must agree on: region layout and messages.</summary>
public static class GpuRemoteProtocol
{
    /// <summary>Bumped on any change to the region layout or a message format.</summary>
    /// <remarks>2: the B → A call table, the application block and the split's messages (GpuSplitMessages.cs).
    /// 3: <see cref="GpuRemoteMessage.TessellationRings"/>.
    /// 4: frame-boundary messages. 5: input-change and display reservations.
    /// 6: pending-writeback pages. 7: combined frame, input and writeback layout.
    /// 8: <see cref="GpuRemoteSyncOpcode.ResidencyRange"/>.
    /// 9: <see cref="GpuSplitGamepadOutput.HapticRumble"/> and <see cref="GamepadOutputMessage.DurationMs"/>.
    /// 10: overlay layers (<see cref="GpuRemoteMessage.OverlayLayer"/>, <see cref="GpuRemoteMessage.OverlaySurface"/>)
    /// and typed text (<see cref="GpuSplitControl.TextInput"/>, <see cref="GpuSplitNotice.TypedText"/>).
    /// 11: the pad orientation in <see cref="GamepadStateWire"/>, <see cref="GpuSplitGamepadOutput.ResetOrientation"/>
    /// and <see cref="GpuSplitGamepadOutput.TiltCorrection"/>.
    /// 12: <see cref="GpuSplitNotice.DisplayRefreshRate"/>, <see cref="SplitStartMessage.ConsoleFlags"/>,
    /// <see cref="GpuRemoteSyncOpcode.PssrCapture"/> and the host compile-stall state in the application block.
    /// 13: <see cref="GpuRemoteReverseOpcode.AllocateFlipId"/> and <see cref="ReserveFlipRequest.AllocatedId"/>
    /// (the Metal host's posted flip captures).
    /// 14: <see cref="GpuRemoteMessage.SubmitCommandBytes"/> and <see cref="SubmitCommandStreamMessage.CopiedBytes"/>
    /// (a graphics submission's root buffer as it was at submit).
    /// 15: <see cref="SplitStartMessage.ArenaAddress"/> (the guest allocator arena moves when its address is taken).
    /// 16: <see cref="ShaderHeaderMessage"/> and <see cref="FusedProgramMessage"/> carry the descriptor snapshots the
    /// guest process captured at registration, so the GPU process never reads a descriptor the guest has reused.
    /// 17: native AGC flips: <see cref="GpuRemoteReverseOpcode.FindAgcFlip"/>, <see cref="GpuRemoteReverseOpcode.ReleaseAgcFlip"/>
    /// and the display buffers' holds in the application block (read by the GPU process's display waits).
    /// 18: <see cref="VideoOptionsWire.FpsLimit"/> (the frame limit reaches the GPU process's copy of the options).
    /// 19: <see cref="GpuSplitNotice.GuestClockHeld"/> and <see cref="GpuSplitNotice.GuestClockReleased"/> (the GPU process's
    /// guest clock holds stand the guest process's clock still).
    /// 20: the system UI (pause menu, screenshots): <see cref="GpuRemoteMessage.SystemUiRequest"/>,
    /// <see cref="GpuRemoteMessage.PausedFrame"/>, <see cref="GpuRemoteMessage.CapturedFrame"/>,
    /// <see cref="GpuRemoteMessage.SystemMenuPointer"/>, the notices <see cref="GpuSplitNotice.ToggleSystemMenu"/> to
    /// <see cref="GpuSplitNotice.HostDisplayScale"/>, and <see cref="OverlayLayerMessage.Order"/> /
    /// <see cref="OverlayLayerMessage.HorizontalOffset"/> with layers keyed by their stable id.
    /// 21: immersive keyboard and mouse and controller settings (upstream #1244): <see cref="GpuRemoteMessage.MouseMotion"/>,
    /// <see cref="GpuRemoteMessage.InputSettings"/>, <see cref="GpuSplitControl.MouseCapture"/>,
    /// <see cref="GpuSplitNotice.ActiveController"/> and <see cref="GamepadStateWire.InputProfile"/>.
    /// 22: the guest address space both processes track is 2 TiB (<c>TrackerLayout.SpaceBytes</c>): the application
    /// block's page bitmaps double and the GPU process's replica covers guest [0, 0x200_0000_0000).
    /// 23: the GPU process's progress in the application block (read by the guest process's stall watchdog) and
    /// <see cref="GpuSplitQuery.StallReport"/>.
    /// 24: <see cref="CpuWriteRequest.Origin"/> and <see cref="CpuWriteRequest.ThreadId"/> (who writes), and
    /// <see cref="HandledResponse.Again"/> (a managed write that must be announced again before it lands).
    /// 25: <see cref="SplitStartMessage.UpscalingQuality"/> and the upscaling plan after it (PS5-mode upscaling: the GPU
    /// process scales to the plan's output, and captures without a Pro console).
    /// 26: <see cref="SubmitCommandStreamMessage.RegionVersion"/> and <see cref="GpuRemoteReverseOpcode.MayGpuWriteSince"/>
    /// (B answers reads no shader store can reach from A's protections).
    /// 27: <see cref="GpuRemoteMessage.CreatedShader"/> (the GPU process's shader precompile hears of the programs the
    /// guest creates).
    /// 28: <see cref="GpuRemoteSyncOpcode.SpanUnregisterList"/> (several unmapped ranges in one call).</remarks>
    public const uint Version = 28;

}

/// <summary>Record types on the two rings. 0 is never used; <see cref="SpscRing.PaddingType"/> is reserved.</summary>
public enum GpuRemoteMessage : uint
{
    /// <summary>A → B, the first record A writes: <see cref="HelloMessage"/>.</summary>
    Hello = 1,

    /// <summary>B → A, the answer to <see cref="Hello"/>: <see cref="HelloMessage"/> describing B.</summary>
    HelloAck = 2,

    /// <summary>A → B: <see cref="PingMessage"/>, answered with <see cref="Pong"/>.</summary>
    Ping = 3,

    /// <summary>B → A: the <see cref="PingMessage"/> of a <see cref="Ping"/>, echoed.</summary>
    Pong = 4,

    /// <summary>A → B: exit cleanly. No payload.</summary>
    Shutdown = 5,

    /// <summary>A → B: any payload, consumed and dropped (throughput measurement).</summary>
    Sink = 6,

    /// <summary>A → B: <see cref="BurstMessage"/>, asking B to write that many <see cref="BurstItem"/> records back.</summary>
    Burst = 7,

    /// <summary>B → A: one record of a <see cref="Burst"/>.</summary>
    BurstItem = 8,

    // The two-process split (docs/macos/split-protocol.md); payloads in GpuSplitMessages.cs.

    /// <summary>A → B, the first split record: <see cref="SplitStartMessage"/>, then the guest memory service name (UTF-8).</summary>
    SplitStart = 9,

    /// <summary>B → A, the answer to <see cref="SplitStart"/>: <see cref="SplitReadyMessage"/>, then an error text (UTF-8) if it failed.</summary>
    SplitReady = 10,

    /// <summary>A → B: <see cref="SubmitCommandStreamMessage"/>.</summary>
    SubmitCommandStream = 11,

    /// <summary>A → B: <see cref="FlipRequestMessage"/>, a video-out export flip.</summary>
    FlipRequest = 12,

    /// <summary>A → B: <see cref="CpuWriteMessage"/>, a managed write that has landed (or may have).</summary>
    CpuWrite = 13,

    /// <summary>A → B: <see cref="ShaderHeaderMessage"/>, one entry of the shader-header table.</summary>
    ShaderHeader = 14,

    /// <summary>A → B: <see cref="ControlMessage"/>, a one-way backend call.</summary>
    Control = 15,

    /// <summary>A → B: <see cref="HostFrameMessage"/>, then one piece of a CPU-produced BGRA frame.</summary>
    HostFrame = 16,

    /// <summary>A → B: <see cref="GamepadOutputMessage"/> (rumble, triggers, lightbar).</summary>
    GamepadOutput = 17,

    /// <summary>A → B: <see cref="VideoOptionsWire"/>, the presenter's window options.</summary>
    VideoOptions = 18,

    /// <summary>B → A: <see cref="ProtectRequestMessage"/>, a page protection for A to apply.</summary>
    ProtectRequest = 19,

    /// <summary>B → A: <see cref="InterruptMessage"/>, a GPU end-of-pipe interrupt.</summary>
    Interrupt = 20,

    /// <summary>B → A: <see cref="FlipEventMessage"/>, a step of a flip's life.</summary>
    FlipEvent = 21,

    /// <summary>B → A: <see cref="VideoOutNoticeMessage"/>, then a text (UTF-8) for the kinds that carry one.</summary>
    VideoOutNotice = 22,

    /// <summary>B → A: <see cref="InputMessage"/>, the window's keyboard and gamepad state.</summary>
    Input = 23,

    /// <summary>A → B: <see cref="FusedProgramMessage"/>, one change of the fused-program registry.</summary>
    FusedProgram = 24,

    /// <summary>A → B: <see cref="TessellationRingsMessage"/>, the guest driver's tessellation memory.</summary>
    TessellationRings = 25,

    /// <summary>A → B: <see cref="FrameBoundaryMessage"/>, the ordering half of a split <c>SubmitDone</c>.</summary>
    FrameBoundary = 26,

    /// <summary>A → B: <see cref="OverlayLayerMessage"/>, then one piece of an overlay layer's BGRA pixels (none when hidden).</summary>
    OverlayLayer = 27,

    /// <summary>B → A: <see cref="OverlaySurfaceMessage"/>, the drawable size the overlay layers are painted for.</summary>
    OverlaySurface = 28,

    /// <summary>
    /// A → B: <see cref="SubmitCommandBytesMessage"/>, then one piece of a submission's root buffer as the guest
    /// submitted it. The pieces go back to back, right before the <see cref="SubmitCommandStream"/> they belong to.
    /// </summary>
    SubmitCommandBytes = 29,

    // Protocol 20: the system UI (pause menu, screenshots). Kept together; later additions go after them.

    /// <summary>A → B: <see cref="SystemUiRequestMessage"/> (a frame capture, its cancel, the paused frame's end,
    /// fullscreen and the performance overlay, which live with B's window).</summary>
    SystemUiRequest = 30,

    /// <summary>A → B: <see cref="FramePieceMessage"/>, then one piece of the paused frame B shows while the menu is
    /// open. The pieces go back to back.</summary>
    PausedFrame = 31,

    /// <summary>B → A: <see cref="FramePieceMessage"/>, then one piece of a captured frame (no bytes: the capture
    /// failed). The pieces go back to back.</summary>
    CapturedFrame = 32,

    /// <summary>B → A: <see cref="SystemMenuPointerMessage"/>, a pointer event in B's window while the menu is open.</summary>
    SystemMenuPointer = 33,

    // Protocol 21: immersive keyboard and mouse, controller settings.

    /// <summary>B → A: <see cref="MouseMotionMessage"/>, relative mouse motion while B's window holds the cursor.</summary>
    MouseMotion = 34,

    /// <summary>A → B: <see cref="InputSettingsMessage"/>, then the JSON: a settings change made in A's in-game menu
    /// when no launcher channel carries it (a CLI launch).</summary>
    InputSettings = 35,

    /// <summary>A → B: <see cref="CreatedShaderMessage"/>, then the program's AGC header as sceAgcCreateShader found it
    /// (before it is relocated). B reads the code from guest memory.</summary>
    CreatedShader = 36,
}

/// <summary>Opcodes of the A → B synchronous call table.</summary>
public enum GpuRemoteSyncOpcode : uint
{
    /// <summary>Echoes the request back as the response, status 0.</summary>
    Ping = 1,

    /// <summary><see cref="BarrierRequest"/> → <see cref="IdleOutcomeResponse"/>: the frame boundary.</summary>
    SubmitDone = 2,

    /// <summary><see cref="BracketBeginRequest"/> → <see cref="BracketResponse"/>: park B's GPU worker.</summary>
    BracketBegin = 3,

    /// <summary><see cref="BracketEndRequest"/> → nothing: sync the replica and let the worker go.</summary>
    BracketEnd = 4,

    /// <summary><see cref="FaultRequest"/> → <see cref="HandledResponse"/>: from A's write-fault handler.</summary>
    Fault = 5,

    /// <summary><see cref="CpuWriteRequest"/> → <see cref="HandledResponse"/>: a managed write before it lands.</summary>
    CpuWrite = 6,

    /// <summary><see cref="SpanRequest"/> → nothing: a GPU-memory span registered in A.</summary>
    SpanRegister = 7,

    /// <summary><see cref="SpanRequest"/> → <see cref="HandledResponse"/>: a guest protection change of a span.</summary>
    SpanProtect = 8,

    /// <summary><see cref="SpanRequest"/> → nothing: a span unregistered in A.</summary>
    SpanUnregister = 9,

    /// <summary><see cref="QueryRequest"/> → <see cref="QueryResponse"/>.</summary>
    Query = 10,

    /// <summary><see cref="FrameBoundaryWaitRequest"/> → <see cref="IdleOutcomeResponse"/>: the waiting half of a split <c>SubmitDone</c>.</summary>
    WaitFrameBoundary = 11,

    /// <summary><see cref="ResidencyRangeRequest"/> → nothing: a PRT aperture or the AMM area changed in A.</summary>
    ResidencyRange = 12,

    /// <summary>A PSSR capture request or question of the guest's (<see cref="PssrCaptureRequest"/> → <see cref="ValueResponse"/>).</summary>
    PssrCapture = 13,

    /// <summary><see cref="SpanListRequest"/> and its ranges → nothing: several spans unregistered in A at once.</summary>
    SpanUnregisterList = 14,
}

/// <summary>Opcodes of the B → A synchronous call table: what B's GPU code asks of A's video-out state.</summary>
public enum GpuRemoteReverseOpcode : uint
{
    /// <summary><see cref="ReserveFlipRequest"/> → <see cref="ReserveFlipResponse"/>.</summary>
    TryReserveFlip = 1,

    /// <summary><see cref="FlipSlotRequest"/> → <see cref="ValueResponse"/> (0 or 1).</summary>
    IsFlipDone = 2,

    /// <summary><see cref="FlipTimingRequest"/> → <see cref="ValueResponse"/> (0 or 1).</summary>
    CanPresentFlip = 3,

    /// <summary><see cref="FlipTimingRequest"/> → <see cref="ValueResponse"/> (a timestamp).</summary>
    NextFlipPresentTimestamp = 4,

    /// <summary><see cref="FlipSlotRequest"/> → <see cref="DisplayBufferResponse"/>.</summary>
    TryGetDisplayBuffer = 5,

    /// <summary><see cref="FlipIdRequest"/> → <see cref="ValueResponse"/>.</summary>
    GetFlipEventCount = 6,

    /// <summary><see cref="ReleaseNoBufferRequest"/> → <see cref="ValueResponse"/> (0 or 1).</summary>
    ReleaseNoBufferFlip = 7,

    /// <summary><see cref="QueryRequest"/> (a <see cref="GpuSplitText"/>) → that text (UTF-8).</summary>
    QueryString = 8,

    /// <summary><see cref="FlipEventMessage"/> → nothing: a step of a flip, applied before the call returns.</summary>
    FlipEvent = 9,

    /// <summary><see cref="FlipIdRequest"/> → <see cref="ValueResponse"/> (0 or 1).</summary>
    IsFlipPresentationPending = 10,

    /// <summary>Nothing → <see cref="ValueResponse"/> (0 or 1): whether the guest flips HDR now.</summary>
    IsHdrOutputRequested = 11,

    /// <summary><see cref="InterruptMessage"/> → nothing: an end-of-pipe interrupt, delivered before the call returns.</summary>
    TriggerInterrupt = 12,

    /// <summary>
    /// <see cref="FlipSlotRequest"/> → <see cref="ValueResponse"/> (a flip id, never zero; zero is a refusal): the id
    /// of a GPU flip the command stream parsed, before its capture reserves it (<see cref="ReserveFlipRequest.AllocatedId"/>).
    /// A counts the buffer as flipped from this call on.
    /// </summary>
    AllocateFlipId = 13,

    /// <summary>
    /// <see cref="FindAgcFlipRequest"/> → <see cref="ValueResponse"/> (a flip id, zero for none): the recorded
    /// end-of-pipe flip (<c>sceAgcDcbSetFlip</c>) a native release-memory packet names.
    /// </summary>
    FindAgcFlip = 14,

    /// <summary>
    /// <see cref="FlipIdRequest"/> → <see cref="ReleaseAgcFlipResponse"/>: the command stream released that recorded
    /// flip at its position; A gives it the next release order (published in the application block) before answering.
    /// </summary>
    ReleaseAgcFlip = 15,

    /// <summary>
    /// <see cref="GpuWriteReachRequest"/> → <see cref="ValueResponse"/> (1 = a shader store may have reached the range
    /// since the version, 0 = A's protections kept every store out all along, 2 = A's mapping table was busy):
    /// KernelMemoryCompatExports.GpuWriteReachSince.
    /// </summary>
    MayGpuWriteSince = 16,
}

/// <summary>Handshake record, sent each way.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct HelloMessage
{
    public uint ProtocolVersion;
    public int ProcessId;

    /// <summary>The sender's <see cref="System.Runtime.InteropServices.Architecture"/>.</summary>
    public uint Architecture;

    /// <summary>1 when the sender runs under Rosetta, 0 when native, -1 unknown.</summary>
    public int Translated;
}

[StructLayout(LayoutKind.Sequential)]
public struct PingMessage
{
    public ulong Sequence;
    public long Timestamp;
}

[StructLayout(LayoutKind.Sequential)]
public struct BurstMessage
{
    public int Count;
    public int PayloadLength;
}

/// <summary>What one side learned about the other in the handshake.</summary>
public readonly record struct GpuPeerInfo(int ProcessId, uint ProtocolVersion, Architecture Architecture, int Translated)
{
    internal static GpuPeerInfo From(in HelloMessage hello) =>
        new(hello.ProcessId, hello.ProtocolVersion, (Architecture)hello.Architecture, hello.Translated);

    /// <summary>This process, as it describes itself in the handshake.</summary>
    public static GpuPeerInfo ThisProcess => From(DescribeThisProcess());

    internal static HelloMessage DescribeThisProcess() => new()
    {
        ProtocolVersion = GpuRemoteProtocol.Version,
        ProcessId = Environment.ProcessId,
        Architecture = (uint)RuntimeInformation.ProcessArchitecture,
        Translated = RemoteNative.ProcessTranslated(),
    };

    public override string ToString() =>
        $"pid {ProcessId}, {Architecture}{(Translated switch { 1 => " (Rosetta)", 0 => " (native)", _ => string.Empty })}, protocol {ProtocolVersion}";
}
