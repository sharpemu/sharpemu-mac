// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;

namespace SharpEmu.GpuRemote;

// The two-process split's records and call payloads (docs/macos/split-protocol.md). Every one
// is a blittable struct of explicitly sized fields, padded by hand to 8 bytes, so x86-64 under
// Rosetta and native arm64 agree on every offset. The emulator-side types they carry (video
// options, gamepad state, display buffers) are converted at the edges, in SharpEmu.GpuSplit:
// this assembly references nothing of SharpEmu.

/// <summary>The one-way backend calls of <see cref="GpuRemoteMessage.Control"/>.</summary>
public enum GpuSplitControl : uint
{
    /// <summary>Width and height: <c>IGuestGpuBackend.EnsureStarted</c>.</summary>
    EnsureStarted = 1,
    HideSplashScreen = 2,
    RequestClose = 3,
    CountShaderCompilation = 4,

    /// <summary>Width 1 while a system dialog in A takes typed text, 0 when it stops (<c>SystemDialogInput.WantsText</c>).</summary>
    TextInput = 5,

    /// <summary>
    /// Protocol 21. Width 1 while A's game side wants the mouse held (immersive mouse on, no system menu or dialog taking
    /// input), 0 when it stops; at the start and on every change. Any other width is refused. B holds the cursor while
    /// this is on and its window has focus.
    /// </summary>
    MouseCapture = 6,
}

/// <summary>The steps of a flip that B reports to A's video-out state (<see cref="GpuRemoteMessage.FlipEvent"/>).</summary>
public enum GpuSplitFlipEvent : uint
{
    /// <summary><c>VideoOutBackendServices.CompleteFlipOnGpu</c>.</summary>
    CompleteOnGpu = 1,

    /// <summary><c>MarkFlipPresented</c>.</summary>
    Presented = 2,

    /// <summary><c>DiscardFlip</c>.</summary>
    Discarded = 3,

    /// <summary><c>CancelFlip</c>.</summary>
    Cancelled = 4,

    /// <summary>B refused a <see cref="GpuRemoteMessage.FlipRequest"/>; A marks it presented, as a refused flip is in one process.</summary>
    Refused = 5,

    /// <summary><c>CompleteFlip</c>.</summary>
    Completed = 6,

    /// <summary><c>NoteFlipRecorded</c> (SHARPEMU_FLIP_AHEAD).</summary>
    Recorded = 7,
}

/// <summary>The kinds of <see cref="GpuRemoteMessage.VideoOutNotice"/>.</summary>
public enum GpuSplitNotice : uint
{
    CancelOutstandingFlips = 1,
    PresentationWindowClosed = 2,
    ReportPresentedFrame = 3,

    /// <summary>The text is the GPU's name, for the window title (<c>SetSelectedGpuName</c>).</summary>
    SelectedGpuName = 4,

    /// <summary>The text is what the user typed into the window (<c>SystemDialogInput.OnText</c>).</summary>
    TypedText = 5,

    /// <summary>
    /// The text is the highest refresh rate in hertz (decimal) of the screen the window is on, at the start and on
    /// every change (<c>HostVideoHost.PublishDisplayRefreshRate</c>).
    /// </summary>
    DisplayRefreshRate = 6,

    /// <summary>
    /// The GPU process's guest clock hold began (a compile wait, the frame pacer; <c>GuestClockHold.Forward</c>): the guest
    /// process holds its clock until <see cref="GuestClockReleased"/>. Sent at each outer pause, in order (protocol 19).
    /// </summary>
    GuestClockHeld = 7,

    /// <summary>The GPU process's guest clock hold ended (protocol 19).</summary>
    GuestClockReleased = 8,

    // Protocol 20: the system UI. B's window routes its keys and state to the menu, which runs in A.

    /// <summary>The system menu key (<c>SystemUiKeys.MenuKeyName</c>) went down in B's window.</summary>
    ToggleSystemMenu = 9,

    /// <summary>The screenshot key went down in B's window.</summary>
    TakeScreenshot = 10,

    /// <summary>B's window entered (text "1") or left ("0") fullscreen; sent at the start and on every change.</summary>
    FullscreenState = 11,

    /// <summary>B's performance overlay was turned on ("1") or off ("0"); at the start and on every change.</summary>
    PerformanceOverlayState = 12,

    /// <summary>The backing scale of B's window's screen (invariant decimal); at the start and on every change.</summary>
    HostDisplayScale = 13,

    /// <summary>
    /// Protocol 21. The controller B reads (<c>LiveInputSettings.Controller</c>): <c>guid\tname</c>, empty for none; at
    /// the start and on every change. A's in-game menu shows that controller's dead-zone controls.
    /// </summary>
    ActiveController = 14,
}

/// <summary>Kinds of <see cref="SystemUiRequestMessage"/> (protocol 20).</summary>
public enum GpuSplitSystemUiRequest : uint
{
    /// <summary>Capture the next presented frame; <see cref="SystemUiRequestMessage.Serial"/> names the request.</summary>
    CaptureFrame = 1,

    /// <summary>No capture is wanted any more.</summary>
    CancelCapture = 2,

    /// <summary>The menu closed: present the guest's frames again.</summary>
    ClearPausedFrame = 3,

    ToggleFullscreen = 4,

    TogglePerformanceOverlay = 5,
}

/// <summary>Bits of <see cref="SplitStartMessage.ConsoleFlags"/>.</summary>
[Flags]
public enum GpuSplitConsoleFlags : uint
{
    None = 0,

    /// <summary>The emulated console is a PS5 Pro (<c>ConsoleHardware.IsPro</c>).</summary>
    Pro = 1,
}

/// <summary>The kinds of <see cref="GpuRemoteSyncOpcode.PssrCapture"/>.</summary>
public enum GpuSplitPssrCapture : uint
{
    /// <summary><c>scePsmlMfsrRequestCapture</c>: the answer is the export's result (0 or an error code).</summary>
    Request = 1,

    /// <summary><c>scePsmlMfsrIsCaptureInProgress</c>: the answer is 1 while a capture for the context is pending.</summary>
    InProgress = 2,
}

/// <summary>What a <see cref="GpuRemoteSyncOpcode.Query"/> asks.</summary>
public enum GpuSplitQuery : uint
{
    /// <summary>A = draws, B = pipelines, C = shader compilations, D = draw milliseconds.</summary>
    PerfCounters = 1,

    /// <summary>A = 1 when the presenter can drive HDR output.</summary>
    HdrOutputSupport = 2,

    /// <summary>A = 1 when the device builds mesh pipelines.</summary>
    MeshPipelines = 3,

    /// <summary>B writes what its command stream, worker and compiles are doing to the log; A = 1 when it did.</summary>
    StallReport = 4,

    /// <summary>A = 1 while the backend holds the guest at its splash screen (IGuestGpuBackend.HoldsAtSplashScreen).</summary>
    SplashHold = 5,
}

/// <summary>The texts B asks A for (<see cref="GpuRemoteReverseOpcode.QueryString"/>).</summary>
public enum GpuSplitText : uint
{
    ApplicationTitleId = 1,
    WindowTitle = 2,
}

/// <summary>Kinds of <see cref="GpuRemoteSyncOpcode.BracketBegin"/>.</summary>
public enum GpuSplitBracket : uint
{
    /// <summary>A guest mapping change: the worker parks at its next safe point (<c>IGpuQueueRelay.TryRunAfterPendingWork</c>).</summary>
    MappingChange = 1,

    /// <summary>An ordered change behind every accepted command stream (<c>RunAfterPendingCommandStreams</c>).</summary>
    AfterPendingCommandStreams = 2,
}

/// <summary>The kinds of <see cref="GpuRemoteMessage.GamepadOutput"/>.</summary>
public enum GpuSplitGamepadOutput : uint
{
    Rumble = 1,
    TriggerRumble = 2,
    AdaptiveTriggers = 3,
    Lightbar = 4,
    ResetLightbar = 5,
    HapticRumble = 6,

    /// <summary>scePadResetOrientation: the GPU process restarts the orientation it accumulates.</summary>
    ResetOrientation = 7,

    /// <summary>scePadSetTiltCorrectionState: A is 1 for on, 0 for off.</summary>
    TiltCorrection = 8,
}

/// <summary>Status codes of the split's synchronous calls (0 is success).</summary>
public static class GpuSplitStatus
{
    public const int Ok = 0;
    public const int UnknownOpcode = -1;
    public const int Malformed = -2;
    public const int NotReady = -3;
    public const int Failed = -4;
}

/// <summary><c>HostVideoOptions</c> as plain integers (enums by value, booleans 0/1).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct VideoOptionsWire
{
    public int WindowMode;
    public int ScalingMode;
    public int Width;
    public int Height;
    public int DisplayIndex;
    public int RefreshRate;
    public int VSync;
    public int HdrMode;
    public int DisplayResolution;
    public int OverlayEnabled;
    public int OverlayCorner;
    public int OverlayMode;

    /// <summary>The frame limit (<c>--fps-limit</c>, 0 none; protocol 18).</summary>
    public int FpsLimit;
    public int Reserved;
}

[StructLayout(LayoutKind.Sequential)]
public struct SplitStartMessage
{
    /// <summary>A's view log at the time of the start; B's replica starts at least there.</summary>
    public ulong ViewLogSequence;
    public VideoOptionsWire Video;

    /// <summary>1 when <see cref="Video"/> holds options the CLI configured.</summary>
    public uint HasVideoOptions;

    /// <summary>Bytes of the guest memory service name that follow.</summary>
    public uint ServiceNameLength;

    /// <summary>Bytes of the title id that follow the service name (fixed before guest code runs).</summary>
    public uint TitleIdLength;

    /// <summary>A's <c>IsHdrOutputRequested</c> at the start; flips keep B's copy current.</summary>
    public uint HdrRequested;

    /// <summary><see cref="GpuSplitConsoleFlags"/>: the console model, fixed before guest code runs.</summary>
    public uint ConsoleFlags;

    /// <summary>
    /// PS5-mode upscaling, chosen before the start (protocol 25): 0 off, else <c>SuperResolutionQuality</c> + 1.
    /// </summary>
    public uint UpscalingQuality;

    /// <summary>
    /// The guest address of the guest allocator arena's view of the backing, which B replicates;
    /// 0 when the arena is not a view of it (IGuestMemorySharing.SharedArenaAddress).
    /// </summary>
    public ulong ArenaAddress;

    /// <summary>The game's <c>SuperResolutionPlan</c>, made when its image was loaded; all 0 without one (protocol 25).</summary>
    public uint PlanRenderWidth;
    public uint PlanRenderHeight;
    public uint PlanOutputWidth;
    public uint PlanOutputHeight;
}

[StructLayout(LayoutKind.Sequential)]
public struct SplitReadyMessage
{
    /// <summary><see cref="GpuSplitStatus"/>.</summary>
    public int Status;

    /// <summary>Bytes of the error text that follow.</summary>
    public int ErrorLength;

    /// <summary>B's replica base (guest address + this = B's address).</summary>
    public ulong ReplicaBase;
}

[StructLayout(LayoutKind.Sequential)]
public struct SubmitCommandStreamMessage
{
    public uint Queue;
    public uint DwordCount;
    public ulong Address;
    public ulong SubmissionId;

    /// <summary>B syncs its replica this far before it takes the stream.</summary>
    public ulong ViewLogSequence;

    /// <summary>
    /// Bytes of the root buffer that crossed in <see cref="GpuRemoteMessage.SubmitCommandBytes"/> records right before
    /// this one: the whole buffer, or zero when no copy was sent (B then walks guest memory).
    /// </summary>
    public uint CopiedBytes;

    /// <summary>
    /// The low 32 bits of A's monotonic clock in nanoseconds when it wrote the record, only with
    /// <c>SHARPEMU_TRANSPORT_STATS=1</c> (zero otherwise): B's ring latency (<see cref="TransportStats"/>).
    /// </summary>
    public uint SentClockLow;

    /// <summary>A's guest mapping-table version when the guest submitted (CommandSubmission.RegionVersion).</summary>
    public long RegionVersion;
}

/// <summary>One piece of a submission's root buffer, copied at submit; the piece's bytes follow.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct SubmitCommandBytesMessage
{
    public ulong SubmissionId;

    /// <summary>Bytes of the whole buffer.</summary>
    public uint TotalBytes;

    /// <summary>Where this record's piece goes in the buffer.</summary>
    public uint Offset;
}

[StructLayout(LayoutKind.Sequential)]
public struct FlipRequestMessage
{
    public int VideoOutHandle;
    public int DisplayBufferIndex;
    public ulong Address;
    public uint Width;
    public uint Height;
    public uint PitchInPixel;

    /// <summary>A's <c>IsHdrOutputRequested</c> as the flip was reserved.</summary>
    public uint HdrRequested;
    public ulong FlipRequestId;
}

[StructLayout(LayoutKind.Sequential)]
public struct CpuWriteMessage
{
    public ulong Address;
    public ulong Size;
}

/// <summary>
/// One registration of the shader-header table with the descriptor snapshot the guest process captured while
/// sceAgcCreateShader ran (the guest may reuse the descriptor's memory afterwards). Followed by
/// <see cref="HeaderLength"/> header bytes, <see cref="SemanticsLength"/> input-semantic dwords and
/// <see cref="DirectOffsetsLength"/> direct-resource offsets (u16), back to back.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct ShaderHeaderMessage
{
    public ulong CodeAddress;
    public ulong HeaderAddress;
    public uint CodeSizeBytes;
    public uint ScratchDwords;
    public uint InputSemanticsCount;
    public uint DirectResourceCount;
    /// <summary><see cref="ShaderHeaderFlags"/>.</summary>
    public uint Flags;
    public uint HeaderLength;
    public uint SemanticsLength;
    public uint DirectOffsetsLength;
}

[Flags]
public enum ShaderHeaderFlags : uint
{
    None = 0,
    HasUserData = 1 << 0,
    UserDataReadable = 1 << 1,
    /// <summary>The direct-resource offset table was read (it may be empty); clear: unreadable or absent.</summary>
    HasDirectOffsets = 1 << 2,
}

/// <summary>
/// One program the guest gave sceAgcCreateShader (<see cref="GpuRemoteMessage.CreatedShader"/>), followed by its AGC header
/// (the rest of the record). <see cref="Thread"/> tells the guest's threads apart: a geometry program followed by a pixel
/// program on one thread is a pair.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct CreatedShaderMessage
{
    public ulong CodeAddress;
    public ulong HeaderAddress;
    public int Thread;
    public uint HeaderLength;
}

/// <summary>What sceAgcDriverSetTFRing and sceAgcDriverSetHsOffchipParam set (TessellationRings).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct TessellationRingsMessage
{
    public ulong FactorRing;
    public ulong OffchipBuffer;
    public uint FactorRingSize;
    public uint OffchipParameter;
}

/// <summary>
/// A fused program registered (all four addresses set, with the descriptor values its registering call captured) or
/// unregistered (only <see cref="Entry"/> set, the rest zero). A registration is followed by
/// <see cref="EntryShRegisterCount"/> dwords of the entry's SH register pairs.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct FusedProgramMessage
{
    public ulong Entry;
    public ulong EntryHeader;
    public ulong Continuation;
    public ulong ContinuationHeader;
    public ulong OriginalEntryAddress;
    public uint EntrySizeBytes;
    public uint ContinuationSizeBytes;
    public uint ContinuationScratchDwords;
    /// <summary><see cref="FusedProgramFlags"/>.</summary>
    public uint Flags;
    public uint EntryShRegisterCount;
    public uint Reserved;
}

[Flags]
public enum FusedProgramFlags : uint
{
    None = 0,
    HasContinuationScratch = 1 << 0,
    HasEntryShRegisters = 1 << 1,
}

[StructLayout(LayoutKind.Sequential)]
public struct ControlMessage
{
    /// <summary><see cref="GpuSplitControl"/>.</summary>
    public uint Kind;
    public uint Width;
    public uint Height;
    public uint Reserved;
}

[StructLayout(LayoutKind.Sequential)]
public struct HostFrameMessage
{
    public uint Width;
    public uint Height;

    /// <summary>Bytes of the whole frame; B presents it once every piece arrived.</summary>
    public uint TotalBytes;

    /// <summary>Where this record's piece goes in the frame.</summary>
    public uint Offset;
}

[StructLayout(LayoutKind.Sequential)]
public struct OverlayLayerMessage
{
    /// <summary>The layer's index in A's overlay layer registry (its draw order).</summary>
    public uint Id;

    /// <summary>0: the layer is hidden and no pixels follow; 1: the pixels of a painted layer follow.</summary>
    public uint Visible;
    public long Revision;

    /// <summary>The surface the layer was painted for (an <see cref="OverlaySurfaceMessage"/> of B's).</summary>
    public uint SurfaceWidth;
    public uint SurfaceHeight;
    public int Left;
    public int Top;
    public uint Width;
    public uint Height;

    /// <summary>Bytes of the whole layer (Width * Height * 4); B takes it once every piece arrived.</summary>
    public uint TotalBytes;

    /// <summary>Where this record's piece goes in the layer.</summary>
    public uint Offset;

    /// <summary>The layer's draw order (<c>OverlayLayer.Order</c>); B draws by it, then by id (protocol 20).</summary>
    public int Order;

    /// <summary>How far right of <see cref="Left"/> the layer is drawn (a banner sliding; protocol 20).</summary>
    public int HorizontalOffset;
}

/// <summary>Values of <see cref="OverlayLayerMessage.Visible"/>.</summary>
public static class OverlayLayerVisibility
{
    public const uint Hidden = 0;
    public const uint Painted = 1;

    /// <summary>The layer B holds only moved: no pixels follow, B takes the new offset (protocol 20).</summary>
    public const uint Moved = 2;
}

/// <summary>A → B <see cref="GpuRemoteMessage.SystemUiRequest"/> (protocol 20).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct SystemUiRequestMessage
{
    /// <summary><see cref="GpuSplitSystemUiRequest"/>.</summary>
    public uint Kind;
    public uint Reserved;
    public ulong Serial;
}

/// <summary>
/// The header of each piece of a frame crossing the split: <see cref="GpuRemoteMessage.PausedFrame"/> (A → B) and
/// <see cref="GpuRemoteMessage.CapturedFrame"/> (B → A). BGRA8 rows, <see cref="Width"/> * 4 bytes each (protocol 20).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct FramePieceMessage
{
    /// <summary>The widest or tallest frame either side accepts.</summary>
    public const uint MaxSide = 16384;

    /// <summary>The largest frame either side assembles (an 8K frame is about 133 MB).</summary>
    public const uint MaxTotalBytes = 160u * 1024 * 1024;

    /// <summary>
    /// Whether the header names a frame a receiver may allocate: both sides 1..<see cref="MaxSide"/>, its bytes exactly
    /// Width * Height * 4 and at most <see cref="MaxTotalBytes"/>. Checked before the frame's buffer is allocated.
    /// </summary>
    public static bool IsValidFrame(in FramePieceMessage header) =>
        header.Width is > 0 and <= MaxSide && header.Height is > 0 and <= MaxSide &&
        header.TotalBytes <= MaxTotalBytes && (ulong)header.Width * header.Height * 4 == header.TotalBytes;

    public uint Width;
    public uint Height;

    /// <summary>1: the pixels are PQ code values of an HDR presentation.</summary>
    public uint IsHdr;

    /// <summary>The SDR white level of an HDR capture, in units of 80 nits.</summary>
    public float SdrWhiteLevel;

    /// <summary>Bytes of the whole frame (Width * Height * 4); 0 on a captured frame: the capture failed.</summary>
    public uint TotalBytes;

    /// <summary>Where this record's piece goes in the frame.</summary>
    public uint Offset;

    /// <summary>A captured frame: the serial of the capture request B answered.</summary>
    public ulong Serial;
}

/// <summary>B → A <see cref="GpuRemoteMessage.SystemMenuPointer"/>: content-view points, top-left origin (protocol 20).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct SystemMenuPointerMessage
{
    /// <summary><c>SystemMenuPointer</c>: Move, Click, WheelUp, WheelDown.</summary>
    public uint Action;
    public float X;
    public float Y;
    public float WindowWidth;
    public float WindowHeight;
    public uint Reserved;
}

/// <summary>
/// B → A <see cref="GpuRemoteMessage.MouseMotion"/> (protocol 21): relative mouse motion while B holds the cursor, the
/// events since the last record summed (no displacement is lost), stamped with the newest event's time.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct MouseMotionMessage
{
    /// <summary>The most mouse counts one record may carry on either axis; more is refused as corrupt.</summary>
    public const float MaxCounts = 1_000_000f;

    public float CountsX;
    public float CountsY;

    /// <summary>The newest summed event's time on the host's uptime clock (<c>CLOCK_UPTIME_RAW</c>), in nanoseconds.</summary>
    public long TimestampNanoseconds;

    /// <summary>How many window events were summed (at least 1).</summary>
    public uint EventCount;
    public uint Reserved;
}

/// <summary>
/// A → B <see cref="GpuRemoteMessage.InputSettings"/> (protocol 21), followed by <see cref="Length"/> bytes of UTF-8 JSON
/// (<c>InputSettings.Serialize</c>).
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct InputSettingsMessage
{
    /// <summary>The most JSON bytes one record may carry (the launcher channel's slot size).</summary>
    public const int MaxBytes = 64 * 1024;

    public uint Length;
    public uint Reserved;
}

[StructLayout(LayoutKind.Sequential)]
public struct OverlaySurfaceMessage
{
    public uint Width;
    public uint Height;
}

[StructLayout(LayoutKind.Sequential)]
public struct AdaptiveTriggerWire
{
    /// <summary>0: no effect (null), 1: the bytes below.</summary>
    public byte Present;
    public byte FallbackStrength;
    public byte B0, B1, B2, B3, B4, B5, B6, B7, B8, B9, B10;
    public byte Reserved0, Reserved1, Reserved2;
}

[StructLayout(LayoutKind.Sequential)]
public struct GamepadOutputMessage
{
    /// <summary><see cref="GpuSplitGamepadOutput"/>.</summary>
    public uint Kind;

    /// <summary>Rumble: large and small motor. Trigger rumble: left and right strength. Lightbar: red, green, blue.</summary>
    public byte A;
    public byte B;
    public byte C;

    /// <summary>Trigger rumble: bit 0 left present, bit 1 right present.</summary>
    public byte Flags;
    public AdaptiveTriggerWire Left;
    public AdaptiveTriggerWire Right;

    /// <summary>Haptic rumble: how long the motor levels in A and B hold.</summary>
    public uint DurationMs;
}

/// <summary>Flags of a <see cref="ProtectRequestMessage"/>.</summary>
[Flags]
public enum ProtectRequestFlags : uint
{
    None = 0,

    /// <summary>A derived protection (<c>IGuestDerivedProtectionAddressSpace</c>): <see cref="ProtectRequestMessage.GuestAccess"/> is valid.</summary>
    Derived = 1,

    /// <summary>The derived protection's <c>ordinaryEnrollment</c>.</summary>
    OrdinaryEnrollment = 2,
}

[StructLayout(LayoutKind.Sequential)]
public struct ProtectRequestMessage
{
    /// <summary>B's request number, from 1; A acknowledges through the protection counter.</summary>
    public ulong Sequence;
    public ulong Address;
    public ulong Size;

    /// <summary>The guest's own protection (<c>GuestPageProtection</c>), for derived requests.</summary>
    public uint GuestAccess;

    /// <summary>The protection to apply (<c>GuestPageProtection</c>).</summary>
    public uint Access;
    public ProtectRequestFlags Flags;
    public uint Reserved;
}

[StructLayout(LayoutKind.Sequential)]
public struct InterruptMessage
{
    public int EventId;
    public uint ContextId;
}

[StructLayout(LayoutKind.Sequential)]
public struct FlipEventMessage
{
    /// <summary><see cref="GpuSplitFlipEvent"/>.</summary>
    public uint Kind;
    public uint Reserved;
    public ulong RequestId;
}

[StructLayout(LayoutKind.Sequential)]
public struct VideoOutNoticeMessage
{
    /// <summary><see cref="GpuSplitNotice"/>.</summary>
    public uint Kind;
    public uint TextLength;
}

/// <summary><c>HostGamepadState</c> as plain fields.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct GamepadStateWire
{
    public uint Connected;
    public uint Buttons;
    public byte LeftX;
    public byte LeftY;
    public byte RightX;
    public byte RightY;
    public byte LeftTrigger;
    public byte RightTrigger;
    public byte Type;
    public byte Connection;
    public uint MotionAvailable;
    public float AccelerationX;
    public float AccelerationY;
    public float AccelerationZ;
    public float AngularVelocityX;
    public float AngularVelocityY;
    public float AngularVelocityZ;
    public float OrientationX;
    public float OrientationY;
    public float OrientationZ;
    public float OrientationW;
    public uint FirstTouchActive;
    public uint FirstTouchId;
    public float FirstTouchX;
    public float FirstTouchY;
    public uint SecondTouchActive;
    public uint SecondTouchId;
    public float SecondTouchX;
    public float SecondTouchY;
    public uint BatteryPercent;

    /// <summary>Protocol 21: the keyboard profile index B's bindings chose (<c>HostGamepadState.InputProfile</c>).</summary>
    public byte InputProfile;
    public byte Reserved0;
    public ushort Reserved1;
}

[StructLayout(LayoutKind.Sequential)]
public unsafe struct InputMessage
{
    public const int MaxKeys = 64;
    public const int MaxNameBytes = 64;

    public uint Focused;
    public uint KeyCount;
    public fixed int Keys[MaxKeys];
    public GamepadStateWire Gamepad;
    public uint NameLength;
    public uint Reserved;
    public fixed byte Name[MaxNameBytes];
}

[StructLayout(LayoutKind.Sequential)]
public struct BarrierRequest
{
    /// <summary>Split records A had written when it called; B serves the call once it handled that many.</summary>
    public ulong Barrier;
}

[StructLayout(LayoutKind.Sequential)]
public struct FrameBoundaryMessage
{
    /// <summary>A's number for the boundary; the matching <see cref="FrameBoundaryWaitRequest"/> names it.</summary>
    public ulong Ticket;
}

[StructLayout(LayoutKind.Sequential)]
public struct FrameBoundaryWaitRequest
{
    /// <summary>Split records A had written once the boundary was on the ring.</summary>
    public ulong Barrier;
    public ulong Ticket;
}

[StructLayout(LayoutKind.Sequential)]
public struct IdleOutcomeResponse
{
    /// <summary>The <c>IdleOutcome</c> value.</summary>
    public int Outcome;
    public int Reserved;
}

[StructLayout(LayoutKind.Sequential)]
public struct BracketBeginRequest
{
    public ulong Barrier;

    /// <summary><see cref="GpuSplitBracket"/>.</summary>
    public uint Kind;
    public uint Reserved;
}

[StructLayout(LayoutKind.Sequential)]
public struct BracketResponse
{
    public ulong BracketId;
}

[StructLayout(LayoutKind.Sequential)]
public struct BracketEndRequest
{
    public ulong BracketId;

    /// <summary>A's view log after its change: B's replica syncs this far before the worker goes on.</summary>
    public ulong ViewLogSequence;
}

[StructLayout(LayoutKind.Sequential)]
public struct FaultRequest
{
    /// <summary>The <c>FaultKind</c> value.</summary>
    public uint Kind;
    public uint Reserved;
    public ulong Address;
    public ulong Size;
}

[StructLayout(LayoutKind.Sequential)]
public struct HandledResponse
{
    public uint Handled;

    /// <summary>
    /// A managed write whose wait for the GPU ended at the call's bound, before what it waited for: it must not land
    /// yet, and the guest makes the call again. A guest store needs no such answer: its page is still watched, so the
    /// store it retries faults again.
    /// </summary>
    public uint Again;

    /// <summary>
    /// A fault no store handled: the GPU process's write-restoration version of the page (its watch
    /// was removed, and its protection is applied by now), or 0. The guest retries the store once per
    /// version, as one process retries a write whose watch was removed before the fault reached it.
    /// </summary>
    public long RestorationVersion;
}

[StructLayout(LayoutKind.Sequential)]
public struct CpuWriteRequest
{
    public ulong Barrier;
    public ulong Address;
    public ulong Size;

    // Diagnostics: the writer's GuestWriteKind and managed thread id in the guest process.
    public uint Origin;
    public uint ThreadId;
}

[StructLayout(LayoutKind.Sequential)]
public struct SpanRequest
{
    public ulong Address;
    public ulong Size;

    /// <summary>The <c>GuestPageProtection</c> value (register and protect).</summary>
    public uint Protection;
    public uint Reserved;

    /// <summary>The bracket the calling thread is inside, or 0.</summary>
    public ulong BracketId;
}

/// <summary><see cref="GpuRemoteSyncOpcode.SpanUnregisterList"/>: <see cref="Count"/> <see cref="SpanListRange"/> follow.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct SpanListRequest
{
    /// <summary>A request, ranges and all, fits a call slot (<c>GpuRemoteLayout.SyncSlotPayloadBytes</c>).</summary>
    public const int MaxBytes = 512;
    public const int MaxRanges = (MaxBytes - 16) / 16;

    /// <summary>The bracket the calling thread is inside, or 0.</summary>
    public ulong BracketId;
    public uint Count;
    public uint Reserved;
}

[StructLayout(LayoutKind.Sequential)]
public struct SpanListRange
{
    public ulong Address;
    public ulong Size;
}

/// <summary>
/// A guest range whose unmapped pages GPU reads see as zero (a PRT aperture or the AMM area), set, moved or dropped
/// (<see cref="Size"/> 0) by the guest process's kernel: <c>PartiallyResidentRanges</c>.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
public struct ResidencyRangeRequest
{
    public ulong Address;
    public ulong Size;
    public int Id;

    /// <summary>1: the kernel also registered the range as lazily backed GPU memory (GuestGpuMemoryHook.NoteLazyRange).</summary>
    public uint LazilyBacked;
}

[StructLayout(LayoutKind.Sequential)]
public struct PssrCaptureRequest
{
    /// <summary><see cref="GpuSplitPssrCapture"/>.</summary>
    public uint Kind;

    /// <summary>Dispatches to capture (<see cref="GpuSplitPssrCapture.Request"/>).</summary>
    public uint Frames;

    /// <summary>The PSML context the capture is for (the window's F10 is handled in B and does not cross).</summary>
    public uint ContextId;

    public uint Reserved;
}

[StructLayout(LayoutKind.Sequential)]
public struct QueryRequest
{
    public uint Which;
    public uint Reserved;
}

[StructLayout(LayoutKind.Sequential)]
public struct QueryResponse
{
    public long A;
    public long B;
    public long C;
    public double D;
}

[StructLayout(LayoutKind.Sequential)]
public struct ReserveFlipRequest
{
    public int Handle;
    public int BufferIndex;
    public int FlipMode;
    public int Reserved;
    public long FlipArgument;

    /// <summary>The id <see cref="GpuRemoteReverseOpcode.AllocateFlipId"/> took for this flip, or zero for a new one.</summary>
    public ulong AllocatedId;
}

[StructLayout(LayoutKind.Sequential)]
public struct ReserveFlipResponse
{
    public int Result;

    /// <summary>A's <c>IsHdrOutputRequested</c> after the reservation.</summary>
    public uint HdrRequested;
    public ulong RequestId;

    /// <summary>
    /// The display buffer the flip names, read with the reservation so the GPU process does not
    /// ask for it in a second call (<see cref="DisplayBufferResponse.Found"/> is zero when none).
    /// </summary>
    public DisplayBufferResponse Buffer;
}

[StructLayout(LayoutKind.Sequential)]
public struct FlipSlotRequest
{
    public int Handle;
    public int BufferIndex;
}

[StructLayout(LayoutKind.Sequential)]
public struct FlipTimingRequest
{
    public ulong RequestId;

    /// <summary>A <c>Stopwatch</c> timestamp: both processes read the same clock.</summary>
    public long Timestamp;
}

[StructLayout(LayoutKind.Sequential)]
public struct FlipIdRequest
{
    public ulong RequestId;
}

[StructLayout(LayoutKind.Sequential)]
public struct ReleaseNoBufferRequest
{
    public int BufferIndex;
    public int Reserved;
    public ulong RequestId;
}

/// <summary>B → A: a native release-memory packet's interrupt context and destination (<see cref="GpuRemoteReverseOpcode.FindAgcFlip"/>).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct FindAgcFlipRequest
{
    public uint Context;
    public uint Reserved;
    public ulong Label;
}

/// <summary>A → B: the recorded flip <see cref="GpuRemoteReverseOpcode.ReleaseAgcFlip"/> released (<see cref="Released"/> 1), or none (0).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct ReleaseAgcFlipResponse
{
    public uint Released;

    /// <summary>A's <c>IsHdrOutputRequested</c>: the guest reserved the flip itself, so B learns its HDR flag here.</summary>
    public uint HdrRequested;
    public int Handle;
    public int BufferIndex;
    public int FlipMode;
    public int Reserved;
    public long FlipArgument;
}

/// <summary><see cref="GpuRemoteReverseOpcode.MayGpuWriteSince"/>: a guest range and a mapping-table version.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct GpuWriteReachRequest
{
    public ulong Address;
    public ulong Size;
    public long Version;
}

[StructLayout(LayoutKind.Sequential)]
public struct ValueResponse
{
    public long Value;
}

[StructLayout(LayoutKind.Sequential)]
public struct DisplayBufferResponse
{
    public uint Found;
    public uint TilingMode;
    public ulong Address;
    public ulong PixelFormat;
    public uint Width;
    public uint Height;
    public uint PitchInPixel;
    public uint Reserved;
    public ulong Option;
}

/// <summary>Reading and writing the split's payloads.</summary>
public static class GpuSplitWire
{
    /// <summary>Reads a <typeparamref name="T"/> from the start of <paramref name="payload"/>; throws when it is shorter.</summary>
    public static T Read<T>(ReadOnlySpan<byte> payload)
        where T : unmanaged => RingReader.Read<T>(payload);

    /// <summary>Writes <paramref name="value"/> at the start of <paramref name="destination"/> and returns its size.</summary>
    public static int Write<T>(Span<byte> destination, in T value)
        where T : unmanaged
    {
        MemoryMarshal.Write(destination, in value);
        return Unsafe.SizeOf<T>();
    }

    /// <summary>The bytes of <paramref name="value"/>.</summary>
    public static ReadOnlySpan<byte> Bytes<T>(in T value)
        where T : unmanaged => MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in value));

    /// <summary>A payload of <paramref name="header"/> followed by <paramref name="text"/> in UTF-8, cut to <paramref name="maxTextBytes"/>.</summary>
    public static byte[] WithText<T>(in T header, string? text, int maxTextBytes, out int textLength)
        where T : unmanaged
    {
        var encoded = Encoding.UTF8.GetBytes(text ?? string.Empty);
        textLength = Math.Min(encoded.Length, Math.Max(0, maxTextBytes));
        var payload = new byte[Unsafe.SizeOf<T>() + textLength];
        MemoryMarshal.Write(payload, in header);
        encoded.AsSpan(0, textLength).CopyTo(payload.AsSpan(Unsafe.SizeOf<T>()));
        return payload;
    }

    /// <summary>The UTF-8 text of <paramref name="length"/> bytes after a <typeparamref name="T"/> header.</summary>
    public static string TextAfter<T>(ReadOnlySpan<byte> payload, int length)
        where T : unmanaged
    {
        var start = Unsafe.SizeOf<T>();
        if (length < 0 || payload.Length < start + length)
        {
            throw new InvalidDataException($"A {typeof(T).Name} record says {length} text bytes follow; {payload.Length - start} do.");
        }

        return Encoding.UTF8.GetString(payload.Slice(start, length));
    }
}
