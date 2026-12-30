// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.ShaderCompiler;

namespace SharpEmu.Libs.Gpu.FrameState;

// The records and questions of a recording, in memory order. The numbers and layouts are those of the last protocol between two
// processes (29), so that the recordings made with it stay readable. Never change one: add another.

/// <summary>What the guest gave the GPU side.</summary>
public enum FrameRecordKind : uint
{
    SubmitCommandStream = 11,
    FlipRequest = 12,
    ShaderHeader = 14,
    FusedProgram = 24,
    TessellationRings = 25,
    FrameBoundary = 26,

    /// <summary>A piece of the buffer of the submission behind it, as it was when the guest submitted it.</summary>
    SubmitCommandBytes = 29,

    /// <summary>A program given to sceAgcCreateShader: only what compiles ahead asks for it.</summary>
    CreatedShader = 36,
}

/// <summary>What the guest waited for.</summary>
public enum FrameCallKind : uint
{
    SubmitDone = 2,
    WaitFrameBoundary = 11,
}

/// <summary>What the GPU side asked the guest's libraries.</summary>
public enum FrameAnswerKind : uint
{
    TryReserveFlip = 1,
    CanPresentFlip = 3,
    TryGetDisplayBuffer = 5,
    QueryString = 8,
    FindAgcFlip = 14,
    ReleaseAgcFlip = 15,
    MayGpuWriteSince = 16,
}

/// <summary>How the run was set up that a recording is of; the names of its memory service (empty now) and its title follow.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct FrameStart
{
    public ulong Unused;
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
    public int FpsLimit;
    public int Reserved;
    public uint HasVideoOptions;
    public uint ServiceNameLength;
    public uint TitleIdLength;
    public uint HdrRequested;

    /// <summary>1: the console was a PS5 Pro.</summary>
    public uint ConsoleFlags;
    public uint UpscalingQuality;
    public ulong ArenaAddress;
    public uint PlanRenderWidth;
    public uint PlanRenderHeight;
    public uint PlanOutputWidth;
    public uint PlanOutputHeight;
}

[StructLayout(LayoutKind.Sequential)]
public struct FrameSubmission
{
    public uint Queue;
    public uint DwordCount;
    public ulong Address;
    public ulong SubmissionId;
    public ulong Unused;

    /// <summary>Bytes of the buffer that came in <see cref="FrameRecordKind.SubmitCommandBytes"/> before this: all of it, or none.</summary>
    public uint CopiedBytes;
    public uint Unused2;
    public long RegionVersion;
}

[StructLayout(LayoutKind.Sequential)]
public struct FrameSubmissionBytes
{
    public ulong SubmissionId;
    public uint TotalBytes;
    public uint Offset;
}

[StructLayout(LayoutKind.Sequential)]
public struct FrameFlipRequest
{
    public int Handle;
    public int BufferIndex;
    public ulong Address;
    public uint Width;
    public uint Height;
    public uint PitchInPixel;
    public uint HdrRequested;
    public ulong RequestId;
}

[StructLayout(LayoutKind.Sequential)]
public struct FrameTessellationRings
{
    public ulong FactorRing;
    public ulong OffchipBuffer;
    public uint FactorRingSize;
    public uint OffchipParameter;
}

[StructLayout(LayoutKind.Sequential)]
public struct FrameBoundaryWait
{
    public ulong Unused;
    public ulong Ticket;
}

[StructLayout(LayoutKind.Sequential)]
public struct FrameResidencyRange
{
    public ulong Address;
    public ulong Size;
    public int Id;
    public uint LazilyBacked;
}

[StructLayout(LayoutKind.Sequential)]
public struct FrameFlipSlot
{
    public int Handle;
    public int BufferIndex;
}

[StructLayout(LayoutKind.Sequential)]
public struct FrameReserveFlip
{
    public int Handle;
    public int BufferIndex;
    public int FlipMode;
    public int Reserved;
    public long FlipArgument;
    public ulong AllocatedId;
}

[StructLayout(LayoutKind.Sequential)]
public struct FrameDisplayBuffer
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

[StructLayout(LayoutKind.Sequential)]
public struct FrameReservedFlip
{
    public int Result;
    public uint HdrRequested;
    public ulong RequestId;
    public FrameDisplayBuffer Buffer;
}

[StructLayout(LayoutKind.Sequential)]
public struct FrameFindAgcFlip
{
    public uint Context;
    public uint Reserved;
    public ulong Label;
}

[StructLayout(LayoutKind.Sequential)]
public struct FrameReleasedAgcFlip
{
    public uint Released;
    public uint HdrRequested;
    public int Handle;
    public int BufferIndex;
    public int FlipMode;
    public int Reserved;
    public long FlipArgument;
}

[StructLayout(LayoutKind.Sequential)]
public struct FrameWriteReach
{
    public ulong Address;
    public ulong Size;
    public long Version;
}

/// <summary>The records that are more than one struct.</summary>
public static class FrameRecordingMessages
{
    private const uint HasUserData = 1;
    private const uint UserDataReadable = 2;
    private const uint HasDirectOffsets = 4;
    private const uint HasContinuationScratch = 1;
    private const uint HasEntryRegisters = 2;

    /// <summary>In the display table's bytes: the release order of the last flip the stream released.</summary>
    private const int EopOrderAt = sizeof(long);

    [StructLayout(LayoutKind.Sequential)]
    private struct ShaderHeader
    {
        public ulong CodeAddress;
        public ulong HeaderAddress;
        public uint CodeSizeBytes;
        public uint ScratchDwords;
        public uint InputSemanticsCount;
        public uint DirectResourceCount;
        public uint Flags;
        public uint HeaderLength;
        public uint SemanticsLength;
        public uint DirectOffsetsLength;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct FusedProgram
    {
        public ulong Entry;
        public ulong EntryHeader;
        public ulong Continuation;
        public ulong ContinuationHeader;
        public ulong OriginalEntryAddress;
        public uint EntrySizeBytes;
        public uint ContinuationSizeBytes;
        public uint ContinuationScratchDwords;
        public uint Flags;
        public uint EntryRegisterCount;
        public uint Reserved;
    }

    public static byte[] Bytes<T>(in T value) where T : unmanaged => MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in value)).ToArray();

    public static ulong EopOrderOf(ReadOnlySpan<byte> displayTable) =>
        displayTable.Length >= EopOrderAt + sizeof(ulong) ? MemoryMarshal.Read<ulong>(displayTable[EopOrderAt..]) : 0;

    public static byte[] DisplayTableOf(ulong eopOrder)
    {
        var bytes = new byte[EopOrderAt + sizeof(ulong)];
        MemoryMarshal.Write(bytes.AsSpan(EopOrderAt), in eopOrder);
        return bytes;
    }

    public static byte[] WriteShader(ulong codeAddress, ShaderDescriptorSnapshot snapshot)
    {
        var offsets = snapshot.DirectResourceOffsets;
        var header = new ShaderHeader
        {
            CodeAddress = codeAddress,
            HeaderAddress = snapshot.HeaderAddress,
            CodeSizeBytes = snapshot.CodeSizeBytes,
            ScratchDwords = snapshot.ScratchDwords,
            InputSemanticsCount = snapshot.InputSemanticsCount,
            DirectResourceCount = snapshot.DirectResourceCount,
            Flags = (snapshot.HasUserData ? HasUserData : 0) | (snapshot.UserDataReadable ? UserDataReadable : 0) |
                (offsets is not null ? HasDirectOffsets : 0),
            HeaderLength = (uint)snapshot.HeaderBytes.Length,
            SemanticsLength = (uint)snapshot.InputSemantics.Length,
            DirectOffsetsLength = (uint)(offsets?.Length ?? 0),
        };
        return [.. Bytes(in header), .. snapshot.HeaderBytes, .. MemoryMarshal.AsBytes(snapshot.InputSemantics.AsSpan()), .. MemoryMarshal.AsBytes((offsets ?? []).AsSpan())];
    }

    public static ShaderDescriptorSnapshot ReadShader(ReadOnlySpan<byte> payload, out ulong codeAddress)
    {
        var header = MemoryMarshal.Read<ShaderHeader>(payload);
        var tail = payload[Unsafe.SizeOf<ShaderHeader>()..];
        if (header.HeaderLength != ShaderDescriptorSnapshot.HeaderStructBytes ||
            tail.Length != header.HeaderLength + (header.SemanticsLength * 4L) + (header.DirectOffsetsLength * 2L) ||
            ((header.Flags & HasDirectOffsets) == 0 && header.DirectOffsetsLength != 0))
        {
            throw new InvalidDataException($"A program's header in the recording has {payload.Length} bytes, which are not what it says of itself.");
        }

        var semanticsAt = (int)header.HeaderLength;
        var offsetsAt = semanticsAt + (int)(header.SemanticsLength * 4);
        codeAddress = header.CodeAddress;
        return new ShaderDescriptorSnapshot(
            header.HeaderAddress, header.CodeSizeBytes, header.ScratchDwords, header.InputSemanticsCount,
            MemoryMarshal.Cast<byte, uint>(tail[semanticsAt..offsetsAt]).ToArray(), (header.Flags & HasUserData) != 0, header.DirectResourceCount,
            (header.Flags & HasDirectOffsets) != 0 ? MemoryMarshal.Cast<byte, ushort>(tail[offsetsAt..]).ToArray() : null,
            tail[..semanticsAt].ToArray(), (header.Flags & UserDataReadable) != 0);
    }

    /// <summary>Without a descriptor: the program at <paramref name="entry"/> is no fused one any more.</summary>
    public static byte[] WriteFusedProgram(ulong entry, ulong entryHeader, ulong continuation, ulong continuationHeader, FusedProgramDescriptor? descriptor)
    {
        var header = new FusedProgram { Entry = entry };
        if (descriptor is not null)
        {
            header.EntryHeader = entryHeader;
            header.Continuation = continuation;
            header.ContinuationHeader = continuationHeader;
            header.OriginalEntryAddress = descriptor.OriginalEntryAddress;
            header.EntrySizeBytes = descriptor.EntrySizeBytes;
            header.ContinuationSizeBytes = descriptor.ContinuationSizeBytes;
            header.ContinuationScratchDwords = descriptor.ContinuationScratchDwords ?? 0;
            header.Flags = (descriptor.ContinuationScratchDwords is not null ? HasContinuationScratch : 0) |
                (descriptor.EntryShRegisters is not null ? HasEntryRegisters : 0);
            header.EntryRegisterCount = (uint)(descriptor.EntryShRegisters?.Length ?? 0);
        }

        return [.. Bytes(in header), .. MemoryMarshal.AsBytes((descriptor?.EntryShRegisters ?? []).AsSpan())];
    }

    public static FusedProgramDescriptor? ReadFusedProgram(
        ReadOnlySpan<byte> payload, out ulong entry, out ulong entryHeader, out ulong continuation, out ulong continuationHeader)
    {
        var header = MemoryMarshal.Read<FusedProgram>(payload);
        var tail = payload[Unsafe.SizeOf<FusedProgram>()..];
        if (tail.Length != header.EntryRegisterCount * 4L || ((header.Flags & HasEntryRegisters) == 0 && header.EntryRegisterCount != 0))
        {
            throw new InvalidDataException($"A fused program in the recording has {payload.Length} bytes, which are not what it says of itself.");
        }

        (entry, entryHeader, continuation, continuationHeader) = (header.Entry, header.EntryHeader, header.Continuation, header.ContinuationHeader);
        return entryHeader == 0 || continuation == 0 || continuationHeader == 0
            ? null
            : new FusedProgramDescriptor(header.EntrySizeBytes, header.ContinuationSizeBytes,
                (header.Flags & HasContinuationScratch) != 0 ? header.ContinuationScratchDwords : null, header.OriginalEntryAddress,
                (header.Flags & HasEntryRegisters) != 0 ? MemoryMarshal.Cast<byte, uint>(tail).ToArray() : null);
    }
}
