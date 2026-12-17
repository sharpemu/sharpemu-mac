// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SharpEmu.GpuRemote;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.VideoOut;
using SharpEmu.ShaderCompiler;

namespace SharpEmu.GpuSplit;

/// <summary>The emulator's types to and from the plain payloads of GpuSplitMessages.cs.</summary>
internal static class SplitConvert
{
    public static VideoOptionsWire ToWire(HostVideoOptions options) => new()
    {
        WindowMode = (int)options.WindowMode,
        ScalingMode = (int)options.ScalingMode,
        Width = options.Width,
        Height = options.Height,
        DisplayIndex = options.DisplayIndex,
        RefreshRate = options.RefreshRate,
        VSync = options.VSync ? 1 : 0,
        HdrMode = (int)options.HdrMode,
        DisplayResolution = (int)options.DisplayResolution,
        OverlayEnabled = options.OverlayEnabled ? 1 : 0,
        OverlayCorner = (int)options.OverlayCorner,
        OverlayMode = (int)options.OverlayMode,
        FpsLimit = options.FpsLimit,
    };

    public static HostVideoOptions FromWire(in VideoOptionsWire wire) => new HostVideoOptions
    {
        WindowMode = (HostWindowMode)wire.WindowMode,
        ScalingMode = (HostScalingMode)wire.ScalingMode,
        Width = wire.Width,
        Height = wire.Height,
        DisplayIndex = wire.DisplayIndex,
        RefreshRate = wire.RefreshRate,
        VSync = wire.VSync != 0,
        HdrMode = (HostHdrMode)wire.HdrMode,
        DisplayResolution = (GuestDisplayResolution)wire.DisplayResolution,
        OverlayEnabled = wire.OverlayEnabled != 0,
        OverlayCorner = (PerformanceOverlayCorner)wire.OverlayCorner,
        OverlayMode = (PerformanceOverlayMode)wire.OverlayMode,
        FpsLimit = wire.FpsLimit,
    }.Normalize();

    public static GamepadStateWire ToWire(in HostGamepadState state) => new()
    {
        Connected = state.Connected ? 1u : 0u,
        Buttons = (uint)state.Buttons,
        LeftX = state.LeftX,
        LeftY = state.LeftY,
        RightX = state.RightX,
        RightY = state.RightY,
        LeftTrigger = state.LeftTrigger,
        RightTrigger = state.RightTrigger,
        Type = (byte)state.Type,
        Connection = (byte)state.Connection,
        MotionAvailable = state.Motion.Available ? 1u : 0u,
        AccelerationX = state.Motion.AccelerationX,
        AccelerationY = state.Motion.AccelerationY,
        AccelerationZ = state.Motion.AccelerationZ,
        AngularVelocityX = state.Motion.AngularVelocityX,
        AngularVelocityY = state.Motion.AngularVelocityY,
        AngularVelocityZ = state.Motion.AngularVelocityZ,
        OrientationX = state.Motion.OrientationX,
        OrientationY = state.Motion.OrientationY,
        OrientationZ = state.Motion.OrientationZ,
        OrientationW = state.Motion.OrientationW,
        FirstTouchActive = state.Touch.First.Active ? 1u : 0u,
        FirstTouchId = state.Touch.First.Id,
        FirstTouchX = state.Touch.First.X,
        FirstTouchY = state.Touch.First.Y,
        SecondTouchActive = state.Touch.Second.Active ? 1u : 0u,
        SecondTouchId = state.Touch.Second.Id,
        SecondTouchX = state.Touch.Second.X,
        SecondTouchY = state.Touch.Second.Y,
        BatteryPercent = state.BatteryPercent,
        InputProfile = state.InputProfile,
    };

    public static HostGamepadState FromWire(in GamepadStateWire wire) => new(
        wire.Connected != 0,
        (HostGamepadButtons)wire.Buttons,
        wire.LeftX,
        wire.LeftY,
        wire.RightX,
        wire.RightY,
        wire.LeftTrigger,
        wire.RightTrigger,
        (HostGamepadType)wire.Type,
        (HostGamepadConnection)wire.Connection,
        new HostMotionState(
            wire.MotionAvailable != 0,
            wire.AccelerationX,
            wire.AccelerationY,
            wire.AccelerationZ,
            wire.AngularVelocityX,
            wire.AngularVelocityY,
            wire.AngularVelocityZ,
            wire.OrientationX,
            wire.OrientationY,
            wire.OrientationZ,
            wire.OrientationW),
        new HostTouchState(
            new HostTouchPoint(wire.FirstTouchActive != 0, (byte)wire.FirstTouchId, wire.FirstTouchX, wire.FirstTouchY),
            new HostTouchPoint(wire.SecondTouchActive != 0, (byte)wire.SecondTouchId, wire.SecondTouchX, wire.SecondTouchY)),
        (byte)wire.BatteryPercent,
        wire.InputProfile);

    public static DisplayBufferResponse ToWire(in VideoOutExports.DisplayBufferInfo info) => new()
    {
        Found = 1,
        TilingMode = info.TilingMode,
        Address = info.Address,
        PixelFormat = info.PixelFormat,
        Width = info.Width,
        Height = info.Height,
        PitchInPixel = info.PitchInPixel,
        Option = info.Option,
    };

    public static VideoOutExports.DisplayBufferInfo FromWire(in DisplayBufferResponse wire) =>
        new(wire.Address, wire.PixelFormat, wire.TilingMode, wire.Width, wire.Height, wire.PitchInPixel, wire.Option);

    public static AdaptiveTriggerWire ToWire(HostAdaptiveTriggerEffect? effect) => effect is not { } value
        ? default
        : new AdaptiveTriggerWire
        {
            Present = 1,
            FallbackStrength = value.FallbackStrength,
            B0 = value.B0, B1 = value.B1, B2 = value.B2, B3 = value.B3, B4 = value.B4, B5 = value.B5,
            B6 = value.B6, B7 = value.B7, B8 = value.B8, B9 = value.B9, B10 = value.B10,
        };

    public static HostAdaptiveTriggerEffect? FromWire(in AdaptiveTriggerWire wire) => wire.Present == 0
        ? null
        : new HostAdaptiveTriggerEffect(
            wire.B0, wire.B1, wire.B2, wire.B3, wire.B4, wire.B5, wire.B6, wire.B7, wire.B8, wire.B9, wire.B10, wire.FallbackStrength);
    // A ShaderHeader record: the header, then the snapshot's header bytes, input semantics and direct-resource offsets.
    public static byte[] ToWire(ulong codeAddress, ShaderDescriptorSnapshot snapshot)
    {
        var offsets = snapshot.DirectResourceOffsets;
        var header = new ShaderHeaderMessage
        {
            CodeAddress = codeAddress,
            HeaderAddress = snapshot.HeaderAddress,
            CodeSizeBytes = snapshot.CodeSizeBytes,
            ScratchDwords = snapshot.ScratchDwords,
            InputSemanticsCount = snapshot.InputSemanticsCount,
            DirectResourceCount = snapshot.DirectResourceCount,
            Flags = (uint)((snapshot.HasUserData ? ShaderHeaderFlags.HasUserData : 0) |
                (snapshot.UserDataReadable ? ShaderHeaderFlags.UserDataReadable : 0) |
                (offsets is not null ? ShaderHeaderFlags.HasDirectOffsets : 0)),
            HeaderLength = (uint)snapshot.HeaderBytes.Length,
            SemanticsLength = (uint)snapshot.InputSemantics.Length,
            DirectOffsetsLength = (uint)(offsets?.Length ?? 0),
        };
        var semantics = MemoryMarshal.AsBytes(snapshot.InputSemantics.AsSpan());
        var offsetBytes = MemoryMarshal.AsBytes((offsets ?? []).AsSpan());
        var start = Unsafe.SizeOf<ShaderHeaderMessage>();
        var payload = new byte[start + snapshot.HeaderBytes.Length + semantics.Length + offsetBytes.Length];
        MemoryMarshal.Write(payload, in header);
        snapshot.HeaderBytes.CopyTo(payload.AsSpan(start));
        semantics.CopyTo(payload.AsSpan(start + snapshot.HeaderBytes.Length));
        offsetBytes.CopyTo(payload.AsSpan(start + snapshot.HeaderBytes.Length + semantics.Length));
        return payload;
    }

    public static ShaderDescriptorSnapshot ShaderSnapshotFromWire(ReadOnlySpan<byte> payload, out ulong codeAddress)
    {
        var header = GpuSplitWire.Read<ShaderHeaderMessage>(payload);
        var start = Unsafe.SizeOf<ShaderHeaderMessage>();
        var expected = (long)start + header.HeaderLength + header.SemanticsLength * 4L + header.DirectOffsetsLength * 2L;
        if (header.HeaderLength != ShaderDescriptorSnapshot.HeaderStructBytes || payload.Length != expected ||
            ((ShaderHeaderFlags)header.Flags & ShaderHeaderFlags.HasDirectOffsets) == 0 && header.DirectOffsetsLength != 0)
        {
            throw new InvalidDataException(
                $"A ShaderHeader record of {payload.Length} bytes says header={header.HeaderLength} semantics={header.SemanticsLength} " +
                $"offsets={header.DirectOffsetsLength} flags=0x{header.Flags:X}; {expected} bytes expected.");
        }

        var tail = payload[start..];
        var headerBytes = tail[..(int)header.HeaderLength].ToArray();
        tail = tail[(int)header.HeaderLength..];
        var semantics = MemoryMarshal.Cast<byte, uint>(tail[..(int)(header.SemanticsLength * 4)]).ToArray();
        tail = tail[(int)(header.SemanticsLength * 4)..];
        var flags = (ShaderHeaderFlags)header.Flags;
        ushort[]? offsets = (flags & ShaderHeaderFlags.HasDirectOffsets) != 0
            ? MemoryMarshal.Cast<byte, ushort>(tail).ToArray()
            : null;
        codeAddress = header.CodeAddress;
        return new ShaderDescriptorSnapshot(
            header.HeaderAddress, header.CodeSizeBytes, header.ScratchDwords, header.InputSemanticsCount, semantics,
            (flags & ShaderHeaderFlags.HasUserData) != 0, header.DirectResourceCount, offsets, headerBytes,
            (flags & ShaderHeaderFlags.UserDataReadable) != 0);
    }

    // A FusedProgram record: a registration carries the captured descriptor values and the entry's SH register pairs;
    // an unregistration (no descriptor) carries only the entry.
    public static byte[] ToWire(ulong entry, ulong entryHeader, ulong continuation, ulong continuationHeader,
        FusedProgramDescriptor? descriptor)
    {
        var registers = descriptor?.EntryShRegisters;
        var header = new FusedProgramMessage
        {
            Entry = entry,
            EntryHeader = entryHeader,
            Continuation = continuation,
            ContinuationHeader = continuationHeader,
        };
        if (descriptor is not null)
        {
            header.OriginalEntryAddress = descriptor.OriginalEntryAddress;
            header.EntrySizeBytes = descriptor.EntrySizeBytes;
            header.ContinuationSizeBytes = descriptor.ContinuationSizeBytes;
            header.ContinuationScratchDwords = descriptor.ContinuationScratchDwords ?? 0;
            header.Flags = (uint)((descriptor.ContinuationScratchDwords is not null ? FusedProgramFlags.HasContinuationScratch : 0) |
                (registers is not null ? FusedProgramFlags.HasEntryShRegisters : 0));
            header.EntryShRegisterCount = (uint)(registers?.Length ?? 0);
        }

        var registerBytes = MemoryMarshal.AsBytes((registers ?? []).AsSpan());
        var payload = new byte[Unsafe.SizeOf<FusedProgramMessage>() + registerBytes.Length];
        MemoryMarshal.Write(payload, in header);
        registerBytes.CopyTo(payload.AsSpan(Unsafe.SizeOf<FusedProgramMessage>()));
        return payload;
    }

    // The registration's descriptor, or null for an unregistration (zero headers).
    public static FusedProgramDescriptor? FusedDescriptorFromWire(ReadOnlySpan<byte> payload, out FusedProgramMessage header)
    {
        header = GpuSplitWire.Read<FusedProgramMessage>(payload);
        var start = Unsafe.SizeOf<FusedProgramMessage>();
        var flags = (FusedProgramFlags)header.Flags;
        if (payload.Length != start + header.EntryShRegisterCount * 4L ||
            (flags & FusedProgramFlags.HasEntryShRegisters) == 0 && header.EntryShRegisterCount != 0)
        {
            throw new InvalidDataException(
                $"A FusedProgram record of {payload.Length} bytes says {header.EntryShRegisterCount} register dwords " +
                $"(flags 0x{header.Flags:X}) follow.");
        }

        if (header.EntryHeader == 0 || header.Continuation == 0 || header.ContinuationHeader == 0)
        {
            return null;
        }

        uint[]? registers = (flags & FusedProgramFlags.HasEntryShRegisters) != 0
            ? MemoryMarshal.Cast<byte, uint>(payload[start..]).ToArray()
            : null;
        return new FusedProgramDescriptor(
            header.EntrySizeBytes,
            header.ContinuationSizeBytes,
            (flags & FusedProgramFlags.HasContinuationScratch) != 0 ? header.ContinuationScratchDwords : null,
            header.OriginalEntryAddress,
            registers);
    }
}
