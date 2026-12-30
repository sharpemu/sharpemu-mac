// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using SharpEmu.Libs.Gpu.FrameState;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.ShaderCompiler;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.FrameState;

/// <summary>The bytes of a recording: recordings made long ago have to stay readable (docs/macos/frame-replay.md).</summary>
public sealed class FrameRecordingMessagesTests
{
    // As the last protocol between two processes had them. Another size here means that every existing recording is misread.
    [Fact]
    public void TheLayoutsNeverChange()
    {
        Assert.Equal(48, Unsafe.SizeOf<FrameSubmission>());
        Assert.Equal(16, Unsafe.SizeOf<FrameSubmissionBytes>());
        Assert.Equal(40, Unsafe.SizeOf<FrameFlipRequest>());
        Assert.Equal(24, Unsafe.SizeOf<FrameTessellationRings>());
        Assert.Equal(16, Unsafe.SizeOf<FrameBoundaryWait>());
        Assert.Equal(24, Unsafe.SizeOf<FrameResidencyRange>());
        Assert.Equal(32, Unsafe.SizeOf<FrameReserveFlip>());
        Assert.Equal(48, Unsafe.SizeOf<FrameDisplayBuffer>());
        Assert.Equal(64, Unsafe.SizeOf<FrameReservedFlip>());
        Assert.Equal(16, Unsafe.SizeOf<FrameFindAgcFlip>());
        Assert.Equal(32, Unsafe.SizeOf<FrameReleasedAgcFlip>());
        Assert.Equal(24, Unsafe.SizeOf<FrameWriteReach>());
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AProgramsHeaderComesBackAsItWas(bool offsets)
    {
        var header = new byte[ShaderDescriptorSnapshot.HeaderStructBytes];
        new System.Random(1).NextBytes(header);
        var from = new ShaderDescriptorSnapshot(0x1234_5678_9000, 0x400, 7, 3, [1, 2, uint.MaxValue], true, 2, offsets ? [5, ushort.MaxValue] : null, header, false);

        var bytes = FrameRecordingMessages.WriteShader(0xAB00, from);
        var to = FrameRecordingMessages.ReadShader(bytes, out var code);

        Assert.Equal(0xAB00UL, code);
        Assert.Equal((from.HeaderAddress, from.CodeSizeBytes, from.ScratchDwords, from.InputSemanticsCount, from.DirectResourceCount),
            (to.HeaderAddress, to.CodeSizeBytes, to.ScratchDwords, to.InputSemanticsCount, to.DirectResourceCount));
        Assert.Equal((true, false), (to.HasUserData, to.UserDataReadable));
        Assert.Equal(from.InputSemantics, to.InputSemantics);
        Assert.Equal(from.DirectResourceOffsets, to.DirectResourceOffsets);
        Assert.Equal(from.HeaderBytes, to.HeaderBytes);
        Assert.Throws<InvalidDataException>(() => FrameRecordingMessages.ReadShader(bytes.AsSpan(0, bytes.Length - 1), out _));
    }

    [Fact]
    public void AFusedProgramComesBackAsItWas()
    {
        var from = new FusedProgramDescriptor(0x100, 0x200, 4, 0x9000, [8, 9]);
        var bytes = FrameRecordingMessages.WriteFusedProgram(1, 2, 3, 4, from);
        var to = FrameRecordingMessages.ReadFusedProgram(bytes, out var entry, out var entryHeader, out var continuation, out var continuationHeader);
        Assert.Equal((1UL, 2UL, 3UL, 4UL), (entry, entryHeader, continuation, continuationHeader));
        Assert.NotNull(to);
        Assert.Equal((from.EntrySizeBytes, from.ContinuationSizeBytes, from.ContinuationScratchDwords, from.OriginalEntryAddress),
            (to.EntrySizeBytes, to.ContinuationSizeBytes, to.ContinuationScratchDwords, to.OriginalEntryAddress));
        Assert.Equal(from.EntryShRegisters, to.EntryShRegisters);
        Assert.Null(FrameRecordingMessages.ReadFusedProgram(FrameRecordingMessages.WriteFusedProgram(5, 0, 0, 0, null), out entry, out _, out _, out _));
        Assert.Equal(5UL, entry);
        Assert.Throws<InvalidDataException>(() => FrameRecordingMessages.ReadFusedProgram(bytes.AsSpan(0, bytes.Length - 4), out _, out _, out _, out _));
    }

    [Fact]
    public void TheDisplayTableHoldsTheReleaseOrder() =>
        Assert.Equal(77UL, FrameRecordingMessages.EopOrderOf(FrameRecordingMessages.DisplayTableOf(77)));

    [Fact]
    public void ALongLabelIsLookedAtByItsEnd() =>
        Assert.Equal((0, 0, 92), (FrameRecordingFiles.LabelStart(8), FrameRecordingFiles.LabelStart(64), FrameRecordingFiles.LabelStart(100)));
}
