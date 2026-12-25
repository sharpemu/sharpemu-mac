// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.GpuSplit.Tests;

// A graphics submission's root buffer crosses the split as the guest submitted it (SubmitCapture), so the GPU process
// walks the copy and not guest memory the guest may be recording into again.
[Collection(SplitCollection.Name)]
public sealed class SplitSubmitCopyTests(ITestOutputHelper output)
{
    private const ulong Root = 0x7_0000_0000;

    private sealed class ByteMemory(ulong baseAddress, byte[] bytes) : ICpuMemory
    {
        public int Reads;

        public bool TryRead(ulong virtualAddress, Span<byte> destination)
        {
            Reads++;
            if (virtualAddress < baseAddress || virtualAddress - baseAddress + (ulong)destination.Length > (ulong)bytes.Length)
                return false;
            bytes.AsSpan((int)(virtualAddress - baseAddress), destination.Length).CopyTo(destination);
            return true;
        }

        public bool TryWrite(ulong virtualAddress, ReadOnlySpan<byte> source) => false;
    }

    private static byte[] Words(int dwords)
    {
        var bytes = new byte[dwords * sizeof(uint)];
        for (var index = 0; index < dwords; index++)
            BitConverter.TryWriteBytes(bytes.AsSpan(index * sizeof(uint)), 0xC0001000u + (uint)index);
        return bytes;
    }

    // The copy a submission brought (Libs' SubmittedCommandBuffer is internal to Libs and its tests).
    private static (byte[] Bytes, bool PacketsOnly) Copy(object? payload)
    {
        Assert.NotNull(payload);
        var type = payload!.GetType();
        Assert.Equal("SubmittedCommandBuffer", type.Name);
        var commands = (byte[])type.GetProperty("Commands")!.GetValue(payload)!;
        var length = (int)type.GetProperty("Length")!.GetValue(payload)!;
        Assert.True((bool)type.GetProperty("Pooled")!.GetValue(payload)!);
        return (commands.AsSpan(0, length).ToArray(), (bool)type.GetProperty("PacketsOnly")!.GetValue(payload)!);
    }

    private static object? Submit(InProcessSplit split, ICpuMemory? memory, uint queue, uint dwords, ulong id)
    {
        var before = split.Backend.SubmissionPayloads.Count;
        split.Session.Backend.SubmitCommandStream(memory!, queue, Root, dwords, id, null);
        Wait.Until(() => split.Backend.SubmissionPayloads.Count > before, "the submission in the GPU process");
        return split.Backend.SubmissionPayloads.ToArray()[before];
    }

    // One record (9267 dwords, the Astro Bot buffer) and several (500 000 dwords, past one ring record and the whole
    // ring): the GPU process gets every byte, as a packets-only copy, and later guest stores do not reach it.
    [MacOSTheory]
    [InlineData(9267)]
    [InlineData(500_000)]
    public void AGraphicsRootCrossesAsItWasSubmitted(int dwords)
    {
        using var split = new InProcessSplit();
        var bytes = Words(dwords);
        var expected = bytes.ToArray();
        var memory = new ByteMemory(Root, bytes);

        var payload = Submit(split, memory, 0, (uint)dwords, 41);
        Array.Clear(bytes);

        var (copied, packetsOnly) = Copy(payload);
        Assert.True(packetsOnly);
        Assert.Equal(expected, copied);
    }

    // A compute root crosses as the guest submitted it while constants are read ahead (SHARPEMU_METAL_V2_CONSTANT_READS=1),
    // and without a copy otherwise. An empty root never brings one.
    [MacOSTheory]
    [InlineData(0)]
    [InlineData(1)]
    public void AComputeRootBringsACopyOnlyWhileConstantsAreReadAhead(int constantReads)
    {
        var before = LiveSwitches.ConstantReads.Value;
        LiveSwitches.ConstantReads.SetNow(constantReads);
        try
        {
            using var split = new InProcessSplit();
            var bytes = Words(16);
            var expected = (byte[])bytes.Clone();
            var memory = new ByteMemory(Root, bytes);

            var payload = Submit(split, memory, 0x20, 16, 1);
            Array.Clear(bytes);
            if (constantReads == 0)
            {
                Assert.Null(payload);
                Assert.Equal(0, memory.Reads);
            }
            else
            {
                var (copied, packetsOnly) = Copy(payload);
                Assert.True(packetsOnly);
                Assert.Equal(expected, copied);
            }

            var reads = memory.Reads;
            Assert.Null(Submit(split, memory, 0, 0, 2));
            Assert.Equal(reads, memory.Reads);
        }
        finally
        {
            LiveSwitches.ConstantReads.SetNow(before);
        }
    }

    // A root A cannot read crosses without a copy; the refusal is counted, and the next submission's copy still arrives.
    [MacOSFact]
    public void AnUnreadableRootIsCountedAndTheNextCopyStillArrives()
    {
        using var split = new InProcessSplit();
        var refusals = SubmitCapture.Refusals;

        Assert.Null(Submit(split, new ByteMemory(Root, Words(4)), 0, 16, 1));
        Assert.Equal(refusals + 1, SubmitCapture.Refusals);

        var payload = Submit(split, new ByteMemory(Root, Words(16)), 0, 16, 2);
        Assert.Equal(Words(16), Copy(payload).Bytes);
    }

    // What a submit costs in process A: bytes copied (once, guest memory into the ring) and time per submit, the ring
    // drained between submits (the A call alone), and back to back (bounded by B taking the copies off the ring).
    // SHARPEMU_GPU_SUBMIT_CAPTURE=0 gives the cost without the copy.
    [MacOSTheory]
    [InlineData(9267, 200)]
    [InlineData(500_000, 20)]
    public void SubmitCost(int dwords, int submits)
    {
        using var split = new InProcessSplit();
        var memory = new ByteMemory(Root, Words(dwords));
        _ = Submit(split, memory, 0, (uint)dwords, 0);
        var alone = new double[submits];
        for (var index = 1; index <= submits; index++)
        {
            var start = Stopwatch.GetTimestamp();
            split.Session.Backend.SubmitCommandStream(memory, 0, Root, (uint)dwords, (ulong)index, null);
            alone[index - 1] = Stopwatch.GetElapsedTime(start).TotalMicroseconds;
            Wait.Until(() => split.Backend.SubmissionPayloads.Count == index + 1, "the submission in the GPU process");
        }

        var watch = Stopwatch.StartNew();
        for (var index = 1; index <= submits; index++)
            split.Session.Backend.SubmitCommandStream(memory, 0, Root, (uint)dwords, (ulong)(submits + index), null);
        Wait.Until(() => split.Backend.SubmissionPayloads.Count == 2 * submits + 1, "every submission in the GPU process");
        var backToBack = watch.Elapsed;
        Array.Sort(alone);
        output.WriteLine(
            $"[SUBMIT-COPY] enabled={SubmitCapture.Enabled} dwords={dwords} bytes_copied_per_submit={(SubmitCapture.Enabled ? dwords * sizeof(uint) : 0)} " +
            $"submits={submits} a_call_us_median={alone[submits / 2]:F1} p90={alone[submits * 9 / 10]:F1} min={alone[0]:F1} back_to_back_a_to_b_us={backToBack.TotalMicroseconds / submits:F1}");
    }
}
