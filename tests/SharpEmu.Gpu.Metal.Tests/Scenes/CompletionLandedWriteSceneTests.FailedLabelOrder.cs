// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

public sealed partial class CompletionLandedWriteSceneTests
{
    // A failed submission F carries a completion-landed store, and a later submission G signals the event past F before
    // F's handler has run: F's store lands with the event, not as released work. It is still a failed submission's store:
    // the handler's failure carries it to the worker, which counts it once and reports it.
    [Fact]
    public void AFailedSubmissionsStoreThatLandedBeforeItsHandlerRanIsCountedOnce()
    {
        using var rig = CreateRig(gpuLabels: false);
        if (rig is null) return;
        var host = rig.Host;
        var queue = host.Completions;
        var word = rig.Memory.Allocate(64);
        var scratch = rig.Memory.Allocate(256, 256);
        var scratch2 = rig.Memory.Allocate(256, 256);
        rig.Memory.Write<uint>(word, [0x0BAD0BAD]);
        rig.Memory.Write(scratch, new byte[256]);
        rig.Memory.Write(scratch2, new byte[256]);
        rig.Drain();
        var savedErrors = host.ErrorLines;
        var errors = new StringWriter();
        host.ErrorLines = errors;
        _ = host.TakeFailedSubmissionStores();
        long countedBeforeHandler;
        ulong failing, later;
        try
        {
            OpenBuffer(rig);
            host.FillGuestMemory(scratch, 256, 0x5EED5EEDu, allowHost: false);
            failing = host.SubmissionSerial;
            host.SubmissionFailureInjection = serial => serial == failing ? MetalCompletionQueue.OutOfMemoryErrorCode : 0;
            host.RecordCommandProcessorWrite(word, BitConverter.GetBytes(0xBBBBBBBBu), "WRITE_DATA");
            host.FlushCommandBuffer();
            host.SubmissionFailureInjection = null;

            host.FillGuestMemory(scratch2, 256, 0x5EED5EEDu, allowHost: false);
            later = host.SubmissionSerial;
            Assert.True(later > failing, $"later={later} failing={failing}");
            host.FlushCommandBuffer();
            Assert.True(Task.Run(() => queue.WaitFor(later)).Wait(10_000), "the later submission's completion did not run");
            countedBeforeHandler = host.TakeFailedSubmissionStores();

            Task.Run(() => queue.RecordFinished(failing, MetalCompletionQueue.OutOfMemoryErrorCode, "injected: out of memory")).Wait();
            host.PollGpuCompletions();
            host.PollGpuCompletions();
        }
        finally
        {
            host.SubmissionFailureInjection = null;
            host.ErrorLines = savedErrors;
        }

        rig.Drain();
        var stores = host.TakeFailedSubmissionStores();
        Output.WriteLine($"failing={failing} later={later} countedBeforeHandler={countedBeforeHandler} stores={stores} errors={errors}");
        Assert.Equal(0xBBBBBBBBu, Words32(rig.Memory.ReadRaw(word, 4))[0]);
        Assert.Equal(0L, countedBeforeHandler);
        Assert.Equal(1L, stores);
        Assert.Contains("A submission that carries command-processor stores failed", errors.ToString());
        Assert.Empty(rig.Fatals);
    }
}
