// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// A take whose resolution read only clean bytes, when the only ownership version that moved since is the GPU write
// records', is decided by the write log alone (MetalRenderHost.TakeWriteLogRecheck): a write recorded over what it read
// refuses it, a write anywhere else leaves it current, without re-testing every answer.
public sealed unsafe partial class MetalClearFoldingTests
{
    private static object ResolveCleanPredicate(MetalRenderHost host)
    {
        var concurrent = (IConcurrentResolveHost)host;
        object ended;
        concurrent.BeginConcurrentResolve();
        try
        {
            Assert.True(host.TryReadCleanGuestWord(PredicateWord, out var word));
            Assert.Equal(0x2222_2222u, word);
        }
        finally
        {
            ended = concurrent.EndConcurrentResolve();
        }

        return ended;
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AWriteElsewhereRecordedAfterAResolutionLeavesItCurrent(bool writeLog)
    {
        if (!RequireDevice()) return;
        var saved = MetalRenderHost.TakeWriteLogRecheck;
        MetalRenderHost.TakeWriteLogRecheck = writeLog;
        try
        {
            using var rig = new Rig(Device.Value);
            var host = rig.Host;
            rig.WriteBacking32(PredicateWord, 0x2222_2222);
            var assumptions = ResolveCleanPredicate(host);
            var concurrent = (IConcurrentResolveHost)host;
            try
            {
                Assert.False(((MetalRenderHost.ConcurrentAssumptions)assumptions).ReliesOnOwned);
                _ = host.FormatTakeRecheckCounters();
                host.NoteGuestMemoryWrite(PredicateWord + 0x20000, sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);

                Assert.True(concurrent.IsStillCurrent(assumptions));
                var counters = host.FormatTakeRecheckCounters();
                Assert.Contains(writeLog ? "write_log_only=1," : "write_log_only=0,", counters);
                Assert.Contains(writeLog ? "moved=[]" : "moved=[4:1]", counters);
            }
            finally
            {
                concurrent.ReleaseAssumptions(assumptions);
            }
        }
        finally
        {
            MetalRenderHost.TakeWriteLogRecheck = saved;
        }
    }

    // The write log decides only when nothing but the GPU write records moved: a write over the bytes read refuses the
    // take with or without the shortcut, before any re-test.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AWriteOverTheBytesReadRecordedAfterAResolutionRefusesIt(bool writeLog)
    {
        if (!RequireDevice()) return;
        var saved = MetalRenderHost.TakeWriteLogRecheck;
        MetalRenderHost.TakeWriteLogRecheck = writeLog;
        try
        {
            using var rig = new Rig(Device.Value);
            var host = rig.Host;
            rig.WriteBacking32(PredicateWord, 0x2222_2222);
            var assumptions = ResolveCleanPredicate(host);
            var concurrent = (IConcurrentResolveHost)host;
            try
            {
                host.NoteGuestMemoryWrite(PredicateWord + 0x20000, sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
                host.NoteGuestMemoryWrite(PredicateWord, sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);

                Assert.False(concurrent.IsStillCurrent(assumptions));
                Assert.False(concurrent.IsStillCurrentAcrossDispatches(assumptions));
            }
            finally
            {
                concurrent.ReleaseAssumptions(assumptions);
            }
        }
        finally
        {
            MetalRenderHost.TakeWriteLogRecheck = saved;
        }
    }
}
