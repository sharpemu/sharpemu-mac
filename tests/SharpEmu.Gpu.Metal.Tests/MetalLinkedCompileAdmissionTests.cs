// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.VideoOut;
using SharpEmu.Logging;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// The background linked prewarm's admission over a fake memory reading: a compile the admission defers waits and runs once
// memory allows, the deferral is logged, a stopping prewarm abandons the wait, and on a reading without a free commit (what
// macOS reports) one background linked compile runs at a time.
public sealed class MetalLinkedCompileAdmissionTests
{
    private const long GiB = 1L << 30;
    private const long MiB = 1L << 20;
    private static readonly TimeSpan Patience = TimeSpan.FromSeconds(10);

    [Fact]
    public void ADeferredCompileRunsOnceMemoryAllows()
    {
        // 5 GiB free commit: a 1 MiB source (0.68 GiB estimate) plus the 4 GiB margin fits once, not twice.
        var commit = 5 * GiB;
        var lines = new List<string>();
        var gate = new MetalLinkedCompileAdmission(
            new LinkedCompileAdmission(() => new(Interlocked.Read(ref commit), 16 * GiB, 24 * GiB)),
            TimeSpan.FromMilliseconds(5),
            line => { lock (lines) lines.Add(line); });

        Assert.True(gate.WaitForAdmission(1, MiB, static () => false));
        var ran = 0;
        var second = new Thread(() =>
        {
            using var ticket = gate.Enter(2, MiB, static () => false);
            if (ticket.Entered)
            {
                Interlocked.Increment(ref ran);
            }
        });
        second.Start();

        Assert.True(SpinWait.SpinUntil(() => gate.Deferred == 1, Patience));
        Thread.Sleep(50);
        Assert.Equal(0, Volatile.Read(ref ran));
        lock (lines)
        {
            Assert.Contains(lines, line => line.Contains("deferred: hash=0x0000000000000002", StringComparison.Ordinal));
        }

        // More free memory: the second is admitted beside the first, which has not been released.
        Interlocked.Exchange(ref commit, 12 * GiB);
        Assert.True(second.Join(Patience));
        Assert.Equal(1, Volatile.Read(ref ran));
        gate.Release(MiB);
    }

    [Fact]
    public void AStoppingPrewarmAbandonsTheWaitWithNothingAdmitted()
    {
        var admission = new LinkedCompileAdmission(() => new(1 * GiB, 16 * GiB, 24 * GiB));
        var gate = new MetalLinkedCompileAdmission(admission, TimeSpan.FromMilliseconds(5), static _ => { });
        var stopping = false;
        var waiter = new Thread(() => Assert.False(gate.Enter(3, MiB, () => Volatile.Read(ref stopping)).Entered));
        waiter.Start();
        Assert.True(SpinWait.SpinUntil(() => gate.Deferred == 1, Patience));
        Volatile.Write(ref stopping, true);
        Assert.True(waiter.Join(Patience));
        // Nothing was reserved: with the commit unreadable one compile is admitted at once.
        var unreadable = new LinkedCompileAdmission(() => new(-1, -1, -1));
        Assert.Equal(LinkedCompileAdmission.Result.Admitted, unreadable.Admit(MiB, out _, out var reserved, LinkedCompileAdmission.Source.BackgroundPrewarm));
        Assert.Equal(0, reserved);
    }

    // What HostSystemInfo reports on macOS: no free commit (-1), the free + file-backed RAM and the physical size.
    [Fact]
    public void WithoutAFreeCommitOneBackgroundLinkedCompileRunsAtATime()
    {
        var gate = new MetalLinkedCompileAdmission(
            new LinkedCompileAdmission(() => new(-1, 8 * GiB, 24 * GiB)), TimeSpan.FromMilliseconds(5), static _ => { });

        var first = gate.Enter(4, 64, static () => false);
        Assert.True(first.Entered);
        var second = Task.Run(() =>
        {
            using var ticket = gate.Enter(5, 64, static () => false);
            return ticket.Entered;
        });
        Assert.True(SpinWait.SpinUntil(() => gate.Deferred == 1, Patience));
        Assert.False(second.IsCompleted);
        first.Dispose();
        Assert.True(second.Wait(Patience));
        Assert.True(second.Result);
    }

    // The process's admission reads upstream's host memory reading; on macOS that has no free commit.
    [Fact]
    public void OnMacOsTheHostReadingHasNoFreeCommit()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var memory = HostSystemInfo.GetMemoryAvailability();
        Assert.Equal(-1, memory.AvailableCommitBytes);
        Assert.True(memory.TotalPhysicalBytes > 0);
    }
}
