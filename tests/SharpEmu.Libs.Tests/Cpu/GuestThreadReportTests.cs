// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Cpu.Native;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

public sealed class GuestThreadReportTests
{
    private static GuestThreadReport.Entry Worker(string name) =>
        new(name, "blocked (semaphore)", "scePthreadCondWait(rdi=0x1, rsi=0x2)", "app+0x10 < app+0x20");

    [Fact]
    public void ThreadsInTheSamePlaceShareALineAndLoneOnesComeFirst()
    {
        var lines = GuestThreadReport.Lines(
            [Worker("'w0'"), Worker("'w1'"), new("main", "first thread", "sceKernelWaitEventFlag(rdi=0x190, rsi=0x1)", "app+0x30"), Worker("'w2'"), Worker("'w3'")],
            maxLines: 10).ToArray();

        Assert.Equal(
            [
                "main: first thread, last call sceKernelWaitEventFlag(rdi=0x190, rsi=0x1) from app+0x30",
                "4 threads ('w0', 'w1', 'w2', ...): blocked (semaphore), last call scePthreadCondWait(rdi=0x1, rsi=0x2) from app+0x10 < app+0x20",
            ],
            lines);
    }

    [Fact]
    public void ALongListSaysHowMuchItLeavesOut()
    {
        var entries = Enumerable.Range(0, 5).Select(static index => new GuestThreadReport.Entry($"'t{index}'", "running", $"call{index}", string.Empty));

        var lines = GuestThreadReport.Lines(entries, maxLines: 3).ToArray();

        Assert.Equal(4, lines.Length);
        Assert.Equal("'t0': running, last call call0", lines[0]);
        Assert.Equal("and 2 more threads in 2 places", lines[3]);
    }
}
