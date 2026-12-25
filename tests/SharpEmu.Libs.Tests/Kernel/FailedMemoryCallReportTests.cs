// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using Xunit;

namespace SharpEmu.Libs.Tests.Kernel;

// A memory call that fails says what was asked for, what is around the address and what is left of the budgets.
[Collection(KernelMemoryCompatStateCollection.Name)]
public sealed class FailedMemoryCallReportTests : IDisposable
{
    private const ulong Page = 0x4000;
    private const ulong ReturnAddress = 0x8_0118_5429;
    private readonly Action<string> _output = KernelMemoryCompatExports.FailedMemoryCallOutput;
    private readonly List<string> _lines = [];
    private readonly BackedKernelMemory _test = new();

    public FailedMemoryCallReportTests()
    {
        KernelMemoryCompatExports.ResetFailedMemoryCallsForTests();
        KernelMemoryCompatExports.FailedMemoryCallOutput = line =>
        {
            lock (_lines)
                _lines.Add(line);
        };
        var stack = _test.Output + 0x800;
        Assert.True(_test.Context.TryWriteUInt64(stack, ReturnAddress));
        _test.Context[CpuRegister.Rsp] = stack;
    }

    public void Dispose()
    {
        KernelMemoryCompatExports.FailedMemoryCallOutput = _output;
        KernelMemoryCompatExports.ResetFailedMemoryCallsForTests();
        _test.Dispose();
    }

    [Fact]
    public void AQueryPastAReservationNamesTheReservation()
    {
        var table = _test.Reserve(4 * Page);
        Query(table);
        Assert.Empty(_lines);

        Query(table + 4 * Page);

        var line = Assert.Single(_lines);
        Assert.Contains($"sceKernelVirtualQuery(rdi=0x{table + 4 * Page:X}, rsi=0x0, rdx=0x{_test.Output + 0x100:X}, rcx=0x48) failed with 0x8002000D", line);
        Assert.Contains($"at 0x{ReturnAddress:X}", line);
        Assert.Contains($"0x{table + 4 * Page:X} is not mapped, after reserved [0x{table:X}, 0x{table + 4 * Page:X})", line);
        Assert.Contains("free: direct 0x", line);
    }

    [Fact]
    public void AFlexibleMapPastTheBudgetShowsWhatIsLeft()
    {
        KernelMemoryCompatExports.ConfigureTitleMemory(_test.Memory, TitleMemoryBudget.ForPs5(2UL << 20));
        var context = _test.Context;
        Assert.True(context.TryWriteUInt64(_test.Output, 0));
        context[CpuRegister.Rdi] = _test.Output;
        context[CpuRegister.Rsi] = 4UL << 20;
        context[CpuRegister.Rdx] = 0x33;
        context[CpuRegister.Rcx] = 0;

        Assert.Equal(unchecked((int)0x8002000C), KernelMemoryCompatExports.KernelMapFlexibleMemory(context));

        var line = Assert.Single(_lines);
        Assert.Contains("sceKernelMapFlexibleMemory(", line);
        Assert.Contains("failed with 0x8002000C", line);
        Assert.Contains("flexible 0x200000 of 0x200000", line);
    }

    [Fact]
    public void ACallSiteThatKeepsFailingIsReportedLessAndLess()
    {
        var hole = _test.Reserve(Page) + Page;
        for (var index = 0; index < 1000; index++)
            Query(hole);

        // Failures 1, 2, 3, 10, 100 and 1000.
        Assert.Equal(6, _lines.Count);
        Assert.Contains("failure 1000 at", _lines[^1]);
    }

    private void Query(ulong address)
    {
        _test.Context[CpuRegister.Rdi] = address;
        _test.Context[CpuRegister.Rsi] = 0;
        _test.Context[CpuRegister.Rdx] = _test.Output + 0x100;
        _test.Context[CpuRegister.Rcx] = 0x48;
        _ = KernelMemoryCompatExports.KernelVirtualQuery(_test.Context);
    }
}
