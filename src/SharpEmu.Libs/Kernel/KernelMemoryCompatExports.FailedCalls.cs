// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Globalization;
using System.Text;
using SharpEmu.HLE;

namespace SharpEmu.Libs.Kernel;

// A title's allocator rarely says why it gave up: the memory call that failed can be minutes before the crash, or be
// the last thing before the title ends itself. Every failed call leaves one line with what it asked for, what is
// mapped around the address and what is left of the budgets.
public static partial class KernelMemoryCompatExports
{
    // A title may walk its address space until a query fails, or probe for free memory: each call site reports its
    // first three failures and then every tenth, hundredth and so on.
    private const int FailedCallsReportedInFull = 3;
    private const int FailedCallSitesMax = 256;
    private static readonly string[] FailedCallRegisters = ["rdi", "rsi", "rdx", "rcx", "r8", "r9"];
    private static readonly ConcurrentDictionary<(string Call, ulong ReturnAddress, int Result), int> _failedCalls = new();

    /// <summary>Where the lines go; tests replace it.</summary>
    internal static Action<string> FailedMemoryCallOutput { get; set; } = Console.Error.WriteLine;

    internal static void ResetFailedMemoryCallsForTests() => _failedCalls.Clear();

    private static int NoteMemoryCall(CpuContext ctx, string call, int arguments, int result, ulong address) =>
        result == 0 ? 0 : ReportFailedMemoryCall(ctx, call, arguments, result, address);

    // For a call whose address argument is an in/out pointer.
    private static int NoteMemoryCallAt(CpuContext ctx, string call, int arguments, int result, ulong pointer)
    {
        if (result == 0)
            return 0;
        return ReportFailedMemoryCall(ctx, call, arguments, result,
            pointer != 0 && ctx.TryReadUInt64(pointer, out var requested) ? requested : 0);
    }

    private static int ReportFailedMemoryCall(CpuContext ctx, string call, int arguments, int result, ulong address)
    {
        _ = ctx.TryReadUInt64(ctx[CpuRegister.Rsp], out var returnAddress);
        var site = (call, returnAddress, result);
        if (_failedCalls.Count >= FailedCallSitesMax && !_failedCalls.ContainsKey(site))
            return result;
        var count = _failedCalls.AddOrUpdate(site, 1, static (_, seen) => seen + 1);
        if (count > FailedCallsReportedInFull && !IsPowerOfTen(count))
            return result;

        var line = new StringBuilder();
        var culture = CultureInfo.InvariantCulture;
        line.Append(culture, $"[LOADER][WARN] {call}(");
        for (var index = 0; index < arguments; index++)
            line.Append(culture, $"{(index == 0 ? "" : ", ")}{FailedCallRegisters[index]}=0x{FailedCallArgument(ctx, index):X}");
        line.Append(culture, $") failed with 0x{result:X8}, failure {count} at 0x{returnAddress:X}, thread ");
        line.Append(KernelPthreadState.DescribeThreadHandle(KernelPthreadState.GetCurrentThreadHandle()));
        lock (_memoryGate)
        {
            if (address != 0)
                DescribeSurroundingsLocked(line, address);
            line.Append(culture, $"; free: direct 0x{_directAllocations.AvailableBytes:X} of 0x{_directMemoryBudget:X}, ");
            line.Append(culture, $"flexible 0x{_flexibleBacking.Available:X} of 0x{_flexibleMemoryBudget:X}, pool 0x{_poolFreeBytes:X}");
        }
        FailedMemoryCallOutput(line.ToString());
        return result;
    }

    private static ulong FailedCallArgument(CpuContext ctx, int index) => index switch
    {
        0 => ctx[CpuRegister.Rdi],
        1 => ctx[CpuRegister.Rsi],
        2 => ctx[CpuRegister.Rdx],
        3 => ctx[CpuRegister.Rcx],
        4 => ctx[CpuRegister.R8],
        _ => ctx[CpuRegister.R9],
    };

    private static bool IsPowerOfTen(int value)
    {
        while (value >= 10 && value % 10 == 0)
            value /= 10;
        return value == 1;
    }

    // The range that holds the address, or the ranges on both sides of the hole it is in.
    private static void DescribeSurroundingsLocked(StringBuilder line, ulong address)
    {
        var translated = GuestVaHole.Translate(address);
        line.Append(CultureInfo.InvariantCulture, $"; 0x{translated:X} is ");
        if (TryResolveVirtualRangeLocked(translated, findNext: false, out var range))
        {
            line.Append("in ");
            AppendRange(line, range);
            return;
        }

        line.Append("not mapped, after ");
        if (_mappedRegions.TryFindAtOrBelow(translated, out var below) &&
            TryResolveVirtualRangeLocked(below.Address, findNext: false, out range))
            AppendRange(line, range);
        else
            line.Append("nothing");
        line.Append(" and before ");
        if (_mappedRegions.TryFindAtOrAbove(translated, out var above) &&
            TryResolveVirtualRangeLocked(above.Address, findNext: false, out range))
            AppendRange(line, range);
        else
            line.Append("nothing");
    }

    private static void AppendRange(StringBuilder line, VirtualRange range)
    {
        var region = range.Region;
        var kind = region.IsStack ? "stack" : region.IsHost ? "module or runtime" : region.IsPooled ? "pool"
            : region.IsJit ? "jit" : region.IsDirect ? "direct" : region.IsFlexible ? "flexible" : "";
        line.Append(CultureInfo.InvariantCulture,
            $"{(region.IsReserved ? "reserved " : "")}{kind}{(kind.Length == 0 ? "" : " ")}[0x{range.Start:X}, 0x{range.End:X})");
    }
}
