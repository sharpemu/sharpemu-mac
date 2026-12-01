// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using Iced.Intel;
using SharpEmu.Core.Loader;
using SharpEmu.Core.Memory;
using SharpEmu.HLE;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Libs.Tests.Loader;

/// <summary>
/// The function boundaries the red-zone and spin-nap passes share, and the bound on their jump-table analysis.
/// The images model an executable whose <c>.eh_frame_hdr</c> lists only its first function (three Unreal titles
/// list one entry per 7 KB of code or less): many small switch functions, all called from the first, and one
/// spin loop. Taken as one function, the span holds thousands of unresolvable switches, and resolving each walks
/// the whole span: before the shared map the spin pass did not finish this image within the time limit.
/// </summary>
[Collection(GuestRedZonePatcherCollection.Name)]
public sealed unsafe class LoaderFunctionMapTests
{
    private const int Switches = 3000;
    private const ulong ImageSize = 0x40000;
    private const ulong UnwindTableOffset = 0x3F000;
    private const ulong ManagedImageBase = 0x8_0000_0000;
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(20);

    [Fact]
    public void ASparseUnwindTableStillYieldsEveryCalledFunction()
    {
        var (code, _) = AssembleCalledSwitches();
        var (memory, headers) = MapManaged(code);

        var map = GuestRedZonePatcher.BuildFunctionMap(memory, headers, ManagedImageBase);

        Assert.NotNull(map);
        Assert.Equal(1, map.UnwindStarts);
        Assert.Equal(Switches + 1, map.CallTargets);
        Assert.Equal(Switches + 2, map.Total);
    }

    [Fact]
    public void TheSpinScanOfASparseTableFinishesWithTheSpinSite()
    {
        var (code, _) = AssembleCalledSwitches();
        var (memory, headers) = MapManaged(code);

        var result = RunWithin(() =>
        {
            var scan = GuestRedZonePatcher.ScanSpinSitesForTest(memory, headers, ManagedImageBase, null, out var sites);
            return (scan, sites);
        });

        Assert.Equal(1, result.scan.Functions);
        Assert.Equal(1, result.scan.PauseSites);
        Assert.Equal(1, result.sites);
        Assert.Equal(0, result.scan.JumpTableBudgetRefusals);
    }

    // No call splits this span: only the work budget bounds it. The function counts as having an unresolved
    // switch, so the pause (which would need the next instructions) is refused, and the pass says why.
    [Fact]
    public void TheJumpTableBudgetBoundsOneHugeFunction()
    {
        var code = AssembleFallThroughSwitches();
        var (memory, headers) = MapManaged(code);

        var result = RunWithin(() =>
        {
            var scan = GuestRedZonePatcher.ScanSpinSitesForTest(memory, headers, ManagedImageBase, null, out var sites);
            return (scan, sites);
        });

        Assert.Equal(1, result.scan.Functions);
        Assert.Equal(1, result.scan.PauseSites);
        Assert.Equal(0, result.sites);
        Assert.Equal(1, result.scan.UnrelocatableSites);
        Assert.Equal(1, result.scan.JumpTableBudgetRefusals);
    }

    [Fact]
    public void TheBudgetChargesWholeFunctionVisits()
    {
        var budget = GuestRedZonePatcher.AnalysisBudget.ForFunction(10);
        var limit = GuestRedZonePatcher.JumpTableWorkFloor + 10L * GuestRedZonePatcher.JumpTableWorkPerInstruction;
        Assert.True(budget.TryCharge((int)(limit - 10)));
        Assert.True(budget.TryCharge(10));
        Assert.Equal(limit, budget.Used);
        Assert.False(budget.Exhausted);
        Assert.False(budget.TryCharge(1));
        Assert.True(budget.Exhausted);
        Assert.False(budget.TryCharge(0));
    }

    // The red-zone progress counts the call targets the scan adds to the unwind entries, so it never passes 100%
    // (a tester's log read 205979/17194 (1197%)).
    [Fact]
    public void RedZoneProgressCountsAgainstTheWholeFunctionMap()
    {
        var (code, _) = AssembleCalledSwitches();
        var (memory, headers) = MapManaged(code);
        var log = new StringWriter();
        var total = 0;

        _ = GuestRedZonePatcher.ScanRedZoneSitesForTest(memory, headers, ManagedImageBase, null, map =>
        {
            total = map.Total;
            return new GuestRedZonePatcher.Progress("test red-zone scan", map.Total, TimeSpan.Zero, log);
        });

        var reports = Regex.Matches(log.ToString(), @"test red-zone scan: (\d+)/(\d+) \((\d+)%\)");
        Assert.Equal(Switches + 2, total);
        Assert.NotEmpty(reports);
        Assert.All(reports, report =>
        {
            Assert.Equal(total, int.Parse(report.Groups[2].Value));
            Assert.True(int.Parse(report.Groups[1].Value) < total);
            Assert.InRange(int.Parse(report.Groups[3].Value), 0, 100);
        });
        Assert.Equal(total - 1, reports.Max(report => int.Parse(report.Groups[1].Value)));
    }

    [Fact]
    public void ThePatchedSparseImageNapsItsSpinLoopAndLogsTheTime()
    {
        if (RuntimeInformation.ProcessArchitecture != Architecture.X64)
            return;

        var (code, spinOffset) = AssembleCalledSwitches();
        using var image = NativeImage.Create(code);
        var probe = SpinNapRuntime.EnsureProbeBytes(1_000_000_000);

        var (result, log) = CaptureError(() => RunWithin(() =>
            GuestRedZonePatcher.PatchSpinLoops(image.Memory, image.Memory, image.Headers, image.Base, ImageSize, probe, "sparse")));

        Assert.Equal(1, result.PatchedSites);
        Assert.Matches(@"\[LOADER\] sparse spin-nap: functions=1 pause_sites=1 patched=1 failed=0 .* ms=\d+([.,]\d)?\.", log);
        Assert.Equal(0x11223344u, ((delegate* unmanaged<uint>)(image.Base + spinOffset))());
    }

    [Fact]
    public void TheSpinPassLogsItsTimeWhenThereIsNothingToPatch()
    {
        if (RuntimeInformation.ProcessArchitecture != Architecture.X64)
            return;

        // mov eax, 0x11223344 ; ret
        using var image = NativeImage.Create([0xB8, 0x44, 0x33, 0x22, 0x11, 0xC3]);
        var probe = SpinNapRuntime.EnsureProbeBytes(1_000_000_000);

        var (result, log) = CaptureError(() =>
            GuestRedZonePatcher.PatchSpinLoops(image.Memory, image.Memory, image.Headers, image.Base, ImageSize, probe, "idle"));

        Assert.Equal(0, result.PauseSites);
        Assert.Matches(@"\[LOADER\] idle spin-nap: functions=0 pause_sites=0 patched=0 .*arena=none scanned=1 ms=\d+([.,]\d)?\.", log);
    }

    private static T RunWithin<T>(Func<T> work)
    {
        var task = Task.Run(work);
        Assert.True(task.Wait(Limit), $"the scan did not finish within {Limit.TotalSeconds} s");
        return task.Result;
    }

    private static (T Result, string Log) CaptureError<T>(Func<T> work)
    {
        var previous = Console.Error;
        var log = new StringWriter();
        Console.SetError(log);
        try
        {
            return (work(), log.ToString());
        }
        finally
        {
            Console.SetError(previous);
        }
    }

    // entry: call switch_0 .. switch_N-1; call spin; ret
    // switch_k: cmp ecx, 3; ja done; movsxd rax, [rdx+rcx*4]; add rax, rdx; jmp rax; done: ret
    // spin: mov ecx, 4; loop: pause; dec ecx; jnz loop; mov eax, 0x11223344; ret
    private static (byte[] Code, ulong SpinOffset) AssembleCalledSwitches()
    {
        var assembler = new Assembler(64);
        var switches = new Label[Switches];
        for (var index = 0; index < Switches; index++)
        {
            switches[index] = assembler.CreateLabel();
        }

        var spin = assembler.CreateLabel();
        foreach (var target in switches)
        {
            assembler.call(target);
        }

        assembler.call(spin);
        assembler.ret();
        for (var index = 0; index < Switches; index++)
        {
            var done = assembler.CreateLabel();
            assembler.Label(ref switches[index]);
            EmitSwitch(assembler, done);
            assembler.Label(ref done);
            assembler.ret();
        }

        assembler.Label(ref spin);
        EmitSpin(assembler);
        var stream = new MemoryStream();
        var result = assembler.Assemble(new StreamCodeWriter(stream), 0, BlockEncoderOptions.ReturnNewInstructionOffsets);
        return (stream.ToArray(), result.GetLabelRIP(spin));
    }

    // One function: each switch's bound check falls through to the next switch, then the spin loop.
    private static byte[] AssembleFallThroughSwitches()
    {
        var assembler = new Assembler(64);
        for (var index = 0; index < Switches; index++)
        {
            var next = assembler.CreateLabel();
            EmitSwitch(assembler, next);
            assembler.Label(ref next);
        }

        EmitSpin(assembler);
        var stream = new MemoryStream();
        assembler.Assemble(new StreamCodeWriter(stream), 0);
        return stream.ToArray();
    }

    // A bounded switch whose table base (rdx) has no definition in reach: the shape that sends the resolver into
    // its whole-function data flow, and that it cannot resolve.
    private static void EmitSwitch(Assembler assembler, Label outOfRange)
    {
        assembler.cmp(ecx, 3);
        assembler.ja(outOfRange);
        assembler.movsxd(rax, __dword_ptr[rdx + rcx * 4]);
        assembler.add(rax, rdx);
        assembler.jmp(rax);
    }

    private static void EmitSpin(Assembler assembler)
    {
        var loop = assembler.CreateLabel();
        assembler.mov(ecx, 4);
        assembler.Label(ref loop);
        assembler.pause();
        assembler.dec(ecx);
        assembler.jne(loop);
        assembler.mov(eax, 0x11223344);
        assembler.ret();
    }

    // .eh_frame_hdr with one entry, the image's first byte.
    private static byte[] UnwindTable(ulong imageBase)
    {
        var table = new byte[32];
        table[0] = 1;
        table[2] = 3;
        BinaryPrimitives.WriteUInt32LittleEndian(table.AsSpan(12), 1);
        BinaryPrimitives.WriteUInt64LittleEndian(table.AsSpan(16), imageBase);
        return table;
    }

    private static List<ProgramHeader> Headers(int codeLength, int tableLength) =>
    [
        CreateProgramHeader(ProgramHeaderType.Load, ProgramHeaderFlags.Read | ProgramHeaderFlags.Execute, 0, (ulong)codeLength),
        CreateProgramHeader(ProgramHeaderType.Load, ProgramHeaderFlags.Read, UnwindTableOffset, (ulong)tableLength),
        CreateProgramHeader(ProgramHeaderType.GnuEhFrame, ProgramHeaderFlags.Read, UnwindTableOffset, (ulong)tableLength),
    ];

    private static (VirtualMemory Memory, List<ProgramHeader> Headers) MapManaged(byte[] code)
    {
        Assert.True((ulong)code.Length < UnwindTableOffset);
        var table = UnwindTable(ManagedImageBase);
        var memory = new VirtualMemory();
        memory.Map(ManagedImageBase, (ulong)code.Length, 0, code, ProgramHeaderFlags.Read | ProgramHeaderFlags.Execute);
        memory.Map(ManagedImageBase + UnwindTableOffset, (ulong)table.Length, 0, table, ProgramHeaderFlags.Read);
        return (memory, Headers(code.Length, table.Length));
    }

    private sealed class NativeImage : IDisposable
    {
        private NativeImage(PhysicalVirtualMemory memory, ulong imageBase, List<ProgramHeader> headers)
        {
            Memory = memory;
            Base = imageBase;
            Headers = headers;
        }

        public PhysicalVirtualMemory Memory { get; }

        public ulong Base { get; }

        public List<ProgramHeader> Headers { get; }

        public static NativeImage Create(byte[] code)
        {
            Assert.True((ulong)code.Length < UnwindTableOffset);
            var memory = new PhysicalVirtualMemory();
            const ulong holeSize = 0x4000000;
            var hole = (ulong)HostMemory.Alloc(null, (nuint)holeSize, HostMemory.MEM_RESERVE, HostMemory.PAGE_NOACCESS);
            Assert.NotEqual(0UL, hole);
            Assert.True(HostMemory.Free((void*)hole, 0, HostMemory.MEM_RELEASE));
            var imageBase = memory.AllocateAt(hole, ImageSize);
            var table = UnwindTable(imageBase);
            Assert.True(memory.TryWrite(imageBase, code));
            Assert.True(memory.TryWrite(imageBase + UnwindTableOffset, table));
            return new NativeImage(memory, imageBase, Headers(code.Length, table.Length));
        }

        public void Dispose() => Memory.Dispose();
    }

    private static ProgramHeader CreateProgramHeader(
        ProgramHeaderType type, ProgramHeaderFlags flags, ulong address, ulong size)
    {
        Span<byte> bytes = stackalloc byte[56];
        bytes.Clear();
        BinaryPrimitives.WriteUInt32LittleEndian(bytes, (uint)type);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes[4..], (uint)flags);
        BinaryPrimitives.WriteUInt64LittleEndian(bytes[16..], address);
        BinaryPrimitives.WriteUInt64LittleEndian(bytes[32..], size);
        BinaryPrimitives.WriteUInt64LittleEndian(bytes[40..], size);
        return MemoryMarshal.Read<ProgramHeader>(bytes);
    }
}
