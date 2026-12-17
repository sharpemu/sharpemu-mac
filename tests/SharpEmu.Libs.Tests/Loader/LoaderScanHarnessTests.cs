// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Diagnostics;
using System.Runtime.InteropServices;
using SharpEmu.Core.Loader;
using SharpEmu.Core.Memory;
using Xunit;

namespace SharpEmu.Libs.Tests.Loader;

/// <summary>
/// Opt-in measurement of the spin-nap (or, with <c>SHARPEMU_LOADER_HARNESS_PASS=redzone</c>, the
/// red-zone) site scan on a real executable, flattened to a plain ELF (<c>tools/re/fself2elf.py</c>).
/// Set <c>SHARPEMU_LOADER_HARNESS_ELF</c> to the ELF; with <c>SHARPEMU_LOADER_HARNESS_THIN=1</c> the
/// .eh_frame_hdr starts are thinned to one per 7 KB of code with one gap of
/// <c>SHARPEMU_LOADER_HARNESS_GAP_MB</c> (default 3), the density of the executables that stalled on a
/// tester's machine. <c>SHARPEMU_LOADER_HARNESS_TIMEOUT</c> (seconds, default 120) stops waiting.
/// Results are appended to <c>SHARPEMU_LOADER_HARNESS_OUT</c> (default: standard error). Pass the
/// variables with <c>dotnet test -e NAME=VALUE</c>. Without the ELF variable the test does nothing.
/// </summary>
public sealed class LoaderScanHarnessTests
{
    internal const ulong ImageBase = 0x8_0000_0000;

    [Fact]
    public void SpinScanOnARealExecutable()
    {
        var path = Environment.GetEnvironmentVariable("SHARPEMU_LOADER_HARNESS_ELF");
        if (string.IsNullOrEmpty(path))
        {
            return;
        }

        System.Globalization.CultureInfo.CurrentCulture = System.Globalization.CultureInfo.InvariantCulture;
        var thin = Environment.GetEnvironmentVariable("SHARPEMU_LOADER_HARNESS_THIN") == "1";
        var timeoutSeconds = int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_LOADER_HARNESS_TIMEOUT"), out var seconds)
            ? seconds
            : 120;
        var output = Environment.GetEnvironmentVariable("SHARPEMU_LOADER_HARNESS_OUT");
        var (memory, headers) = Load(File.ReadAllBytes(path));
        var codeBytes = headers
            .Where(static header => header.HeaderType == ProgramHeaderType.Load && (header.Flags & ProgramHeaderFlags.Execute) != 0)
            .Aggregate(0UL, static (total, header) => total + header.FileSize);
        var originalStarts = 0;
        var keptStarts = 0;
        Func<ulong[], ulong[]>? thinStarts = thin ? starts => Thin(starts, headers, out originalStarts, out keptStarts) : null;

        GC.Collect();
        var baseline = Environment.WorkingSet;
        var peak = baseline;
        var allocatedBefore = GC.GetTotalAllocatedBytes(precise: false);
        var redZone = Environment.GetEnvironmentVariable("SHARPEMU_LOADER_HARNESS_PASS") == "redzone";
        var result = default(GuestRedZonePatcher.SpinPatchResult);
        var redZoneResult = default(GuestRedZonePatcher.PatchResult);
        var sites = 0;
        Exception? failure = null;
        var stopwatch = Stopwatch.StartNew();
        var worker = new Thread(() =>
        {
            try
            {
                if (redZone)
                {
                    redZoneResult = GuestRedZonePatcher.ScanRedZoneSitesForTest(memory, headers, ImageBase, thinStarts);
                }
                else
                {
                    result = GuestRedZonePatcher.ScanSpinSitesForTest(memory, headers, ImageBase, thinStarts, out sites);
                }
            }
            catch (Exception exception)
            {
                failure = exception;
            }
        }) { IsBackground = true, Name = "spin-scan-harness" };
        worker.Start();
        while (!worker.Join(100) && stopwatch.Elapsed.TotalSeconds < timeoutSeconds)
        {
            peak = Math.Max(peak, Environment.WorkingSet);
        }

        peak = Math.Max(peak, Environment.WorkingSet);
        var finished = !worker.IsAlive;
        var line =
            $"harness elf={Path.GetFileName(path)} thin={thin} code_mb={codeBytes >> 20} " +
            (thin ? $"gap_mb={Environment.GetEnvironmentVariable("SHARPEMU_LOADER_HARNESS_GAP_MB") ?? "3"} starts={originalStarts}->{keptStarts} " : "") +
            $"finished={finished} seconds={stopwatch.Elapsed.TotalSeconds:F1} " +
            $"peak_ws_mb={peak >> 20} ws_growth_mb={(peak - baseline) >> 20} " +
            $"allocated_mb={(GC.GetTotalAllocatedBytes(precise: false) - allocatedBefore) >> 20} " +
            (finished && redZone
                ? $"pass=redzone functions={redZoneResult.Functions} red_zone={redZoneResult.RedZoneFunctions} candidates={redZoneResult.CandidateSites} " +
                  $"unrelocatable={redZoneResult.UnrelocatableSites} indirect_branch={redZoneResult.IndirectBranchRefusals} " +
                  $"vector_stores={redZoneResult.VectorStoreCount} jump_table_budget={redZoneResult.JumpTableBudgetRefusals}"
                : "") +
            (finished && !redZone
                ? $"jump_table_budget={result.JumpTableBudgetRefusals} functions={result.Functions} pause_sites={result.PauseSites} sites={sites} unrelocatable={result.UnrelocatableSites} non_loop={result.NonLoopSites}"
                : "") +
            (failure is null ? "" : $" failure={failure.GetType().Name}:{failure.Message}");
        if (string.IsNullOrEmpty(output))
        {
            Console.Error.WriteLine(line);
        }
        else
        {
            File.AppendAllText(output, line + Environment.NewLine);
        }
    }

    // One start per 7 KB of code, and none in a 3 MB range in the middle of the largest code segment.
    private static ulong[] Thin(ulong[] starts, IReadOnlyList<ProgramHeader> headers, out int original, out int kept)
    {
        var code = headers
            .Where(static header => header.HeaderType == ProgramHeaderType.Load && (header.Flags & ProgramHeaderFlags.Execute) != 0)
            .OrderByDescending(static header => header.FileSize)
            .First();
        var codeBytes = headers
            .Where(static header => header.HeaderType == ProgramHeaderType.Load && (header.Flags & ProgramHeaderFlags.Execute) != 0)
            .Aggregate(0UL, static (total, header) => total + header.FileSize);
        var wanted = Math.Max(1, (int)(codeBytes / 7168));
        var step = Math.Max(1, starts.Length / wanted);
        var gapStart = ImageBase + code.VirtualAddress + code.FileSize / 2;
        var gapMegabytes = ulong.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_LOADER_HARNESS_GAP_MB"), out var gap) ? gap : 3;
        var gapEnd = gapStart + (gapMegabytes << 20);
        gapStart -= Math.Min(gapStart - (ImageBase + code.VirtualAddress), (gapMegabytes << 20) / 2);
        gapEnd -= (gapMegabytes << 20) / 2;
        var sorted = starts.Order().ToArray();
        var thinned = sorted
            .Where((address, index) => index % step == 0 && (address < gapStart || address >= gapEnd))
            .ToArray();
        original = starts.Length;
        kept = thinned.Length;
        return thinned;
    }

    internal static (VirtualMemory Memory, List<ProgramHeader> Headers) Load(byte[] elf)
    {
        Assert.Equal(0x464C457Fu, BinaryPrimitives.ReadUInt32LittleEndian(elf));
        var programHeaderOffset = BinaryPrimitives.ReadUInt64LittleEndian(elf.AsSpan(0x20));
        var entrySize = BinaryPrimitives.ReadUInt16LittleEndian(elf.AsSpan(0x36));
        var count = BinaryPrimitives.ReadUInt16LittleEndian(elf.AsSpan(0x38));
        var headers = new List<ProgramHeader>();
        for (var index = 0; index < count; index++)
        {
            headers.Add(MemoryMarshal.Read<ProgramHeader>(elf.AsSpan(checked((int)programHeaderOffset + index * entrySize), 56)));
        }

        var memory = new VirtualMemory();
        foreach (var header in headers)
        {
            if (header.HeaderType != ProgramHeaderType.Load || header.MemorySize == 0)
            {
                continue;
            }

            var fileSize = (int)Math.Min(header.FileSize, (ulong)Math.Max(0, elf.Length - (long)header.Offset));
            memory.Map(ImageBase + header.VirtualAddress, header.MemorySize, header.Offset,
                elf.AsSpan(checked((int)header.Offset), fileSize), header.Flags | ProgramHeaderFlags.Read);
        }

        // PT_GNU_EH_FRAME sits inside a load segment; the patcher reads it through memory.
        return (memory, headers);
    }
}

