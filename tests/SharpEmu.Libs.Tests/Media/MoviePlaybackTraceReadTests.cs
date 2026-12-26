// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Diagnostics;
using System.Text.RegularExpressions;
using SharpEmu.HLE;
using SharpEmu.Libs.Ampr;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.Media;
using SharpEmu.Libs.Tests.Kernel;
using Xunit;

namespace SharpEmu.Libs.Tests.Media;

// SHARPEMU_TRACE_MOVIES through the calls a title reads its movies with.
[Collection(KernelMemoryCompatStateCollection.Name)]
public sealed class MoviePlaybackTraceReadTests : IDisposable
{
    private const ulong MemoryBase = 0x3_4000_0000;
    private const ulong Path = MemoryBase + 0x100;
    private const ulong Paths = MemoryBase + 0x300;
    private const ulong Id = MemoryBase + 0x340;
    private const ulong Result = MemoryBase + 0x360;
    private const ulong Gate = MemoryBase + 0x380;
    private const ulong Stack = MemoryBase + 0x400;
    private const ulong Destination = MemoryBase + 0x2000;
    private const int MovieAt = 0x500;

    private readonly string _directory = Directory.CreateTempSubdirectory("sharpemu-movie-").FullName;
    private readonly string _mount = $"/sharpemu_movie_{Guid.NewGuid():N}";
    private readonly MoviePlaybackTrace? _previous = MoviePlaybackTrace.Shared;
    private readonly List<string> _lines = [];
    private readonly FakeCpuMemory _memory = new(MemoryBase, 0x4000);
    private readonly CpuContext _context;

    public MoviePlaybackTraceReadTests()
    {
        AmprFileRegistry.ClearForTests();
        _context = new CpuContext(_memory, Generation.Gen5);
        var archive = new byte[0x1800];
        var header = archive.AsSpan(MovieAt);
        "KB2j"u8.CopyTo(header);
        foreach (var (at, value) in new[] { (4, 0x1000u), (8, 60u), (0x14, 1280u), (0x18, 720u), (0x1C, 30u), (0x20, 1u) })
            BinaryPrimitives.WriteUInt32LittleEndian(header[at..], value);
        File.WriteAllBytes(System.IO.Path.Combine(_directory, "archive.bin"), archive);
        KernelMemoryCompatExports.RegisterGuestPathMount(_mount, _directory);
        _memory.WriteCString(Path, _mount + "/archive.bin");
        MoviePlaybackTrace.Shared = MoviePlaybackTrace.Create("1", line => { lock (_lines) _lines.Add(line); }, Stopwatch.GetTimestamp);
    }

    public void Dispose()
    {
        MoviePlaybackTrace.Shared = _previous;
        KernelMemoryCompatExports.UnregisterGuestPathMount(_mount);
        AmprFileRegistry.ClearForTests();
        Directory.Delete(_directory, recursive: true);
    }

    private string[] Lines()
    {
        lock (_lines) return [.. _lines.Where(line => line.Contains("[MOVIE] #"))];
    }

    private void Set(ulong rdi, ulong rsi, ulong rdx, ulong rcx = 0, ulong r8 = 0, ulong r9 = 0)
    {
        _context[CpuRegister.Rdi] = rdi;
        _context[CpuRegister.Rsi] = rsi;
        _context[CpuRegister.Rdx] = rdx;
        _context[CpuRegister.Rcx] = rcx;
        _context[CpuRegister.R8] = r8;
        _context[CpuRegister.R9] = r9;
    }

    private ulong Buffer(ulong offset)
    {
        var buffer = MemoryBase + offset;
        Set(buffer, buffer + 0x40, 0x100);
        Assert.Equal(0, AmprExports.CommandBufferConstructor(_context));
        Assert.Equal(0, AmprExports.CommandBufferSetBuffer(_context));
        return buffer;
    }

    private uint Submit(ulong buffer)
    {
        Set(buffer, 1, Result, Id);
        Assert.Equal(0, KernelAprCompatExports.KernelAprSubmitCommandBufferAndGetResult(_context));
        Assert.True(_context.TryReadUInt32(Id, out var id));
        return id;
    }

    [Fact]
    public void AnAprReadReportsHowLongItsBufferWaitedForItsTurn()
    {
        Assert.True(_context.TryWriteUInt64(Paths, Path));
        Set(Paths, 1, Id);
        Assert.Equal(0, KernelMemoryCompatExports.KernelAprResolveFilepathsToIds(_context));
        Assert.True(_context.TryReadUInt32(Id, out var file));

        var manager = new ModuleManager();
        manager.RegisterExports(SharpEmu.Generated.SysAbiExportRegistry.CreateExports(Generation.Gen5));
        var blocker = Buffer(0x800);
        Set(blocker, Gate, 5);
        Assert.Equal(OrbisGen2Result.ORBIS_GEN2_OK, manager.Dispatch("V7GQTEeUfhw", _context)); // wait on address
        var reader = Buffer(0xA00);
        Assert.True(_context.TryWriteUInt64(Stack + 8, 0x400));
        _context[CpuRegister.Rsp] = Stack;
        Set(reader, 0, 0, file, Destination, 0x800);
        Assert.Equal(0, AmprExports.AprCommandBufferReadFile(_context));

        Submit(blocker);
        var id = Submit(reader);
        Thread.Sleep(120);
        Assert.Empty(Lines());
        Assert.True(_context.TryWriteUInt64(Gate, 5));
        Set(id, 0, 0);
        Assert.Equal(0, KernelAprCompatExports.KernelAprWaitCommandBuffer(_context));

        var lines = Lines();
        Assert.Equal(2, lines.Length);
        Assert.EndsWith($"KB2j 1280x720 30.00 fps frames=60 mb=0.0 file=archive.bin+0x{MovieAt:X}", lines[0]);
        Assert.Contains("#1 apr reads=1 ", lines[1]);
        Assert.InRange(int.Parse(Regex.Match(lines[1], @"wait_ms=(\d+)").Groups[1].Value), 100, 60_000);
    }

    [Fact]
    public void ReadAndPreadReportTheirMovieToo()
    {
        Set(Path, 0, 0);
        Assert.Equal(0, KernelExports.KernelOpen(_context));
        var descriptor = _context[CpuRegister.Rax];
        try
        {
            Set(descriptor, Destination, 0x800, 0x400);
            Assert.Equal(0, KernelMemoryCompatExports.KernelPread(_context));
            Assert.Contains("#1 pread reads=1 ", Lines()[^1]);
            Set(descriptor, Destination, 0x800);
            Assert.Equal(0, KernelMemoryCompatExports.KernelReadUnderscore(_context));
            Assert.Contains("#1 read reads=1 ", Lines()[^1]);
            Assert.Equal(4, Lines().Length);
        }
        finally
        {
            Set(descriptor, 0, 0);
            _ = KernelMemoryCompatExports.KernelClose(_context);
        }
    }
}
