// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// The answer RenderExecutor remembers per pixel program address and input registers (PixelReadsVertexOrder) for a host
// that rewrites the vertex order of last-provoking draws on the CPU (Metal): an indirect draw's routing is decided before
// its programs are resolved, from what earlier draws with the same key resolved. The draw's resolved program decides in
// the end, so a stale answer never leaves a draw whose program reads the vertex order on the GPU path.
public sealed class VertexOrderMemoTests : IDisposable
{
    private const ulong IndirectArguments = RecordingRenderHost.MemoryBase + 0x60_0000;
    private const ulong IndexedArgumentsSize = 20;
    private const ulong AutoArgumentsSize = 16;

    private readonly RecordingRenderHost _host = new() { RewritesVertexOrderOnCpu = true, SupportsLastProvokingVertex = true };
    private readonly FakePipelineProvider _pipelines = new();
    private readonly RenderExecutor _executor;
    private readonly FatalScope _fatal = new();
    private readonly RegisterBanks _banks = Banks();

    public VertexOrderMemoTests()
    {
        _executor = new RenderExecutor(_host, _pipelines);
        _banks.Context.RasterMode = new RasterModeRegisters { ProvokingVertexLast = true };
        _pipelines.Graphics = PixelProgram(readsVertexOrder: false);
    }

    public void Dispose() => _fatal.Dispose();

    // A program the resolver found to read (or not) a flat, per-vertex or barycentric input (PixelInputInfo.ReadsVertexOrder).
    private static GraphicsPrograms PixelProgram(bool readsVertexOrder)
    {
        var programs = Programs(vertexBuffers: [new VertexInputBuffer(VertexBase, 16, 4)]);
        programs.PixelInput.ReadsVertexOrder = readsVertexOrder;
        return programs;
    }

    private void WriteArguments(params uint[] words)
    {
        var bytes = new byte[words.Length * 4];
        for (var i = 0; i < words.Length; i++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(i * 4), words[i]);
        }

        _host.WriteGuest(IndirectArguments, bytes);
    }

    private enum Path
    {
        Gpu,       // The record is left to the GPU.
        Routed,    // Read on the CPU because the remembered answer (or none) routed the draw.
        Restarted, // Left to the GPU on the remembered answer, then read on the CPU once its own program was resolved.
    }

    // Draws one indirect draw and says which path its record took.
    private Path DrawIndirect(bool indexed)
    {
        _host.Calls.Clear();
        if (indexed)
        {
            WriteArguments(6, 2, 0, 0, 0);
            _executor.DrawIndexed(1, _banks, Indexed(40, source: DrawOffsetSource.IndirectArguments) with { IndirectArgumentsAddress = IndirectArguments });
        }
        else
        {
            WriteArguments(6, 2, 0, 0);
            _executor.DrawAuto(1, _banks, Auto(0, source: DrawOffsetSource.IndirectArguments) with { IndirectArgumentsAddress = IndirectArguments });
        }

        var gpu = _host.Calls.Count(c => c.StartsWith(indexed ? "draw_indexed_indirect" : "draw_indirect", StringComparison.Ordinal));
        var cpu = _host.Calls.Count(c => c.StartsWith(indexed ? "draw_indexed 6 2 " : "draw 6 2 ", StringComparison.Ordinal));
        Assert.True(gpu + cpu == 1, string.Join(" | ", _host.Calls));
        // A record read for the rewrite is reported to the host once, as a rewrite read, never as an indirect_cpu read too.
        Assert.DoesNotContain(_host.Calls, c => c.StartsWith("indirect_cpu", StringComparison.Ordinal));
        var reads = _host.Calls.Count(c => c == $"vertex_order_read {IndirectArguments:X} {(indexed ? IndexedArgumentsSize : AutoArgumentsSize)} indirect=True");
        Assert.Equal(cpu, reads);
        // Only a draw on the GPU path reaches the point where the host is asked to take the record.
        var resolvedOnGpuPath = _host.Calls.Exists(c => c.StartsWith("takes_indirect", StringComparison.Ordinal));
        return cpu == 0 ? Path.Gpu : resolvedOnGpuPath ? Path.Restarted : Path.Routed;
    }

    private void MarkInputsWritten() => _banks.MarkWritten(RegisterStamps.ContextBits);

    // B1: code read raw at the pixel program's address (no registered header) changes without moving the registrations.
    // The remembered "no" leaves the first draw of the new program on the GPU path; its resolved program reads a flat
    // input, so it starts again with its record read on the CPU instead of being drawn in Metal's vertex order.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ANewProgramAtTheSameAddressIsReadOnTheCpuFromItsFirstDraw(bool indexed)
    {
        Assert.Equal(Path.Routed, DrawIndirect(indexed)); // Not known yet.
        Assert.Equal(Path.Gpu, DrawIndirect(indexed));    // Known not to read the order.

        _pipelines.Graphics = PixelProgram(readsVertexOrder: true);
        Assert.Equal(Path.Restarted, DrawIndirect(indexed));
        Assert.Equal(Path.Routed, DrawIndirect(indexed)); // The answer was learned.
    }

    // A direct indexed draw's indices are copied in stream order (when GPU work still writes them) from the draw's own
    // resolved program, not from the remembered answer.
    [Fact]
    public void ADirectIndexedDrawOfANewProgramAtTheSameAddressCopiesItsIndices()
    {
        _host.VertexOrderReadPending = true;
        DrawIndirect(indexed: true);
        DrawIndirect(indexed: true);

        _host.Calls.Clear();
        _executor.DrawIndexed(2, _banks, Indexed(6));
        Assert.DoesNotContain(_host.Calls, c => c.StartsWith("vertex_order_read", StringComparison.Ordinal));

        _pipelines.Graphics = PixelProgram(readsVertexOrder: true);
        _host.Calls.Clear();
        var reads = _host.GuestReads;
        _executor.DrawIndexed(3, _banks, Indexed(6));
        Assert.Contains($"vertex_order_read {IndexBase:X} 12 indirect=False", _host.Calls);
        Assert.Equal(reads + 1, _host.GuestReads);
    }

    // G1: FLAT_SHADE (bit 10) of an SPI_PS_INPUT_CNTL word is part of the key: the same program with it set is not known yet.
    [Fact]
    public void AFlatShadeChangeIsANewKey()
    {
        DrawIndirect(indexed: true);
        Assert.Equal(Path.Gpu, DrawIndirect(indexed: true));

        _banks.ShaderInterfaceForWrite.PixelInterpolatorSettings[0] ^= 0x400;
        MarkInputsWritten();
        Assert.Equal(Path.Routed, DrawIndirect(indexed: true));
        Assert.Equal(Path.Gpu, DrawIndirect(indexed: true));
    }

    // G1, B2: a header registration (which can change the program at an address or its custom interpolation) makes every
    // remembered answer unknown; the program cache's other stamps do not change a pixel program's inputs and keep them.
    [Theory]
    [InlineData(0, 0, 0, 1, true)]
    [InlineData(1, 0, 0, 0, false)]
    [InlineData(0, 1, 0, 0, false)]
    [InlineData(0, 0, 1, 0, false)]
    public void OnlyAHeaderRegistrationForgetsTheAnswers(long contentEpoch, long deviceData, long tables, long registrations, bool routed)
    {
        DrawIndirect(indexed: true);
        Assert.Equal(Path.Gpu, DrawIndirect(indexed: true));

        _pipelines.ProgramState = new ProgramStateStamp(contentEpoch, deviceData, tables, registrations);
        Assert.Equal(routed ? Path.Routed : Path.Gpu, DrawIndirect(indexed: true));
        Assert.Equal(Path.Gpu, DrawIndirect(indexed: true));
    }

    // G1: once a key's program has read the vertex order, the key stays routed even when a later draw with it resolves a
    // program that does not (a draw whose pixel stage the attachments turn off), so the two do not restart each other.
    [Fact]
    public void ATrueAnswerStaysTrue()
    {
        _pipelines.Graphics = PixelProgram(readsVertexOrder: true);
        Assert.Equal(Path.Routed, DrawIndirect(indexed: true));
        Assert.Equal(Path.Routed, DrawIndirect(indexed: true));

        _pipelines.Graphics = PixelProgram(readsVertexOrder: false);
        Assert.Equal(Path.Routed, DrawIndirect(indexed: true));
        Assert.Equal(Path.Routed, DrawIndirect(indexed: true));
    }

    // G1: the memory is cleared when it holds 4096 keys. A key it forgot is unknown again, which routes (no restart needed):
    // a program that now reads the vertex order is read on the CPU from the routing decision on.
    [Fact]
    public void TheClearAtTheCapacityLimitRoutesTheForgottenKeys()
    {
        DrawIndirect(indexed: true);
        Assert.Equal(Path.Gpu, DrawIndirect(indexed: true));

        for (uint control = 1; control <= 4096; control++)
        {
            _banks.ShaderInterfaceForWrite.PixelInputControl = control;
            MarkInputsWritten();
            _executor.DrawAuto(2, _banks, Auto(3));
        }

        _banks.ShaderInterfaceForWrite.PixelInputControl = 0;
        MarkInputsWritten();
        _pipelines.Graphics = PixelProgram(readsVertexOrder: true);
        Assert.Equal(Path.Routed, DrawIndirect(indexed: true));
    }

    // D1, the other side: a record read on the CPU for a reason other than the rewrite is reported as an indirect_cpu read
    // only (a first-provoking draw on a host that runs the program as a mesh pipeline).
    [Fact]
    public void ARecordReadForAnotherReasonIsReportedAsAnIndirectRead()
    {
        _banks.Context.RasterMode = default;
        _host.IndirectDrawArgumentsTaken = false;
        WriteArguments(6, 2, 0, 0, 0);
        _executor.DrawIndexed(1, _banks, Indexed(40, source: DrawOffsetSource.IndirectArguments) with { IndirectArgumentsAddress = IndirectArguments });

        Assert.Single(_host.Calls, c => c == $"indirect_cpu {IndirectArguments:X} {IndexedArgumentsSize}");
        Assert.DoesNotContain(_host.Calls, c => c.StartsWith("vertex_order_read", StringComparison.Ordinal));
        Assert.Contains(_host.Calls, c => c.StartsWith("draw_indexed 6 2 ", StringComparison.Ordinal));
    }
}
