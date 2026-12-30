// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// A draw answered from a shape whose vertex program reads tables: they are read and decoded again for it. The caches verify,
// so the attributes, the buffers and the position stream of every such answer are compared with a full resolution's.
public sealed partial class KeptStageInputsTests
{
    private const uint Format32x3Float = 74;

    private ShaderPipelineCache TableShapeCache(ResolveMemoMode mode = ResolveMemoMode.Verify)
    {
        var cache = ShapeCache(mode);
        _guest.Host.ResidentReads = true;
        _banks.Shader.Vertex.ExportAddress = VertexAddress;
        WriteStream(AttributeTable, BufferTable, 0);
        return cache;
    }

    // Two attributes of one stream, positions first.
    private void WriteStream(ulong attributeTable, ulong bufferTable, int stream, uint stride = 24, uint records = 3, uint secondOffset = 12)
    {
        _guest.WriteWords(attributeTable, 0, secondOffset << 14);
        _guest.WriteWords(bufferTable, PipelineTestGuest.BufferDescriptor(Stream(stream), stride, records, Format32x3Float));
    }

    private static ulong Stream(int index) => StreamBase + 0x1000 + (ulong)index * 0x400;

    // pixel: draws of one table address differ in it, or the memo has their key.
    private GraphicsPrograms TableDraw(ShaderPipelineCache cache, ulong attributeTable, ulong bufferTable, int pixel)
    {
        PointAtTables(attributeTable, bufferTable);
        PointPixelAt(ShapeDescriptor(pixel));
        return Programs(cache, pixelActive: true);
    }

    private static void AssertStream(GraphicsPrograms programs, int stream, uint stride = 24, uint records = 3)
    {
        var buffer = Assert.Single(programs.VertexInput.Buffers);
        Assert.Equal((Stream(stream), stride, records), (buffer.Address, buffer.Stride, buffer.RecordCount));
        Assert.Equal(2, programs.VertexInput.Attributes.Length);
        Assert.Equal(new VertexPositionStream(Stream(stream), stride, 0), programs.PositionStream);
    }

    private static void AssertVerified(int checks)
    {
        var report = Report();
        Assert.Contains($"verify_checked={checks},", report);
        Assert.Contains("verify_raced=(changed=0,came_and_went=0,superseded=0)", report);
    }

    [Fact]
    public void ResolveShape_ReadsTheVertexTablesItsUserDataPointsAt()
    {
        var cache = TableShapeCache();
        var first = TableDraw(cache, AttributeTable, BufferTable, 0);
        Assert.Contains("taken=0,kept=1,", Shapes());
        WriteStream(MovedAttributeTable, MovedBufferTable, 1, records: 7);
        var compilations = _guest.Compiler.Compilations;
        var moved = TableDraw(cache, MovedAttributeTable, MovedBufferTable, 0);
        AssertStream(moved, 1, records: 7);
        var back = TableDraw(cache, AttributeTable, BufferTable, 1);
        AssertStream(back, 0);
        AssertStream(first, 0);
        Assert.Contains("taken=2,kept=0,", Shapes());
        AssertVerified(2);
        Assert.Equal(first.Vertex, moved.Vertex);
        Assert.Equal(compilations, _guest.Compiler.Compilations);

        // Tables that hold what the last draw's did are not decoded again.
        Assert.Same(back.VertexInput.Attributes, TableDraw(cache, AttributeTable, BufferTable, 2).VertexInput.Attributes);
    }

    // Changed where they are: another stream and record count, another offset, an attribute that names a second buffer.
    [Fact]
    public void ResolveShape_SeesVertexTablesChangedInPlace()
    {
        var cache = TableShapeCache();
        TableDraw(cache, AttributeTable, BufferTable, 0);
        Shapes();
        WriteStream(AttributeTable, BufferTable, 2, records: 9);
        AssertStream(TableDraw(cache, AttributeTable, BufferTable, 1), 2, records: 9);

        WriteStream(AttributeTable, BufferTable, 2, records: 9, secondOffset: 8);
        Assert.Equal(8u, TableDraw(cache, AttributeTable, BufferTable, 2).VertexInput.Attributes[1].OffsetBytes);

        _guest.WriteWords(AttributeTable + 4, 1);
        _guest.WriteWords(BufferTable + 16, PipelineTestGuest.BufferDescriptor(Stream(5), 24, 4, Format32x3Float));
        var split = TableDraw(cache, AttributeTable, BufferTable, 3);
        Assert.Equal([Stream(2), Stream(5)], split.VertexInput.Buffers.Select(static buffer => buffer.Address));
        Assert.Equal(1, split.VertexInput.Attributes[1].BufferIndex);
        Assert.Contains("taken=3,kept=0,", Shapes());
        AssertVerified(3);
    }

    // The stride and format of an attribute are in the vertex program's key: such tables take the program built for them.
    [Fact]
    public void ResolveShape_PicksTheVertexProgramOfTheAttributesTheTablesHold()
    {
        var cache = TableShapeCache();
        var narrow = TableDraw(cache, AttributeTable, BufferTable, 0);
        Shapes();
        WriteStream(MovedAttributeTable, MovedBufferTable, 1, stride: 32);
        var wide = TableDraw(cache, MovedAttributeTable, MovedBufferTable, 0);
        var report = Shapes();
        Assert.Contains("taken=0,kept=1,", report);
        Assert.Contains("layout=1)", report);
        Assert.NotEqual(narrow.Vertex, wide.Vertex);

        Assert.Equal(narrow.Vertex, TableDraw(cache, AttributeTable, BufferTable, 1).Vertex);
        var again = TableDraw(cache, MovedAttributeTable, MovedBufferTable, 1);
        Assert.Equal(wide.Vertex, again.Vertex);
        AssertStream(again, 1, stride: 32);
        Assert.Contains("taken=2,kept=0,", Shapes());
        AssertVerified(2);
    }

    // The full resolution answers a draw whose tables the GPU may still write.
    [Theory]
    [InlineData(AttributeTable)]
    [InlineData(BufferTable)]
    public void ResolveShape_LeavesTablesWithAPendingWriteToTheFullResolution(ulong table)
    {
        var cache = TableShapeCache();
        TableDraw(cache, AttributeTable, BufferTable, 0);
        Shapes();
        _guest.Host.GpuOwned = (table, 4);
        AssertStream(TableDraw(cache, AttributeTable, BufferTable, 1), 0);
        Assert.Equal(ShaderPipelineCache.ResolvePath.DrawFull, ShaderPipelineCache.t_resolvePath);
        var report = Shapes();
        Assert.Contains("taken=0,kept=0,", report);
        Assert.Contains("tables=1,layout=0)", report);

        _guest.Host.GpuOwned = default;
        TableDraw(cache, AttributeTable, BufferTable, 2);
        Assert.Contains("taken=1,", Shapes());
        AssertVerified(1);
    }

    [Theory]
    [InlineData(0UL, BufferTable)]
    [InlineData(AttributeTable, 0UL)]
    [InlineData(AttributeTable, 0x6000_0000_0000UL)]
    public void ResolveShape_LeavesTablesItCannotReadToTheFullResolutionsReport(ulong attributeTable, ulong bufferTable)
    {
        var cache = TableShapeCache();
        TableDraw(cache, AttributeTable, BufferTable, 0);
        Shapes();
        var thrown = Assert.ThrowsAny<Exception>(() => TableDraw(cache, attributeTable, bufferTable, 1));
        Assert.Contains("vertex", thrown.Message);
        Assert.Contains("table", thrown.Message);
        Assert.Contains("tables=1,layout=0)", Shapes());
    }

    // The header names the registers of the pointers and how many attributes the program reads: another count, and the offset
    // that says there is no table.
    [Fact]
    public void ResolveShape_FollowsTheHeadersTableRegistersAndCount()
    {
        var cache = TableShapeCache();
        TableDraw(cache, AttributeTable, BufferTable, 0);
        Shapes();
        _guest.RegisterProgram(VertexAddress, VertexHeader, PipelineTestGuest.EndProgram, UserDataBlock, Semantics, 1);
        Assert.Single(TableDraw(cache, AttributeTable, BufferTable, 1).VertexInput.Attributes);
        Assert.Contains("taken=0,kept=1,", Shapes());
        Assert.Single(TableDraw(cache, AttributeTable, BufferTable, 2).VertexInput.Attributes);
        Assert.Contains("taken=1,", Shapes());

        WriteHalf(DirectOffsets + VertexBufferTableType * 2, 0xFFFF);
        WriteHalf(DirectOffsets + VertexAttributeTableType * 2, 0xFFFF);
        _guest.RegisterProgram(VertexAddress, VertexHeader, PipelineTestGuest.EndProgram, UserDataBlock, Semantics, 1);
        WriteStream(MovedAttributeTable, MovedBufferTable, 1);
        Assert.Empty(TableDraw(cache, MovedAttributeTable, MovedBufferTable, 0).VertexInput.Attributes);
        Assert.Contains("taken=0,kept=1,", Shapes());
        var without = TableDraw(cache, MovedAttributeTable, MovedBufferTable, 1);
        Assert.Empty(without.VertexInput.Buffers);
        Assert.Null(without.PositionStream);
        Assert.Contains("taken=1,", Shapes());
        AssertVerified(2);
    }

    // A store into a table right after the draw read it: the words the shape was taken by are compared again, so the
    // difference is a race and the full resolution is handed out.
    [Fact]
    public void ResolveShape_VerifyCountsAStoreIntoATableAsARace()
    {
        var failed = VerifyFailedCount();
        var cache = TableShapeCache();
        TableDraw(cache, AttributeTable, BufferTable, 0);
        Report();
        _guest.Host.ResidentRead = address =>
        {
            if (address == BufferTable)
            {
                _guest.Host.ResidentRead = null;
                WriteStream(AttributeTable, BufferTable, 3);
            }
        };
        AssertStream(TableDraw(cache, AttributeTable, BufferTable, 1), 3);
        Assert.Contains("verify_raced=(changed=1,came_and_went=0,superseded=0)", Report());
        Assert.Equal(failed, VerifyFailedCount());
    }

    // Kept in the memo by its key's second draw, a shaped answer is held to the words its tables had.
    [Fact]
    public void ResolveShape_KeptInTheMemoMissesOnceATableChanges()
    {
        var cache = TableShapeCache();
        TableDraw(cache, AttributeTable, BufferTable, 0);
        TableDraw(cache, AttributeTable, BufferTable, 1);
        var kept = TableDraw(cache, AttributeTable, BufferTable, 1);
        Assert.Contains("taken=2,", Shapes());
        Assert.Same(kept, TableDraw(cache, AttributeTable, BufferTable, 1));
        AssertVerified(3);
        WriteStream(AttributeTable, BufferTable, 4, records: 5);
        AssertStream(TableDraw(cache, AttributeTable, BufferTable, 1), 4, records: 5);
        Assert.Contains("tables=1", Report());
        AssertStream(kept, 0);
    }

    // A tables' draw takes the shared tier once in each shard, for the shape.
    [Fact]
    public void ResolveShape_ReadsVertexTablesOffTheSharedTierWithTwoShards() => WithLeanTakes(1, () =>
    {
        const int draws = 8;
        var cache = TableShapeCache(ResolveMemoMode.On);
        cache.ResolveShardCount = 2;
        ShaderPipelineCache.TakeShardReport();
        var learned = new HashSet<int>();
        for (var draw = 0; draw < draws; draw++)
        {
            var (attributes, buffers) = draw % 2 == 0 ? (AttributeTable, BufferTable) : (MovedAttributeTable, MovedBufferTable);
            WriteStream(attributes, buffers, draw);
            var programs = TableDraw(cache, attributes, buffers, draw / 2);
            AssertStream(programs, draw);
            var first = learned.Add(ResolveShards.ShardOf(ResolveShards.DrawRoute(_banks, pixelActive: true), 2));
            Assert.Equal(first ? ShaderPipelineCache.ResolvePath.DrawFull : ShaderPipelineCache.ResolvePath.DrawShaped, ShaderPipelineCache.t_resolvePath);
            Assert.Contains(first ? "shared_takes=1 " : "shared_takes=0 ", ShaderPipelineCache.TakeShardReport());
        }

        Assert.Equal(2, learned.Count);
        Assert.Contains($"taken={draws - 2},kept=2,", Shapes());
    });
}
