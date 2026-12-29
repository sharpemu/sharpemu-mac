// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.Host;
using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// Cached meshlets of a mesh draw whose record the GPU reads (MetalRenderHost.IndirectMeshlets.cs): the first two draws
/// of a range run whole triangles, a later one the meshlets of the range the record named twice, and every draw covers
/// the columns its record and index buffer name at the time, whatever was expected of them.
/// </summary>
/// <remarks>
/// The mesh program honours the draw-info block as a translated one does. Vertex 4c + k is corner k of column c of
/// eight, and the depth it writes, which the pixel program turns into red, tells meshlets from whole subgroups.
/// </remarks>
public sealed partial class MetalIndirectMeshletTests
{
    private const uint Size = 32;
    private const int Columns = 8;
    private const uint IndicesPerColumn = 6;
    private const ulong Target = MetalPassRig.GuestBase;
    private const ulong OtherTarget = MetalPassRig.GuestBase + 0x30000;
    private const ulong Indices = MetalPassRig.GuestBase + 0x10000;
    private const ulong Record = MetalPassRig.GuestBase + 0x20000;
    private const byte Whole = 0x40;
    private const byte Shared = 0xBF;

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);

    private static readonly Gen5MslMeshInfo Mesh = new(
        ThreadsPerThreadgroup: 32, WavesPerThreadgroup: 1, MaxVertices: 32, MaxPrimitives: 32, VerticesPerPrimitive: 3,
        Topology: Gen5MslMeshTopology.Triangle, ThreadgroupMemoryBytes: 0, DrawInfoBufferIndex: 2, IndexBufferIndex: 3,
        ReadsIndexBuffer: true);

    private static readonly string MeshSource = $$"""
        #include <metal_stdlib>
        using namespace metal;
        struct Gen5MsOut
        {
            float4 sharpemu_position [[position]];
        };

        using Gen5Mesh = metal::mesh<Gen5MsOut, void, 32, 32, metal::topology::triangle>;

        static inline Gen5MsOut corner(uint vertex_index, float depth)
        {
            const uint column = vertex_index / 4u;
            const float x = float(column + (vertex_index & 1u)) / {{Columns / 2}}.0f - 1.0f;
            Gen5MsOut out = {};
            out.sharpemu_position = float4(x, (vertex_index & 2u) != 0u ? 1.0f : -1.0f, depth, 1.0f);
            return out;
        }

        static inline uint read_index(device const uint* words, bool wide, uint at)
        {
            return wide ? words[at] : (words[at / 2u] >> (16u * (at & 1u))) & 0xFFFFu;
        }

        [[mesh]] void gen5_ms(
            Gen5Mesh sharpemu_mesh,
            uint sharpemu_lane [[thread_index_in_threadgroup]],
            uint3 group [[threadgroup_position_in_grid]],
            device const uint* info [[buffer(2)]],
            device const uint* index_words [[buffer(3)]],
            device const uint* meshlets [[buffer(4)]])
        {
            if (sharpemu_lane != 0)
            {
                return;
            }

            const uint base = info[5];
            const bool wide = info[3] == 2u;
            if (info[16] != 0u)
            {
                device const uint* header = meshlets + group.x * 4u;
                const uint vertices = header[3] & 0xFFFFu;
                const uint primitives = header[3] >> 16;
                for (uint i = 0; i < vertices; i++)
                {
                    sharpemu_mesh.set_vertex(i, corner(meshlets[info[17] + header[0] + i] + base, 0.75f));
                }

                for (uint i = 0; i < primitives; i++)
                {
                    const uint packed = meshlets[info[18] + header[1] + i];
                    sharpemu_mesh.set_index(i * 3u, packed & 0xFFu);
                    sharpemu_mesh.set_index(i * 3u + 1u, (packed >> 8) & 0xFFu);
                    sharpemu_mesh.set_index(i * 3u + 2u, (packed >> 16) & 0xFFu);
                }

                sharpemu_mesh.set_primitive_count(primitives);
                return;
            }

            const uint first = group.x * info[1];
            const uint primitives = min(info[1], info[15] / 3u - first);
            for (uint i = 0; i < primitives * 3u; i++)
            {
                sharpemu_mesh.set_vertex(i, corner(read_index(index_words, wide, info[4] + first * 3u + i) + base, 0.25f));
                sharpemu_mesh.set_index(i, i);
            }

            sharpemu_mesh.set_primitive_count(primitives);
        }
        """;

    [Fact]
    public void ALaterDrawOfARecordRunsTheMeshletsOfItsRange()
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value);
        scene.Name(first: 0, columns: Columns);
        scene.LearnRange(0, Columns);
        scene.DrawAndExpect(Shared, 0, Columns);
        Assert.Equal((2L, 2L), scene.Host.IndirectMeshlets);
    }

    // The guest culls by instance count: a record that draws nothing says nothing about its range.
    [Fact]
    public void ARecordThatDrawsNothingKeepsTheRangeItNamedBefore()
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value);
        scene.Name(first: 2, columns: 3);
        scene.LearnRange(2, 3);
        scene.Name(first: 0, columns: 0, instances: 0);
        scene.DrawAndExpect(Shared, 0, 0);
        scene.Name(first: 2, columns: 3);
        scene.DrawAndExpect(Shared, 2, 3);
    }

    // Only the kernel sees the record the GPU has by then: one that names another range runs whole triangles of it.
    [Theory]
    [InlineData(1, 4)]
    [InlineData(0, 3)]
    [InlineData(3, 5)]
    public void ARecordThatNamesAnotherRangeRunsWholeTrianglesOfIt(int first, int columns)
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value);
        scene.Name(first: 0, columns: 4);
        scene.LearnRange(0, 4);
        scene.Name(first, columns);
        scene.DrawAndExpect(Whole, first, columns);
        scene.DrawAndExpect(Whole, first, columns);
        scene.DrawAndExpect(Shared, first, columns);
    }

    // A list the guest packs anew every frame: no range is built for the one that follows it.
    [Fact]
    public void ARecordThatNamesAnotherRangeEveryTimeIsOfferedNothing()
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value);
        for (var frame = 0; frame < 6; frame++)
        {
            scene.Name(first: frame, columns: 2);
            scene.DrawAndExpect(Whole, frame, 2);
        }

        Assert.Equal((0L, 6L), scene.Host.IndirectMeshlets);
    }

    [Fact]
    public void IndicesTheGuestRewroteAreBuiltAgain()
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value);
        scene.Name(first: 0, columns: 2);
        scene.LearnRange(0, 2);
        // The same two columns' worth of indices now name columns 5 and 6.
        scene.WriteIndices(at: 0, fromColumn: 5, columns: 2);
        scene.DrawAndExpect(Shared, 5, 2);
    }

    // The meshlets hold the values of the indices, whatever their width, and the base vertex of the record is added to
    // them by the draw, which may name another one over the same range.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheBaseVertexOfTheRecordIsAddedToTheMeshlets(bool index32)
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value) { Index32 = index32 };
        scene.WriteIndices(at: 0, fromColumn: 0, Columns);
        scene.Name(first: 1, columns: 2, baseColumn: 3);
        scene.LearnRange(4, 2);
        scene.Name(first: 1, columns: 2, baseColumn: 5);
        scene.DrawAndExpect(Shared, 6, 2);
        scene.Name(first: 1, columns: 2, baseColumn: -1);
        scene.DrawAndExpect(Shared, 0, 2);
    }

    // The program reads the index buffer as dwords; a guest's 16-bit one may start two bytes into one.
    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    public void ShortIndicesThatStartInsideADwordNameTheirOwnVertices(int skipped)
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value) { Index32 = false, SkippedIndexBytes = skipped, NamesIndexSource = false };
        scene.WriteIndices(at: 0, fromColumn: 0, Columns);
        scene.Name(first: 3, columns: 2);
        scene.DrawAndExpect(Whole, 3, 2);
        scene.Clear();
        scene.DrawDirect(first: 5, columns: 1);
        Assert.Equal([0, 0, 0, 0, 0, Whole, 0, 0], scene.ReadColumns());
    }

    // More records than are remembered: each draw still covers what its record names, and they are learnt once they fit.
    [Fact]
    public void RecordsPastTheLimitAreRelearnt()
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value);
        (int First, int Columns)[] records = [(0, 2), (3, 1), (6, 2)];
        for (var record = 0; record < records.Length; record++)
        {
            scene.Name(records[record].First, records[record].Columns, record: record);
        }

        for (var frame = 0; frame < 12; frame++)
        {
            scene.Host.ObservedLaunchLimit = frame < 6 ? 2 : 3;
            scene.Clear();
            for (var record = 0; record < records.Length; record++)
            {
                scene.Record(record);
            }

            var columns = scene.ReadColumns();
            Assert.True(columns is [not 0, not 0, 0, not 0, 0, 0, not 0, not 0], $"frame {frame}: {string.Join(",", columns)}");
            if (frame == 11)
            {
                Assert.True(columns is [Shared, Shared, 0, Shared, 0, 0, Shared, Shared], string.Join(",", columns));
            }
        }
    }

    // Another index buffer behind the same record is another range, whatever the record named over the first.
    [Fact]
    public void AnotherIndexBufferIsObservedOnItsOwn()
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value);
        scene.Name(first: 0, columns: 2);
        scene.LearnRange(0, 2);
        scene.IndexBufferColumn = 4;
        scene.LearnRange(4, 2);
        scene.IndexBufferColumn = 0;
        scene.DrawAndExpect(Shared, 0, 2);
    }

    // Launches written ahead for the draws of a pass, or with one point draw in it: each is offered its own range.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void LaunchesWrittenAheadAreOfferedTheirOwnRanges(bool inPass)
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value, inPass);
        scene.Name(first: 0, columns: 2, record: 0);
        scene.Name(first: 3, columns: 1, record: 1);
        scene.Name(first: 6, columns: 2, record: 2);
        for (var frame = 0; frame < 4; frame++)
        {
            var depth = frame < 2 ? Whole : Shared;
            scene.Clear();
            for (var record = 0; record < 3; record++)
            {
                scene.Record(record);
            }

            var columns = scene.ReadColumns();
            byte[] expected = [depth, depth, 0, depth, 0, 0, depth, depth];
            Assert.True(expected.SequenceEqual(columns), $"frame {frame}: {string.Join(",", columns)}");
        }
    }

    // Between two draws of one pass the GPU fills the indices of a launch written ahead: the pass ends for them.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AFillOfTheIndicesOfALaunchWrittenAheadIsDrawn(bool inPass)
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value, inPass);
        scene.Name(first: 0, columns: 1, record: 0);
        scene.Name(first: 4, columns: 1, record: 1);
        for (var frame = 0; frame < 3; frame++)
        {
            scene.Clear();
            scene.Record(0);
            scene.Record(1);
            Assert.Equal(frame < 2 ? Whole : Shared, scene.ReadColumns()[4]);
        }

        scene.Clear();
        scene.Record(0);
        // Every index of column 4 becomes vertex 0: degenerate triangles, which light nothing.
        scene.Host.FillGuestMemory(Indices + (4 * IndicesPerColumn * sizeof(uint)), IndicesPerColumn * sizeof(uint), 0, allowHost: false);
        scene.Record(1);
        var columns = scene.ReadColumns();
        Assert.Equal(Shared, columns[0]);
        Assert.Equal(0, columns[4]);
    }

    public enum Successor
    {
        InTheSamePass,
        InAnotherPass,
        DrawnDirectly,
    }

    // A launch written ahead is for a draw the guest has not submitted yet: it may still write the indices, and no wait
    // tells that it did. The meshlets were built from the bytes before.
    [Theory]
    [InlineData(Successor.InTheSamePass, true)]
    [InlineData(Successor.InTheSamePass, false)]
    [InlineData(Successor.InAnotherPass, true)]
    [InlineData(Successor.InAnotherPass, false)]
    [InlineData(Successor.DrawnDirectly, true)]
    [InlineData(Successor.DrawnDirectly, false)]
    public void IndicesTheGuestRewroteAfterALaunchWasWrittenAheadAreDrawn(Successor successor, bool inPass)
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value, inPass);
        scene.LearnTwoRecords();
        scene.Clear();
        scene.Record(0);
        scene.WriteIndices(at: 4, fromColumn: 6, columns: 1);
        if (successor == Successor.InAnotherPass)
        {
            scene.EndPass();
        }

        if (successor == Successor.DrawnDirectly)
        {
            scene.DrawDirect(first: 4, columns: 1);
        }
        else
        {
            scene.Record(1);
        }

        var columns = scene.ReadColumns();
        Assert.True(columns is [Shared, 0, 0, 0, 0, 0, not 0, 0], string.Join(",", columns));
    }

    // The same for a command-processor store that lands on the CPU once its submission completes: nothing pending names
    // it, and the binding of the draw that reads it waits for the landing without ending the pass.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AStoreThatLandsAfterALaunchWasWrittenAheadIsDrawn(bool inPass)
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value, inPass);
        scene.LearnTwoRecords();
        var host = scene.Host;
        using var release = new ManualResetEventSlim();
        var timedOut = false;
        var waits = 0;
        try
        {
            host.CompletionStoreWaitForTest = () =>
            {
                waits++;
                release.Set();
            };
            host.CompletionStoreLandingForTest = () => timedOut |= !release.Wait(10_000);
            host.GpuTimedLabels = false;
            // Behind recorded work, so that it is owed; committed, so that the wait for it does not have to end the pass.
            scene.Clear();
            host.RecordCommandProcessorWrite(
                scene.IndexAddress(4), MemoryMarshal.AsBytes(Scene.ColumnIndices(6, 1).AsSpan()), "WRITE_DATA");
            scene.Commit();
            scene.Record(0);
            Assert.Equal(0, waits);
            scene.Record(1);
            Assert.Equal(1, waits);
        }
        finally
        {
            release.Set();
            host.CompletionStoreWaitForTest = null;
            host.CompletionStoreLandingForTest = null;
        }

        var columns = scene.ReadColumns();
        Assert.False(timedOut);
        Assert.True(columns is [Shared, 0, 0, 0, 0, 0, not 0, 0], string.Join(",", columns));
    }

    public enum HostWrite
    {
        Copy,
        Fill,
        Store,
        Atomic,
    }

    // A small copy, fill or store of a queue that writes as it is parsed is the CPU's, and no recorded write names it: a
    // draw behind it reads what it left, though a draw in front of it in the submission took the range's meshlets.
    [Theory]
    [InlineData(HostWrite.Copy)]
    [InlineData(HostWrite.Fill)]
    [InlineData(HostWrite.Store)]
    [InlineData(HostWrite.Atomic)]
    public void IndicesTheHostWroteBetweenTwoDrawsOfASubmissionAreDrawn(HostWrite write)
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value);
        var host = scene.Host;
        scene.Clear();
        scene.DrawDirect(first: 0, columns: 1);
        const ulong bytes = IndicesPerColumn * sizeof(uint);
        var serial = host.SubmissionSerial;
        switch (write)
        {
            case HostWrite.Copy:
                host.CopyGuestMemory(scene.IndexAddress(0), scene.IndexAddress(5), bytes);
                break;
            case HostWrite.Fill:
                host.FillGuestMemory(scene.IndexAddress(0), bytes, 0);
                break;
            case HostWrite.Atomic:
                // An atomic or semaphore packet settles its bytes and then changes them itself.
                ((SharpEmu.Libs.Gpu.GpuCommands.ICommandStreamHost)host).SettleGuestBytes(scene.IndexAddress(0), bytes);
                scene.WriteIndices(0, 5, 1);
                break;
            default:
                Assert.True(host.TryWriteGuest(scene.IndexAddress(0), MemoryMarshal.AsBytes(Scene.ColumnIndices(5, 1).AsSpan())));
                break;
        }

        scene.Clear();
        scene.DrawDirect(first: 0, columns: 1);
        Assert.Equal(serial, host.SubmissionSerial);
        var columns = scene.ReadColumns();
        byte[] expected = [0, 0, 0, 0, 0, write == HostWrite.Fill ? (byte)0 : Shared, 0, 0];
        Assert.True(expected.SequenceEqual(columns), string.Join(",", columns));
    }

    [Fact]
    public void TheSwitchOffRunsWholeTriangles()
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value);
        scene.Name(first: 1, columns: 5);
        scene.LearnRange(1, 5);
        scene.Host.IndirectMeshletsEnabled = false;
        scene.DrawAndExpect(Whole, 1, 5);
        scene.Host.IndirectMeshletsEnabled = true;
        scene.DrawAndExpect(Shared, 1, 5);
    }

    // The render encoder of the paravirtual device of hosted CI runners has no setMeshBuffer, and calling it ends the test
    // host: that device counts only when a device is demanded, and then fails loudly.
    private static bool RequireDevice()
    {
        var demanded = Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1";
        if (Device.Value != 0 && (demanded || !DrawsNoMeshes.Value)) return true;
        Assert.False(demanded, "This test needs a Metal device.");
        return false;
    }

    private static readonly Lazy<bool> DrawsNoMeshes = new(() => Marshal.PtrToStringUTF8(MetalNative.Send(
            MetalNative.Send(Device.Value, MetalNative.Selector("name")), MetalNative.Selector("UTF8String")))
        ?.Contains("Paravirtual", StringComparison.OrdinalIgnoreCase) ?? false);

    private sealed class Scene : IDisposable
    {
        private readonly MetalPassRig _rig;
        private readonly PipelineHandle _pipeline;
        private readonly PipelineHandle _clear;
        private readonly PipelineHandle _clearBoth;
        private readonly MetalPassRig.Target _target;
        private readonly MetalPassRig.Target _other;

        public Scene(nint device, bool inPass = true)
        {
            _rig = new MetalPassRig(device, 0x40000);
            Host.LaunchesInPass = inPass;
            _target = _rig.MakeTarget(Target, GpuFormat.R8G8B8A8Unorm, Size, Size);
            _other = _rig.MakeTarget(OtherTarget, GpuFormat.R8G8B8A8Unorm, Size, Size);
            _pipeline = _rig.Host.CreateGraphicsPipeline(_rig.PipelineDescription(
                [GpuFormat.R8G8B8A8Unorm], ["float4(in.position.z, 0, 0, 1)"], meshProgram: (MeshSource, Mesh)));
            _clear = _rig.Pipeline([GpuFormat.R8G8B8A8Unorm], ["float4(0)"]);
            _clearBoth = _rig.Pipeline([GpuFormat.R8G8B8A8Unorm, GpuFormat.R8G8B8A8Unorm], ["float4(0)", "float4(0)"]);
            WriteIndices(at: 0, fromColumn: 0, Columns);
        }

        public MetalRenderHost Host => _rig.Host;

        /// <summary>The column whose indices the bound index buffer begins with.</summary>
        public int IndexBufferColumn { get; set; }

        /// <summary>The columns of index buffer each record has to itself, or 0 when all of them share the whole one.</summary>
        public int IndexBufferColumns { get; set; }

        /// <summary>The guest writes the indices of <paramref name="columns"/> columns, from the place of column <paramref name="at"/> on.</summary>
        public void WriteIndices(int at, int fromColumn, int columns)
        {
            var words = ColumnIndices(fromColumn, columns);
            _rig.WriteRaw(
                IndexAddress(at),
                Index32 ? MemoryMarshal.AsBytes(words.AsSpan()) : MemoryMarshal.AsBytes(words.Select(word => (ushort)word).ToArray().AsSpan()));
        }

        public bool Index32 { get; init; } = true;

        private ulong IndexBytes => Index32 ? 4UL : 2UL;

        /// <summary>Where in the guest's memory the index buffer starts, past a multiple of what it is mapped in.</summary>
        public int SkippedIndexBytes { get; init; }

        /// <summary>Whether draws say where the guest's indices are, without which no meshlets are built of them.</summary>
        public bool NamesIndexSource { get; init; } = true;

        public ulong IndexAddress(int column) => Indices + (ulong)SkippedIndexBytes + ((ulong)column * IndicesPerColumn * IndexBytes);

        public static uint[] ColumnIndices(int fromColumn, int columns)
        {
            var words = new uint[columns * IndicesPerColumn];
            for (var column = 0; column < columns; column++)
            {
                var vertex = (uint)(fromColumn + column) * 4;
                uint[] quad = [vertex, vertex + 1, vertex + 2, vertex + 2, vertex + 1, vertex + 3];
                quad.CopyTo(words, column * IndicesPerColumn);
            }

            return words;
        }

        /// <summary>Draws the record until its range has been seen by two launches, and is offered to the third.</summary>
        public void LearnRange(int first, int columns)
        {
            DrawAndExpect(Whole, first, columns);
            DrawAndExpect(Whole, first, columns);
            DrawAndExpect(Shared, first, columns);
        }

        /// <summary>
        /// Two records of a pass, column 0 and column 4, each over an index buffer of its own four columns, drawn until
        /// the launch of the second is written ahead with the first and offered its meshlets.
        /// </summary>
        public void LearnTwoRecords()
        {
            IndexBufferColumns = Columns / 2;
            Name(first: 0, columns: 1, record: 0);
            Name(first: 0, columns: 1, record: 1);
            byte[] columns = [];
            for (var frame = 0; frame < 4; frame++)
            {
                Clear();
                Record(0);
                Record(1);
                columns = ReadColumns();
            }

            Assert.True(columns is [Shared, 0, 0, 0, Shared, 0, 0, 0], string.Join(",", columns));
        }

        /// <summary>Ends the pass, as a draw into another target does.</summary>
        public void EndPass() => _rig.Draw(_clear, [_other]);

        public void Commit() => Host.FlushCommandBuffer();

        /// <summary>The guest writes a record: these columns of the bound index buffer.</summary>
        public void Name(int first, int columns, uint instances = 1, int record = 0, int baseColumn = 0)
        {
            uint[] words =
                [(uint)columns * IndicesPerColumn, instances, (uint)first * IndicesPerColumn, unchecked((uint)(baseColumn * 4)), 0];
            _rig.WriteRaw(RecordAddress(record), MemoryMarshal.AsBytes(words.AsSpan()));
        }

        public void Clear() => _rig.Draw(_clear, [_target]);

        /// <summary>Clears the target in a pass that has another one behind it.</summary>
        public void ClearBoth() => _rig.Draw(_clearBoth, [_target, _other]);

        /// <summary>Draws a record as the executor does while the GPU may still write it.</summary>
        public void Record(int record)
        {
            BufferBinding arguments = default;
            _rig.Draw(
                _pipeline,
                [_target],
                bind: host =>
                {
                    var size = BindIndices(host, IndexBufferColumn + (record * IndexBufferColumns));
                    var range = host.GuestMemory.Resolve(RecordAddress(record), 20);
                    arguments = host.GuardIndirectIndexedDraw(
                        new BufferBinding((ulong)range.Buffer, range.Offset), (uint)(size / IndexBytes), []);
                    host.PrepareIndirectDraw(in _pipeline, RecordAddress(record), arguments, indexed: true, (uint)(size / IndexBytes));
                },
                draw: host => host.DrawIndexedIndirect(arguments));
        }

        /// <summary>Draws columns of the index buffer with counts the CPU has.</summary>
        public void DrawDirect(int first, int columns) => _rig.Draw(
            _pipeline, [_target], bind: host => BindIndices(host, first),
            draw: host => host.DrawIndexed((uint)columns * IndicesPerColumn, 1, 0, 0, 0));

        private ulong BindIndices(MetalRenderHost host, int column)
        {
            var columns = IndexBufferColumns != 0 ? IndexBufferColumns : Columns - column;
            var size = (ulong)columns * IndicesPerColumn * IndexBytes;
            ((IRenderHost)host).BindIndexBuffer(
                host.ObtainBuffer(IndexAddress(column), size, isWritten: false), Index32 ? GpuIndexType.Uint32 : GpuIndexType.Uint16);
            if (NamesIndexSource)
            {
                ((IRenderHost)host).NoteIndexSource(IndexAddress(column), size);
            }

            return size;
        }

        public void DrawAndExpect(byte value, int first, int columns)
        {
            Clear();
            Record(0);
            var expected = Enumerable.Range(0, Columns).Select(column => column >= first && column < first + columns ? value : (byte)0);
            var drawn = ReadColumns();
            Assert.True(expected.SequenceEqual(drawn), $"columns {string.Join(",", drawn)}, not {columns} of {value} from {first}");
        }

        /// <summary>The red of the middle of each column, once the GPU has finished.</summary>
        public byte[] ReadColumns()
        {
            Host.FlushAndWaitForGpu();
            var pixels = _rig.Read(_target.Address, _target.Bytes);
            var pitch = pixels.Length / (int)Size;
            return [.. Enumerable.Range(0, Columns).Select(
                column => pixels[((int)Size / 2 * pitch) + (((column * (int)Size / Columns) + ((int)Size / Columns / 2)) * 4)])];
        }

        public static ulong RecordAddress(int record) => MetalIndirectMeshletTests.Record + ((ulong)record * 32);

        public void Dispose() => _rig.Dispose();
    }
}
