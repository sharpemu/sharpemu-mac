// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Metal;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// Which instances of a mesh draw the host puts in one threadgroup, with counts of its own (MetalRenderHost.DrawMesh) and
/// of a record the GPU reads (MetalRenderHost.MeshIndirect.cs): as many as fit, but one when the switch is off or GE_CNTL
/// asks for a break at every instance.
/// </summary>
/// <remarks>
/// The mesh program honours the draw-info block as a translated one does. Instance i covers column i of eight, and the
/// depth it writes, which the pixel program turns into red, is the instances the block says share its threadgroup, plus
/// <see cref="Meshlet"/> for a cached meshlet. A threadgroup past the last instance lights every column with 255.
/// </remarks>
public sealed class MetalMeshInstancePackingTests : IDisposable
{
    private const uint Size = 32;
    private const int Columns = 8;
    private const uint IndexCount = 6;
    private const ulong Target = MetalPassRig.GuestBase;
    private const ulong Indices = MetalPassRig.GuestBase + 0x10000;
    private const ulong Record = MetalPassRig.GuestBase + 0x20000;

    private const byte Meshlet = 0x80;

    // A quad is two triangles of the ten a subgroup of 32 vertices has, or four vertices of a meshlet's 32.
    private const byte PerSubgroup = 5;
    private const byte PerMeshlet = 8;

    // The words of an unpacked draw leave the count 0.
    private const byte Alone = 1;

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

        [[mesh]] void gen5_ms(
            Gen5Mesh sharpemu_mesh,
            uint sharpemu_lane [[thread_index_in_threadgroup]],
            uint3 group [[threadgroup_position_in_grid]],
            device const uint* info [[buffer(2)]])
        {
            if (sharpemu_lane != 0)
            {
                return;
            }

            const uint per_group = max(info[19], 1u);
            const uint first = group.y * per_group;
            const bool past = first >= info[6] || group.x != 0u;
            const uint instances = past ? 1u : min(per_group, info[6] - first);
            const float depth = past ? 1.0f : float(per_group + (info[16] != 0u ? {{Meshlet}}u : 0u)) / 255.0f;
            for (uint i = 0; i < instances; i++)
            {
                const float left = past ? 0.0f : float(info[7] + first + i);
                const float right = past ? {{Columns}}.0f : left + 1.0f;
                for (uint corner = 0; corner < 4u; corner++)
                {
                    Gen5MsOut out = {};
                    out.sharpemu_position = float4(
                        ((corner & 1u) != 0u ? right : left) / {{Columns / 2}}.0f - 1.0f, (corner & 2u) != 0u ? 1.0f : -1.0f, depth, 1.0f);
                    sharpemu_mesh.set_vertex(i * 4u + corner, out);
                }

                const uint quad[6] = { 0u, 1u, 2u, 2u, 1u, 3u };
                for (uint index = 0; index < 6u; index++)
                {
                    sharpemu_mesh.set_index(i * 6u + index, i * 4u + quad[index]);
                }
            }

            sharpemu_mesh.set_primitive_count(instances * 2u);
        }
        """;

    private readonly int _pack = LiveSwitches.PackMeshInstances.Value;

    public void Dispose() => LiveSwitches.PackMeshInstances.SetNow(_pack);

    [Theory]
    [InlineData(true, false, PerSubgroup)]
    [InlineData(true, true, Alone)]
    [InlineData(false, false, Alone)]
    [InlineData(false, true, Alone)]
    public void ADrawWithCountsPacksUnlessItIsAskedNotTo(bool enabled, bool breaks, byte perGroup)
    {
        if (!RequireDevice()) return;
        LiveSwitches.PackMeshInstances.SetNow(enabled ? 1 : 0);
        using var scene = new Scene(Device.Value);
        // No index buffer address, so no cached meshlets.
        scene.Clear();
        scene.Draw(first: 1, instances: 7, breaks, meshlets: false);
        scene.Expect(perGroup, 1, 7);
        scene.Clear();
        scene.Draw(first: 1, instances: 7, breaks, meshlets: true);
        scene.Expect((byte)(Meshlet + (perGroup == Alone ? Alone : PerMeshlet)), 1, 7);
        // One instance has no other to share with.
        scene.Clear();
        scene.Draw(first: 3, instances: 1, breaks, meshlets: false);
        scene.Expect(Alone, 3, 1);
    }

    [Theory]
    [InlineData(true, true, false, true)]
    [InlineData(false, true, false, true)]
    [InlineData(true, true, true, false)]
    [InlineData(false, true, true, false)]
    [InlineData(true, false, false, false)]
    [InlineData(false, false, false, false)]
    public void ALaunchOfARecordPacksUnlessItIsAskedNotTo(bool inPass, bool enabled, bool breaks, bool packs)
    {
        if (!RequireDevice()) return;
        LiveSwitches.PackMeshInstances.SetNow(enabled ? 1 : 0);
        using var scene = new Scene(Device.Value, inPass);
        scene.Name(record: 0, first: 1, instances: 7);
        // The third launch is offered the meshlets of the range the first two named (MetalIndirectMeshletTests).
        for (var frame = 0; frame < 3; frame++)
        {
            scene.Clear();
            scene.DrawRecord(0, breaks);
            scene.Expect(
                frame < 2 ? packs ? PerSubgroup : Alone : (byte)(Meshlet + (packs ? PerMeshlet : Alone)), 1, 7);
        }
    }

    // Launches written ahead for the draws of a pass keep the packing each of them was drawn with, and a draw that has
    // changed its own since is launched again.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void LaunchesWrittenAheadPackAsTheirOwnDrawsDo(bool inPass)
    {
        if (!RequireDevice()) return;
        LiveSwitches.PackMeshInstances.SetNow(1);
        using var scene = new Scene(Device.Value, inPass);
        scene.Name(record: 0, first: 0, instances: 3);
        scene.Name(record: 1, first: 4, instances: 4);
        for (var frame = 0; frame < 6; frame++)
        {
            var swapped = frame >= 4;
            scene.Clear();
            scene.DrawRecord(0, breaks: swapped);
            scene.DrawRecord(1, breaks: !swapped);
            var columns = scene.ReadColumns().Select(value => (byte)(value & ~Meshlet)).ToArray();
            byte[] expected = [.. Enumerable.Repeat(Packed(swapped), 3), 0, .. Enumerable.Repeat(Packed(!swapped), 4)];
            Assert.True(expected.SequenceEqual(columns), $"frame {frame}: {string.Join(",", columns)}");
            byte Packed(bool breaks) => breaks ? Alone : frame < 2 ? PerSubgroup : PerMeshlet;
        }
    }

    private static bool RequireDevice()
    {
        var demanded = Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1";
        if (Device.Value != 0 && (demanded || !DrawsNoMeshes.Value)) return true;
        Assert.False(demanded, "This test needs a Metal device.");
        return false;
    }

    // The paravirtual device of hosted CI runners has no setMeshBuffer (MetalIndirectMeshletTests).
    private static readonly Lazy<bool> DrawsNoMeshes = new(() => Marshal.PtrToStringUTF8(MetalNative.Send(
            MetalNative.Send(Device.Value, MetalNative.Selector("name")), MetalNative.Selector("UTF8String")))
        ?.Contains("Paravirtual", StringComparison.OrdinalIgnoreCase) ?? false);

    private sealed class Scene : IDisposable
    {
        private const ulong IndexBytes = IndexCount * sizeof(uint);
        private readonly MetalPassRig _rig;
        private readonly PipelineHandle _pipeline;
        private readonly PipelineHandle _clear;
        private readonly MetalPassRig.Target _target;

        public Scene(nint device, bool inPass = true)
        {
            _rig = new MetalPassRig(device, 0x40000);
            _rig.Host.LaunchesInPass = inPass;
            _target = _rig.MakeTarget(Target, GpuFormat.R8G8B8A8Unorm, Size, Size);
            _pipeline = _rig.Host.CreateGraphicsPipeline(_rig.PipelineDescription(
                [GpuFormat.R8G8B8A8Unorm], ["float4(in.position.z, 0, 0, 1)"], meshProgram: (MeshSource, Mesh)));
            _clear = _rig.Pipeline([GpuFormat.R8G8B8A8Unorm], ["float4(0)"]);
            uint[] quad = [0, 1, 2, 2, 1, 3];
            _rig.WriteRaw(Indices, MemoryMarshal.AsBytes(quad.AsSpan()));
        }

        /// <summary>The guest writes a record: these instances of the quad.</summary>
        public void Name(int record, uint first, uint instances)
        {
            uint[] words = [IndexCount, instances, 0, 0, first];
            _rig.WriteRaw(RecordAddress(record), MemoryMarshal.AsBytes(words.AsSpan()));
        }

        public void Clear() => _rig.Draw(_clear, [_target]);

        public void Draw(uint first, uint instances, bool breaks, bool meshlets) => _rig.Draw(
            _pipeline, [_target], bind: host => BindIndices(host, noteSource: meshlets),
            draw: host => host.DrawIndexed(IndexCount, instances, 0, 0, first), breakMeshAtInstance: breaks);

        public void DrawRecord(int record, bool breaks)
        {
            BufferBinding arguments = default;
            _rig.Draw(
                _pipeline,
                [_target],
                bind: host =>
                {
                    BindIndices(host, noteSource: true);
                    var range = host.GuestMemory.Resolve(RecordAddress(record), 20);
                    arguments = host.GuardIndirectIndexedDraw(new BufferBinding((ulong)range.Buffer, range.Offset), IndexCount, []);
                    host.PrepareIndirectDraw(in _pipeline, RecordAddress(record), arguments, indexed: true, IndexCount);
                },
                draw: host => host.DrawIndexedIndirect(arguments),
                breakMeshAtInstance: breaks);
        }

        private static void BindIndices(MetalRenderHost host, bool noteSource)
        {
            ((IRenderHost)host).BindIndexBuffer(host.ObtainBuffer(Indices, IndexBytes, isWritten: false), GpuIndexType.Uint32);
            ((IRenderHost)host).NoteIndexSource(noteSource ? Indices : 0, IndexBytes);
        }

        public void Expect(byte value, int first, int instances)
        {
            var expected = Enumerable.Range(0, Columns).Select(column => column >= first && column < first + instances ? value : (byte)0);
            var drawn = ReadColumns();
            Assert.True(expected.SequenceEqual(drawn), $"columns {string.Join(",", drawn)}, not {instances} of {value} from {first}");
        }

        /// <summary>The red of the middle of each column, once the GPU has finished.</summary>
        public byte[] ReadColumns()
        {
            _rig.Host.FlushAndWaitForGpu();
            var pixels = _rig.Read(_target.Address, _target.Bytes);
            var pitch = pixels.Length / (int)Size;
            return [.. Enumerable.Range(0, Columns).Select(
                column => pixels[((int)Size / 2 * pitch) + (((column * (int)Size / Columns) + ((int)Size / Columns / 2)) * 4)])];
        }

        private static ulong RecordAddress(int record) => Record + ((ulong)record * 32);

        public void Dispose() => _rig.Dispose();
    }
}
