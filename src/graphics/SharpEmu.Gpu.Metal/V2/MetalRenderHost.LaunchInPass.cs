// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Metal;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The launches of indirect mesh draws and rectangle lists, written inside the draw's own render pass.
/// </summary>
/// <remarks>
/// <para>
/// The launch kernel (MetalRenderHost.MeshIndirect.cs) needs a compute encoder, so the first such draw of a pass ran one
/// ahead of the pass, and a draw whose launch it had not predicted ended the pass for another: one title cut one
/// 2048x8192 shadow pass about 40 times in a row, each piece a single draw that loads and stores 32 MB, and wrote ~250
/// launches a frame in encoders of their own.
/// </para>
/// <para>
/// Here the same arithmetic runs in a vertex function of a point draw without rasterization, recorded in the pass ahead
/// of the first draw that needs it, with a buffer barrier behind it. As for the draw guard (MetalRenderHost.IndirectGuard.cs)
/// the vertex count and the launch slots are host memory the GPU reads when it runs the pass, so the later draws of the
/// pass add their slots to the same point draw and record nothing of their own: no draw is predicted, and none ends the
/// pass. They may while no vertex stage of the pass has stored to memory since: only such a store could have changed a
/// record behind the point draw (every other GPU write takes an encoder of its own, and a pass ends before a draw that
/// reads what its fragment stages stored).
/// </para>
/// <para>
/// A launch is now written for the draw that uses it, not for a later one the guest may not have submitted, so cached
/// meshlets need no second look (MeshletsStillHold), and a draw may join an open pass as one with CPU counts does.
/// SHARPEMU_METAL_V2_LAUNCH_IN_PASS=0 writes launches in compute encoders ahead of the pass again.
/// </para>
/// </remarks>
internal sealed partial class MetalRenderHost
{
    // Launches of one point draw: with its header, 16.25 KiB of ring.
    private const int InPassLaunchSlots = 64;

    // The point draw's vertex buffers. DrawGuardSlot's rule holds for both: no vertex program keeps state there across draws.
    private const int InPassObservedSlot = 29;
    private const int InPassLaunchSlot = 30;

    private const nuint LaunchReadStages = Mtl.RenderStageVertex | Mtl.RenderStageObject | Mtl.RenderStageMesh;

    private const string InPassLaunchFunction = "sharpemu_mesh_indirect_in_pass";

    // The kernel's own source with its entry changed, so that the two cannot come to different launches. It is changed here
    // and not beside the kernel because the translator assembly's code is part of the compiled archives' identity. A slot
    // names its record by address: records of one point draw lie in any buffer.
    private static readonly (string From, string To)[] InPassLaunchEdits =
    [
        ("struct sharpemu_mesh_launch_params", """
            struct sharpemu_mesh_launch_source
            {
                const device uint* arguments;
            };

            struct sharpemu_mesh_launch_params
            """),
        ($"kernel void {Gen5MslMeshLaunch.KernelFunction}(", $"vertex void {InPassLaunchFunction}("),
        ("device const uchar* records [[buffer(0)]],", ""),
        ("device uint* slots [[buffer(1)]],", $"device uint* slots [[buffer({InPassLaunchSlot})]],"),
        ("device uint* observed [[buffer(2)]],", $"device uint* observed [[buffer({InPassObservedSlot})]],"),
        ("uint slot_index [[thread_position_in_grid]]", "uint slot_index [[vertex_id]]"),
        ("reinterpret_cast<const device uint*>(records + offset)",
            $"reinterpret_cast<const device sharpemu_mesh_launch_source*>(block + {Gen5MslMeshLaunch.ParametersByteOffset / 4}u)->arguments"),
    ];

    /// <summary>The launch kernel as a vertex function; null when the kernel's source has no place for one of the changes.</summary>
    internal static string? InPassLaunchSource(string kernelSource)
    {
        foreach (var (from, to) in InPassLaunchEdits)
        {
            var at = kernelSource.IndexOf(from, StringComparison.Ordinal);
            if (at < 0 || kernelSource.IndexOf(from, at + 1, StringComparison.Ordinal) >= 0)
            {
                return null;
            }

            kernelSource = kernelSource.Replace(from, to, StringComparison.Ordinal);
        }

        return kernelSource;
    }

    // One recorded point draw and the slots given to it so far; slots are only added while its encoder is open.
    private unsafe struct InPassLaunchBatch
    {
        private byte* _contents;
        public MetalGuestRange Slots;
        public int Count;

        // What a later draw may add its slot under: the render pass, and the vertex stores recorded in it.
        public long Scope;
        public long Stores;

        public void Open(in MetalGuestRange list, Span<byte> contents, long scope, long stores)
        {
            // MTLDrawPrimitivesIndirectArguments: no vertex yet, one instance.
            contents[..(int)Gen5MslMeshLaunch.SlotBytes].Clear();
            _contents = (byte*)Unsafe.AsPointer(ref MemoryMarshal.GetReference(contents));
            ((uint*)_contents)[1] = 1;
            Slots = list with { Offset = list.Offset + Gen5MslMeshLaunch.SlotBytes, GpuAddress = list.GpuAddress + Gen5MslMeshLaunch.SlotBytes };
            Count = 0;
            Scope = scope;
            Stores = stores;
        }

        public readonly bool Takes(long scope, long stores) =>
            _contents != null && Scope == scope && Stores == stores && Count < InPassLaunchSlots;

        // The next slot, cleared, and its parameters. The point draw does not run it before Commit: a slot without parameters
        // names a record at address 0.
        public readonly MetalGuestRange Next(out Span<uint> parameters)
        {
            var offset = (ulong)Count * Gen5MslMeshLaunch.SlotBytes;
            var slot = new Span<byte>(_contents + Gen5MslMeshLaunch.SlotBytes + offset, (int)Gen5MslMeshLaunch.SlotBytes);
            slot.Clear();
            parameters = MemoryMarshal.Cast<byte, uint>(slot.Slice(
                (int)Gen5MslMeshLaunch.ParametersByteOffset, Gen5MslMeshLaunch.ParameterDwords * sizeof(uint)));
            return new MetalGuestRange(Slots.Buffer, Slots.Offset + offset, Gen5MslMeshLaunch.SlotBytes, Slots.GpuAddress + offset);
        }

        public void Commit() => *(uint*)_contents = (uint)++Count;
    }

    private nint _inPassLaunchPipeline;
    private InPassLaunchBatch _inPassLaunches;

    // The draws PrepareIndirectDraw let write their launches in the pass: the first record of its run.
    private IndirectLaunchKey? _inPassLaunch;

    // _vertexStoreDraws when the open pass began.
    private long _passVertexStores;

    private long _inPassLaunchDraws;
    private long _inPassLaunchRecords;

    private bool? _launchesInPassOverride;

    /// <summary>The live switch, or what a test set for this host. Asked per draw: a change needs no reset.</summary>
    internal bool LaunchesInPass
    {
        get => _launchesInPassOverride ?? LiveSwitches.LaunchInPass.Value != 0;
        set => _launchesInPassOverride = value;
    }

    /// <summary>Point draws recorded for launches in the pass, and the launches they wrote, for tests.</summary>
    internal (long Draws, long Launches) InPassLaunchCounts =>
        (Interlocked.Read(ref _inPassLaunchDraws), Interlocked.Read(ref _inPassLaunchRecords));

    private string TakeInPassLaunches() =>
        $"indirect_in_pass={Interlocked.Exchange(ref _inPassLaunchDraws, 0)}/{Interlocked.Exchange(ref _inPassLaunchRecords, 0)}";

    // Before ApplyGraphicsState of an indirect draw, which puts back the pipeline and vertex buffers the point draw replaces.
    private void EncodeLaunchInPass(BufferBinding arguments)
    {
        if (_inPassLaunch is not { } first)
        {
            return;
        }

        // The draw's pipeline is by now its variant for the open pass when it joined one.
        var entry = _pendingGraphicsPipeline ?? throw Fatal("An indirect launch has no bound Metal render pipeline state.");
        var guarded = GuardedRecord(arguments) >= 0;
        var record = UnguardedRecord(arguments);
        if (record.Handle != first.Buffer)
        {
            throw Fatal($"An indirect draw reached the pass with another argument buffer than it was prepared with: pipeline={entry.Id} {entry.Profile}.");
        }

        var key = first with { Entry = entry, Offset = record.Offset, Address = first.Address + (record.Offset - first.Offset) };
        NameSubmissionResidents(_renderEncoder, DrawGuardStages, ResidentMarkGraphics);
        if (_preparation is not null && _submissionSerial != _preparationSerial)
        {
            KeepRecordForThisSubmission((nint)record.Handle);
        }

        ref var batch = ref _inPassLaunches;
        // The stores counted when the guard was asked for: the draw's own come after its record is read. A draw without a
        // guard cannot tell them apart and shares nothing.
        var stores = guarded ? _drawGuard.VertexStores : -1;
        if (!GuardReadsLateRecords || !guarded || !batch.Takes(_renderPassSerial, stores))
        {
            var list = _guestMemory.Allocate((InPassLaunchSlots + 1) * Gen5MslMeshLaunch.SlotBytes, Gen5MslMeshLaunch.SlotBytes, out var contents);
            batch.Open(in list, contents, _renderPassSerial, stores);
            if (stores != _passVertexStores)
            {
                // A vertex or mesh stage of this pass may have stored to the record.
                MetalV2Native.SendMemoryBarrierStages(
                    _renderEncoder, SelRenderMemoryBarrier, Mtl.BarrierScopeBuffers, LaunchReadStages, Mtl.RenderStageVertex);
            }

            var pipeline = InPassLaunchPipeline();
            MetalNative.SendVoid(_renderEncoder, SelSetRenderPipelineState, pipeline);
            MetalNative.SendSetBuffer(_renderEncoder, SelSetVertexBuffer, ObservedLaunchRanges(), 0, InPassObservedSlot);
            MetalNative.SendSetBuffer(_renderEncoder, SelSetVertexBuffer, batch.Slots.Buffer, (nuint)batch.Slots.Offset, InPassLaunchSlot);
            MetalV2Native.SendDrawIndirect(_renderEncoder, SelDrawIndirect, Mtl.PrimitivePoint, list.Buffer, (nuint)list.Offset);
            MetalV2Native.SendMemoryBarrierStages(
                _renderEncoder, SelRenderMemoryBarrier, Mtl.BarrierScopeBuffers, Mtl.RenderStageVertex, LaunchReadStages);
            _boundGraphicsPipeline = null;
            _boundRenderState = pipeline;
            _boundVertexBuffers[InPassObservedSlot - VertexBufferSlotBase] = -1;
            _boundVertexBuffers[InPassLaunchSlot - VertexBufferSlotBase] = -1;
            Interlocked.Increment(ref _inPassLaunchDraws);
        }

        var slot = batch.Next(out var parameters);
        var address = MetalNative.SendGpuAddress((nint)record.Handle, SelBufferGpuAddress) + record.Offset;
        _launchForDraw = WriteLaunchParameters(parameters, in key, address, slot, ahead: false);
        batch.Commit();
        _launchForDrawKey = key;
        Interlocked.Increment(ref _inPassLaunchRecords);
    }

    // The record is read through its address, which Metal does not see. A commit since the draw was prepared
    // (MetalRenderHost.PreparationCommits.cs) left its buffer to the submission before: named and kept for this one as well.
    private void KeepRecordForThisSubmission(nint buffer)
    {
        _guestMemory.NoteRingBound(buffer);
        if (_guestMemory.NamesWindowsPerCommandBuffer)
        {
            _guestMemory.NameForCommandBuffer([buffer]);
        }
        else
        {
            _ = NameResidentBuffers(_renderEncoder, [buffer], DrawGuardStages);
        }
    }

    private nint InPassLaunchPipeline() =>
        _inPassLaunchPipeline != 0
            ? _inPassLaunchPipeline
            : _inPassLaunchPipeline = BuildGuardPipeline(
                InPassLaunchSource(Gen5MslMeshLaunch.KernelSource) ?? throw Fatal("The launch kernel's source has no place for the in-pass launch."),
                InPassLaunchFunction,
                render: true);

    private void DisposeInPassLaunches()
    {
        if (_inPassLaunchPipeline != 0) MetalNative.SendVoid(_inPassLaunchPipeline, SelRelease);
        _inPassLaunchPipeline = 0;
    }
}
