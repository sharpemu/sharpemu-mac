// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.ShaderCompiler.Metal;

namespace SharpEmu.Gpu.Metal.V2;

// Cached meshlets for a mesh draw whose counts the GPU writes.
//
// The meshlets of an indexed triangle list (MetalMeshletCache) are built on the CPU from the index range, and a draw
// that takes its record on the GPU (MetalRenderHost.MeshIndirect.cs) does not know its range when it is recorded. It
// ran whole-triangle subgroups instead: three vertices of its own per triangle, ten triangles in a subgroup of 32,
// where a meshlet shares the vertices of up to 32. In a game that culls its scene on the GPU that is every shadow and
// depth draw.
//
// What a culling pass decides is how many instances a mesh draws. Its index count and first index stay what they are,
// so the kernel that reads the record stores the range it found (Gen5MslMeshLaunch.WriteObservedSlot), and a later
// launch of the same record over the same index buffer is offered the meshlets of that range. The kernel takes them
// only when the record names exactly the range they were built from; any other record runs whole subgroups, as before.
// A stale or half-written observation therefore costs an unused build and never another range than the record's.
//
// The kernel cannot tell whether the indices are still the ones the meshlets were built from. The draw can: a launch
// written ahead of its draw, which the guest may not have submitted by then, is taken only if they are
// (MeshletsStillHold).
//
// A range is built once a launch that ran after it was seen has found it again. A game that packs the records of what
// it draws into one list puts another mesh behind an address every frame, and each would be hashed and built for a
// launch that names the next one.
//
// SHARPEMU_METAL_V2_INDIRECT_MESHLETS=0 runs whole subgroups for all of them.
internal sealed partial class MetalRenderHost
{
    // Records remembered; the map is dropped and relearnt past this. A kernel still running then may store into an entry
    // that has a new owner, which is an observation like any other.
    private const int MaxObservedLaunches = 8192;

    /// <summary>Test hook: the records remembered, at most <see cref="MaxObservedLaunches"/>.</summary>
    internal int ObservedLaunchLimit { get; set; } = MaxObservedLaunches;

    private bool? _indirectMeshletsOverride;

    /// <summary>The live switch, or what a test set for this host. Decided per launch: a change needs no reset.</summary>
    internal bool IndirectMeshletsEnabled
    {
        get => _indirectMeshletsOverride ?? LiveSwitches.IndirectMeshlets.Value != 0;
        set => _indirectMeshletsOverride = value;
    }

    private readonly Dictionary<(ulong Record, ulong Indices), int> _observedLaunches = new();
    // The range each entry held when it was last looked at, and the submission of the launch that looked first.
    private readonly (uint Count, uint FirstIndex, ulong Serial)[] _seenRanges = new (uint, uint, ulong)[MaxObservedLaunches + 1];
    private nint _observedLaunchBuffer;
    private nint _observedLaunchContents;

    private long _indirectMeshlets;
    private long _indirectMeshletsUnseen;
    private long _indirectMeshletsMoved;

    /// <summary>Test hook: launches offered cached meshlets, and launches of a record whose range is not known yet.</summary>
    internal (long Offered, long Unseen) IndirectMeshlets =>
        (Interlocked.Read(ref _indirectMeshlets), Interlocked.Read(ref _indirectMeshletsUnseen));

    private string TakeIndirectMeshlets() =>
        $"indirect_meshlets=[offered:{Interlocked.Exchange(ref _indirectMeshlets, 0)}," +
        $"unseen:{Interlocked.Exchange(ref _indirectMeshletsUnseen, 0)},moved:{Interlocked.Exchange(ref _indirectMeshletsMoved, 0)}]";

    // The buffer the launch kernel stores the ranges it finds in.
    private nint ObservedLaunchRanges()
    {
        if (_observedLaunchBuffer == 0)
        {
            _observedLaunchBuffer = _guestMemory.CreateResidentSharedBuffer(
                (MaxObservedLaunches + 1) * Gen5MslMeshLaunch.ObservedDwords * sizeof(uint), "mesh.observed-launches",
                out _observedLaunchContents, out _);
            unsafe
            {
                new Span<uint>((void*)_observedLaunchContents, (MaxObservedLaunches + 1) * Gen5MslMeshLaunch.ObservedDwords).Clear();
            }
        }

        return _observedLaunchBuffer;
    }

    // Has the kernel observe the launch's index range, and offers it the meshlets of the range it observed last. The
    // meshlets and the range they stand for; nothing when there are none to offer.
    private (MetalMeshletCache.Meshlets Meshlets, uint Indices, uint FirstIndex) OfferMeshlets(
        Span<uint> parameters, in IndirectLaunchKey launch, Gen5MslMeshInfo mesh, bool ahead)
    {
        if (!IndirectMeshletsEnabled || MetalMeshletCache.IsDisabled || !launch.Indexed ||
            launch.IndexAddress == 0 || mesh.HasGeometryHalf || mesh.Amplified || !DrawsTriangleList(launch.Entry, mesh))
        {
            return default;
        }

        _ = ObservedLaunchRanges();
        var observed = (launch.Address, launch.IndexAddress);
        if (!_observedLaunches.TryGetValue(observed, out var slot))
        {
            if (_observedLaunches.Count >= ObservedLaunchLimit)
            {
                _observedLaunches.Clear();
            }

            slot = _observedLaunches.Count + 1;
            _observedLaunches[observed] = slot;
            _seenRanges[slot] = default;
            WriteObservedRange(slot, 0, 0);
        }

        Gen5MslMeshLaunch.WriteObservedSlot(parameters, (uint)slot);
        var (count, firstIndex) = ReadObservedRange(slot);
        if (count == 0)
        {
            Interlocked.Increment(ref _indirectMeshletsUnseen);
            return default;
        }

        var seen = _seenRanges[slot];
        if ((seen.Count, seen.FirstIndex) != (count, firstIndex))
        {
            if (seen.Count != 0)
            {
                Interlocked.Increment(ref _indirectMeshletsMoved);
            }

            seen = (count, firstIndex, SubmissionSerial);
            _seenRanges[slot] = seen;
        }

        if (seen.Serial > CompletedSerialHint)
        {
            Interlocked.Increment(ref _indirectMeshletsUnseen);
            return default;
        }

        if (!TryGetMeshlets(
                launch.Entry, mesh, launch.IndexAddress, launch.IndexSize, launch.IndexType == 2, count, firstIndex,
                out var meshlets, ahead) ||
            meshlets.Count == 0)
        {
            return default;
        }

        Gen5MslMeshLaunch.WriteMeshlets(
            parameters, count, firstIndex, meshlets.Count, meshlets.VertexBase, meshlets.PrimitiveBase,
            Gen5MslMeshLaunch.InstancesPerMeshlet(mesh, meshlets.SoleCounts));
        Interlocked.Increment(ref _indirectMeshlets);
        return (meshlets, count, firstIndex);
    }

    // Whether the meshlets a launch was offered are still those of the indices, for the draw that is about to use it. By
    // now the guest has submitted the draw, and its index binding has waited for what the draw follows.
    private bool MeshletsStillHold(in IndirectLaunchKey key, in IndirectLaunch launch) =>
        key.Entry.Mesh is { } mesh &&
        TryGetMeshlets(
            key.Entry, mesh, key.IndexAddress, key.IndexSize, key.IndexType == 2, launch.MeshletIndices,
            launch.MeshletFirstIndex, out var now) &&
        now.Buffer == launch.Meshlets;

    private void DisposeIndirectMeshlets()
    {
        if (_observedLaunchBuffer != 0)
        {
            _guestMemory.ReleaseMeshletBuffer(_observedLaunchBuffer);
            _observedLaunchBuffer = 0;
        }
    }

    private unsafe (uint Count, uint FirstIndex) ReadObservedRange(int slot)
    {
        var words = (uint*)_observedLaunchContents + (slot * Gen5MslMeshLaunch.ObservedDwords);
        return (Volatile.Read(ref words[0]), Volatile.Read(ref words[1]));
    }

    private unsafe void WriteObservedRange(int slot, uint count, uint firstIndex)
    {
        var words = (uint*)_observedLaunchContents + (slot * Gen5MslMeshLaunch.ObservedDwords);
        Volatile.Write(ref words[0], count);
        Volatile.Write(ref words[1], firstIndex);
    }
}
