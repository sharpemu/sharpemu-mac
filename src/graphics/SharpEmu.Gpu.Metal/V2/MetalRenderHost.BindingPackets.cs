// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Numerics;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;
using MslImageResourceClass = SharpEmu.ShaderCompiler.Resources.ImageResourceClass;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// What PrepareBindings decodes from a stage's program and snapshot alone, decoded on the resolving thread after the
/// stage's program resolved (IConcurrentResolveHost.PrepareBindingsAhead) and left on the snapshot: per image the
/// texture-memo key, per storage image the T#'s request (ImageRequestBuilders.Texture; a sampled image's is only
/// needed on a memo miss, and the worker builds it then), per sampler the native S# words, and the stage's
/// shader-data words before the dispatch thread limits and call data. A stage of more than 64 images or samplers
/// carries only its shader data. The worker takes it only when it was
/// built for the same program, layout, snapshot and shader base it binds; then it looks the images and samplers up and
/// encodes, and decodes nothing. Anything the build could not decode (a short descriptor, a user register outside the
/// draw's user data, a T# the builder refuses) is left out, and the worker decodes that part itself, failing there if
/// the failure is real.
/// </summary>
internal sealed class MetalBindingPacket
{
    public const int MaximumEntries = 64;

    public MetalBindingPacket(ShaderProgramInfo program, BindingLayout layout, ResourceSnapshot snapshot, ulong shaderBase) =>
        Reset(program, layout, snapshot, shaderBase);

    // What the packet stands for. Written only by the resolving thread, before it publishes the packet on Snapshot, and
    // again only once the worker has handed it back to the pool (MetalRenderHost.RecyclePacket).
    public ShaderProgramInfo Program = null!;
    public BindingLayout Layout = null!;
    public ResourceSnapshot Snapshot = null!;
    public ulong ShaderBase;

    // The decoded entries one after the other, without a place for those that are not: a stage has many images and few of
    // them are storage, and one resolution is some hundred bytes. Read through MemoKey, Resolution and Sampler. Capacities
    // may exceed the stage's counts on a recycled packet.
    private MetalRenderHost.TextureMemoKey[] _memoKeys = [];
    private TextureRequestResolution[] _resolutions = [];
    private SamplerDescriptorWords[] _samplers = [];

    // Bit n: image or sampler n was decoded.
    public ulong MemoKeyMask;
    public ulong ResolutionMask;
    public ulong SamplerMask;

    // The stage's shader data, ShaderDataCount words of ShaderData, when HasShaderData.
    public uint[] ShaderData = [];
    public int ShaderDataCount;
    public bool HasShaderData;
    public long BuildTicks;

    // A later job found this packet on its snapshot and built none of its own (the resolving thread's reuse): the
    // worker leaves it there for that draw rather than recycling it.
    public volatile bool Shared;

    public void Reset(ShaderProgramInfo program, BindingLayout layout, ResourceSnapshot snapshot, ulong shaderBase)
    {
        Program = program;
        Layout = layout;
        Snapshot = snapshot;
        ShaderBase = shaderBase;
        MemoKeyMask = 0;
        ResolutionMask = 0;
        SamplerMask = 0;
        ShaderDataCount = 0;
        HasShaderData = false;
        BuildTicks = 0;
        Shared = false;
    }

    // Back to the pool: it names nothing until its next use. Thousands of pooled packets would otherwise keep the last
    // snapshot of each alive, and every collection would trace them.
    public void ReleaseReferences()
    {
        Program = null!;
        Layout = null!;
        Snapshot = null!;
    }

    // Entries are added in the order of their index, each at most once.
    public ref MetalRenderHost.TextureMemoKey AddMemoKey(int index) => ref Add(ref _memoKeys, ref MemoKeyMask, index);

    public ref TextureRequestResolution AddResolution(int index) => ref Add(ref _resolutions, ref ResolutionMask, index);

    public ref SamplerDescriptorWords AddSampler(int index) => ref Add(ref _samplers, ref SamplerMask, index);

    // Only for an index whose Has… is true.
    public ref readonly MetalRenderHost.TextureMemoKey MemoKey(int index) => ref _memoKeys[Place(MemoKeyMask, index)];

    public ref readonly TextureRequestResolution Resolution(int index) => ref _resolutions[Place(ResolutionMask, index)];

    public ref readonly SamplerDescriptorWords Sampler(int index) => ref _samplers[Place(SamplerMask, index)];

    private static int Place(ulong mask, int index) => BitOperations.PopCount(mask & ((1UL << index) - 1));

    private static ref T Add<T>(ref T[] entries, ref ulong mask, int index)
    {
        Debug.Assert(index < MaximumEntries && mask >> index == 0);
        var place = BitOperations.PopCount(mask);
        if (place == entries.Length)
        {
            Array.Resize(ref entries, Math.Max(2, place * 2));
        }

        mask |= 1UL << index;
        return ref entries[place];
    }

    public bool HasMemoKey(int index) => index < MaximumEntries && (MemoKeyMask & (1UL << index)) != 0;

    public bool HasResolution(int index) => index < MaximumEntries && (ResolutionMask & (1UL << index)) != 0;

    public bool HasSampler(int index) => index < MaximumEntries && (SamplerMask & (1UL << index)) != 0;
}

internal sealed partial class MetalRenderHost
{
    /// <summary>
    /// Draws' binding packets: the resolving thread decodes each resolved stage's image requests, memo keys, samplers
    /// and shader-data words (MetalBindingPacket), and the worker's PrepareBindings checks and uses them.
    /// SHARPEMU_METAL_V2_DRAW_PACKETS=0 decodes every draw stage on the worker, exactly as before.
    /// </summary>
    internal static readonly bool DrawBindingPackets =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DRAW_PACKETS") != "0";

    /// <summary>
    /// A prefetched dispatch's binding decode joins its program resolution in the same job (the compute stage's
    /// MetalBindingPacket). SHARPEMU_METAL_V2_DISPATCH_PACKETS=0 decodes every dispatch on the worker, exactly as before.
    /// </summary>
    internal static readonly bool DispatchBindingPackets =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DISPATCH_PACKETS") != "0";

    /// <summary>
    /// The worker hands a packet it took back to a pool once PrepareBindings is done with it, after unlinking it from its
    /// snapshot, and the resolving thread builds the next packets into pooled ones: a packet a draw stage was ~300 bytes
    /// of the resolving thread's allocations, and the collections they caused stopped the worker too.
    /// SHARPEMU_METAL_V2_PACKET_POOL=0 allocates every packet and leaves it on its snapshot.
    /// </summary>
    internal static readonly bool PacketPool =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_PACKET_POOL") != "0";

    // Per host, for tests that compare both paths in one process.
    internal bool DrawPacketsEnabled = DrawBindingPackets;
    internal bool DispatchPacketsEnabled = DispatchBindingPackets;
    internal bool PacketPoolEnabled = PacketPool;

    // The pool has to cover what is in flight: the resolving thread works thousands of draws ahead of the worker (a full
    // command queue holds DeferredCommandThread.MaxOutstanding items, two stages each), so it empties a pool of 512 in one run
    // ahead, allocates the rest of the run, and the worker then has nowhere to return them to. At most this many packets of
    // the largest stages seen are kept (some KB each). SHARPEMU_METAL_V2_PACKET_POOL_DEEP=0 keeps 512.
    private static int PacketPoolLimit => LiveSwitches.DeepPacketPool.Value != 0 ? DeepPacketPoolLimit : ShallowPacketPoolLimit;

    private const int ShallowPacketPoolLimit = 512;
    internal const int DeepPacketPoolLimit = 8192;
    // Lock-free: the worker returns a packet per stage of every draw while the resolving threads rent them, and a
    // lock both take contends. The queue reuses its ring, so a pool under its limit allocates nothing.
    private readonly System.Collections.Concurrent.ConcurrentQueue<MetalBindingPacket> _packetPool = new();
    private int _packetPoolCount;

    internal enum PacketRefusal
    {
        // The snapshot carries no packet: its stage was resolved on the worker, or the build is still running.
        None,
        // The packet was built for another program (a snapshot shared by programs) or another layout.
        Program,
        // The same program and snapshot under another shader base.
        ShaderBase,
        Count,
    }

    private const int PacketDraw = 0;
    private const int PacketDispatch = 1;

    // [kind]: built and reused (a matching packet already on the snapshot) on the resolving thread; taken, refused by
    // reason and the build time of the taken packets (the decode the worker no longer does) on the worker.
    private readonly long[] _packetsBuilt = new long[2];
    private readonly long[] _packetsReused = new long[2];
    private readonly long[] _packetsTaken = new long[2];
    private readonly long[] _packetSavedTicks = new long[2];
    private readonly long[,] _packetRefusals = new long[2, (int)PacketRefusal.Count];

    void IConcurrentResolveHost.PrepareBindingsAhead(in ShaderStageResources stage, bool dispatch)
    {
        if (!(dispatch ? DispatchPacketsEnabled : DrawPacketsEnabled) ||
            stage.Program is not { Resources: { } resources, Bindings: { } layout } program || stage.Resources is not { } snapshot)
        {
            return;
        }

        var kind = dispatch ? PacketDispatch : PacketDraw;
        if (Volatile.Read(ref snapshot.BindingPacket) is MetalBindingPacket held && ReferenceEquals(held.Snapshot, snapshot) &&
            ReferenceEquals(held.Program, program) && ReferenceEquals(held.Layout, layout) && held.ShaderBase == stage.ShaderBase)
        {
            // Should the worker have recycled it meanwhile, the snapshot no longer names it and this draw decodes itself.
            held.Shared = true;
            Interlocked.Increment(ref _packetsReused[kind]);
            return;
        }

        // The build time only feeds the saved_ms counter: timed on one build in PacketTimingSample (scaled), two
        // clock reads per stage were a few percent of the resolving thread.
        var timed = !CheapPacketHandOff || (++t_packetBuilds & (PacketTimingSample - 1)) == 0;
        var started = timed ? Stopwatch.GetTimestamp() : 0;
        MetalBindingPacket? packet;
        try
        {
            packet = BuildBindingPacket(program, resources, layout, snapshot, stage.ShaderBase, PacketPoolEnabled ? RentPacket() : null);
        }
        catch
        {
            // Never the job's failure: the worker decodes the stage itself.
            packet = null;
        }

        if (packet is null)
        {
            return;
        }

        packet.BuildTicks = timed ? (Stopwatch.GetTimestamp() - started) * (CheapPacketHandOff ? PacketTimingSample : 1) : 0;
        Volatile.Write(ref snapshot.BindingPacket, packet);
        Interlocked.Increment(ref _packetsBuilt[kind]);
    }

    // PrepareBindings' decode, from the program and snapshot alone: null when they do not match (the worker fails there).
    // A recycled packet (reuse) is filled in place.
    internal static MetalBindingPacket? BuildBindingPacket(
        ShaderProgramInfo program, SpecializedResourceInfo resources, BindingLayout layout, ResourceSnapshot snapshot, ulong shaderBase,
        MetalBindingPacket? reuse = null)
    {
        var info = resources.Info;
        if (snapshot.Images.Length != info.Images.Count || snapshot.Samplers.Length != info.Samplers.Count ||
            snapshot.Buffers.Length != info.Buffers.Count)
        {
            return null;
        }

        var packet = reuse ?? new MetalBindingPacket(program, layout, snapshot, shaderBase);
        packet.Reset(program, layout, snapshot, shaderBase);
        var images = info.Images.Count <= MetalBindingPacket.MaximumEntries ? info.Images.Count : 0;
        for (var index = 0; index < images; index++)
        {
            var image = info.Images[index];
            var words = BoundImageWords(image, snapshot.Images[index]);
            var shape = ShapeOf(image);
            if (image.ResourceClass != MslImageResourceClass.Storage)
            {
                // Only TryTextureMemo reads a sampled image's key; a storage image is never memoised.
                if (words.Length >= 8)
                {
                    packet.AddMemoKey(index) =
                        new TextureMemoKey(words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7], shape);
                }

                continue;
            }

            if (words.Length >= 4)
            {
                try
                {
                    TextureRequestResolution resolution;
                    using (ImageRequestBuilders.RejectInvalidDescriptors())
                    {
                        resolution = ImageRequestBuilders.Texture(words, shape);
                        resolution.Request.Description.Validate();
                    }

                    packet.AddResolution(index) = resolution;
                }
                catch
                {
                    // A T# the builder refuses: the worker resolves it again, and ResolveDirectTexture binds one that
                    // describes no texture as null, counted and warned.
                }
            }
        }

        var samplers = info.Samplers.Count <= MetalBindingPacket.MaximumEntries ? info.Samplers.Count : 0;
        for (var index = 0; index < samplers; index++)
        {
            var words = snapshot.Samplers[index];
            if (words.Length >= 4)
            {
                packet.AddSampler(index) = NativeSamplerWords(info.Samplers[index], words);
            }
        }

        var shaderDwords = checked((int)layout.ShaderDataDwordCount);
        if (packet.ShaderData.Length < shaderDwords)
        {
            packet.ShaderData = new uint[BitOperations.RoundUpToPowerOf2((uint)shaderDwords)];
        }
        else
        {
            Array.Clear(packet.ShaderData, 0, shaderDwords);
        }

        packet.ShaderDataCount = shaderDwords;
        packet.HasShaderData = WriteStageShaderData(packet.ShaderData, program, layout, info, snapshot, shaderBase);

        return packet;
    }

    // The packet the stage's snapshot carries when it was built for this program, layout and shader base, or null.
    private MetalBindingPacket? TakeBindingPacket(in ShaderStageResources stage, ShaderProgramInfo program, bool compute)
    {
        if (!(compute ? DispatchPacketsEnabled : DrawPacketsEnabled))
        {
            return null;
        }

        var kind = compute ? PacketDispatch : PacketDraw;
        var snapshot = stage.Resources;
        var packet = Volatile.Read(ref snapshot.BindingPacket) as MetalBindingPacket;
        var refusal = ClassifyPacket(packet, program, snapshot, stage.ShaderBase);
        if (refusal != PacketRefusal.Count)
        {
            // The worker is the only thread that takes packets, so its counters need no interlocked adds (the report's
            // exchange may lose a count across a window edge).
            if (CheapPacketHandOff) _packetRefusals[kind, (int)refusal]++;
            else Interlocked.Increment(ref _packetRefusals[kind, (int)refusal]);
            return null;
        }

        if (CheapPacketHandOff)
        {
            _packetsTaken[kind]++;
            _packetSavedTicks[kind] += packet!.BuildTicks;
        }
        else
        {
            Interlocked.Increment(ref _packetsTaken[kind]);
            Interlocked.Add(ref _packetSavedTicks[kind], packet!.BuildTicks);
        }

        return packet;
    }

    // Packets the pool had none for, since the last report.
    private long _packetsAllocated;

    internal long PacketsAllocated => Interlocked.Read(ref _packetsAllocated);

    private MetalBindingPacket? RentPacket()
    {
        if (!_packetPool.TryDequeue(out var packet))
        {
            Interlocked.Increment(ref _packetsAllocated);
            return null;
        }

        Interlocked.Decrement(ref _packetPoolCount);
        return packet;
    }

    // On the worker, once PrepareBindings is done with a packet it took. The snapshot stops naming it first, so no later
    // take finds it while the resolving thread fills it again; the worker is the only thread that takes packets. One a
    // later job reused stays where it is for that job's draw.
    internal void RecyclePacket(MetalBindingPacket packet)
    {
        if (!PacketPoolEnabled || packet.Shared)
        {
            return;
        }

        // Reused between the check and the unlink, the later draw finds no packet and decodes itself. The resolving thread
        // checks for reuse and rents on one thread, so it never reads a packet it is refilling.
        Interlocked.CompareExchange(ref packet.Snapshot.BindingPacket, null, packet);
        packet.ReleaseReferences();

        if (CheapPacketHandOff)
        {
            // Back to the pool a batch at a time: one count update and a run of enqueues while the queue's tail stays in
            // this core's cache, instead of an interlocked add and an enqueue contending with the resolving thread's
            // rent for every stage of every draw. The resolving thread allocates while the batch fills (at most
            // PacketReturnBatch packets).
            _packetReturns[_packetReturnCount++] = packet;
            if (_packetReturnCount == PacketReturnBatch)
            {
                FlushPacketReturns();
            }

            return;
        }

        // The count runs ahead of the queue by at most the packets in flight; the limit only bounds the pool.
        if (Interlocked.Increment(ref _packetPoolCount) <= PacketPoolLimit)
        {
            _packetPool.Enqueue(packet);
        }
        else
        {
            Interlocked.Decrement(ref _packetPoolCount);
        }
    }

    // The draw or dispatch the stage was resolved for has run, on the worker: a packet it did not bind (its programs were
    // refused, it was skipped, or it repeated the draw before it) goes back as well. A quarter of all packets ended so, and
    // each was a new one of some KB for the resolving thread. Whoever binds the snapshot later decodes it.
    void IConcurrentResolveHost.ReleaseBindingsAhead(in ShaderStageResources stage)
    {
        if (stage.Resources is { } snapshot && Volatile.Read(ref snapshot.BindingPacket) is MetalBindingPacket packet &&
            ReferenceEquals(packet.Snapshot, snapshot) && !packet.Shared)
        {
            _packetsReleased++;
            RecyclePacket(packet);
        }
    }

    // Packets returned unbound since the last report. The worker's.
    private long _packetsReleased;

    // SHARPEMU_METAL_V2_PACKET_HANDOFF=0 counts and returns every packet with interlocked operations, as before.
    internal static readonly bool CheapPacketHandOff =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_PACKET_HANDOFF") != "0";

    private const int PacketReturnBatch = 32;
    private const int PacketTimingSample = 16;
    private readonly MetalBindingPacket[] _packetReturns = new MetalBindingPacket[PacketReturnBatch];
    private int _packetReturnCount;

    [ThreadStatic]
    private static uint t_packetBuilds;

    // Worker only.
    private void FlushPacketReturns()
    {
        var count = _packetReturnCount;
        _packetReturnCount = 0;
        if (count == 0)
        {
            return;
        }

        var room = PacketPoolLimit - Volatile.Read(ref _packetPoolCount);
        var keep = Math.Clamp(room, 0, count);
        if (keep != 0)
        {
            Interlocked.Add(ref _packetPoolCount, keep);
            for (var index = 0; index < keep; index++)
            {
                _packetPool.Enqueue(_packetReturns[index]);
            }
        }

        Array.Clear(_packetReturns, 0, count);
    }

    // Count when the packet stands for the stage; otherwise why it does not.
    internal static PacketRefusal ClassifyPacket(MetalBindingPacket? packet, ShaderProgramInfo program, ResourceSnapshot snapshot, ulong shaderBase) =>
        packet is null || !ReferenceEquals(packet.Snapshot, snapshot) ? PacketRefusal.None
        : !ReferenceEquals(packet.Program, program) || !ReferenceEquals(packet.Layout, program.Bindings) ? PacketRefusal.Program
        : packet.ShaderBase != shaderBase ? PacketRefusal.ShaderBase
        : PacketRefusal.Count;

    private string FormatPacketCounters()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        string Kind(int kind, string name) =>
            $"{name}_packets=(built={Interlocked.Exchange(ref _packetsBuilt[kind], 0)},reused={Interlocked.Exchange(ref _packetsReused[kind], 0)}," +
            $"taken={Interlocked.Exchange(ref _packetsTaken[kind], 0)},refused=(none={Interlocked.Exchange(ref _packetRefusals[kind, (int)PacketRefusal.None], 0)}," +
            $"program={Interlocked.Exchange(ref _packetRefusals[kind, (int)PacketRefusal.Program], 0)}," +
            $"base={Interlocked.Exchange(ref _packetRefusals[kind, (int)PacketRefusal.ShaderBase], 0)})," +
            $"saved_ms={(Interlocked.Exchange(ref _packetSavedTicks[kind], 0) * 1000.0 / Stopwatch.Frequency).ToString("F1", culture)})";
        return $" {Kind(PacketDraw, "draw")} {Kind(PacketDispatch, "dispatch")} packets_allocated={Interlocked.Exchange(ref _packetsAllocated, 0)} " +
            $"packets_released={Interlocked.Exchange(ref _packetsReleased, 0)}";
    }
}
