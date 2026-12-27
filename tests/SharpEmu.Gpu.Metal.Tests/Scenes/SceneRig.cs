// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Reflection;
using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Gpu;
using SharpEmu.Libs.Gpu.GpuCommands;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A whole emulated GPU for one scene: guest memory, the Metal v2 render host with its
/// command stream and draw translation, and the v2 backend as the process's guest GPU.
/// A scene writes its programs, buffers and textures into guest memory, submits a PM4
/// stream exactly as the guest's command buffer would carry it, and reads its targets back
/// through the host's synchronized guest reads.
/// </summary>
internal sealed unsafe class SceneRig : IDisposable
{
    private const BindingFlags Statics = BindingFlags.Static | BindingFlags.NonPublic;

    private static readonly FieldInfo HeaderTable = typeof(AgcExports).GetField("_shaderHeadersByCode", Statics)!;
    private static readonly FieldInfo FatalHook = typeof(SharpEmu.Libs.Gpu.Scheduling.GpuFatal).GetField("OnFatal", Statics)!;
    private static readonly FieldInfo[] BackendFields =
        new[] { "_factory", "_backendName", "_instance" }.Select(name => typeof(GuestGpu).GetField(name, Statics)!).ToArray();

    private readonly nint _queue;
    private readonly SceneAddressSpace _space = new();
    private readonly PageGuard _pages;

    /// <summary>How often a watch change waited for its protections so far (<see cref="SceneAddressSpace"/>).</summary>
    public int ProtectionConfirmations => _space.Confirmations;
    // One registry for every live rig: a scene may hold two rigs at once, the hook takes
    // one manager, and every rig's memory sits at the same guest span.
    private static readonly object RegistryGate = new();
    private static GuestGpuMemory? _registry;
    private static int _registryUsers;
    private readonly MetalGpuWorkerRelay _relay = new(static () => { });
    private readonly object?[] _savedBackend;
    private readonly object? _savedFatal;
    private readonly List<ulong> _registeredShaders = [];
    private readonly Dictionary<uint[], ulong> _programs = new(ReferenceEqualityComparer.Instance);
    private ulong _submissionId = 1;

    /// <summary>The registered copy of a program, placed on first use.</summary>
    public ulong Program(uint[] code)
    {
        if (!_programs.TryGetValue(code, out var address))
        {
            address = RegisterShader(code);
            _programs[code] = address;
        }

        return address;
    }

    public SceneRig(nint device) : this(device, null)
    {
    }

    /// <summary>A rig whose flips publish to <paramref name="flipTarget"/> (none: a target that keeps nothing).</summary>
    public SceneRig(nint device, IMetalFlipTarget? flipTarget) : this(device, flipTarget, ownMemory: false)
    {
    }

    // A rig with its own guest memory sits at slots of 256 MiB from here, one per live rig: parallel scenes never share a range.
    private const ulong OwnBase = 0x5_0000_0000;
    private const ulong OwnStride = 0x1000_0000;
    // More than two 32 MiB granules: a scene can put a range in a granule nothing else it binds lies in.
    private const ulong OwnLength = 80 * 1024 * 1024;
    private static readonly SortedSet<int> OwnSlots = [];
    private readonly int _ownSlot = -1;
    private readonly string _reachDirectory;

    /// <summary>
    /// A rig with its own guest GPU memory registration when <paramref name="ownMemory"/> is set: the rig's block lives at an
    /// address range no other rig uses (<see cref="SceneMemory.Origin"/>, <see cref="SceneMemory.Length"/>), registered
    /// in the guest GPU memory registry as one mapping, and <see cref="UnmapRange"/> / <see cref="MapRange"/> unmap and map
    /// sub-ranges of it the way the emulator's memory manager does (backing, device-address table, image store). Scenes that
    /// do not ask keep the shared block at <see cref="SceneMemory.Base"/> and are unchanged.
    /// </summary>
    public SceneRig(nint device, IMetalFlipTarget? flipTarget, bool ownMemory)
    {
        if (ownMemory)
        {
            lock (OwnSlots)
            {
                _ownSlot = 0;
                while (!OwnSlots.Add(_ownSlot)) _ownSlot++;
            }

            Memory = new SceneMemory(OwnBase + ((ulong)_ownSlot * OwnStride), OwnLength);
        }
        else
        {
            Memory = new SceneMemory();
        }

        _savedBackend = BackendFields.Select(field => field.GetValue(null)).ToArray();
        // A loud refusal ends the process in the emulator; here it fails the scene instead.
        _savedFatal = FatalHook.GetValue(null);
        FatalHook.SetValue(null, (Action<string>)(message =>
        {
            lock (Fatals)
            {
                Fatals.Add(message);
            }

            throw new SceneFatalException(message);
        }));
        BackendFields[0].SetValue(null, (Func<IGuestGpuBackend>)(() => new MetalV2Backend()));
        BackendFields[1].SetValue(null, "Metal");
        BackendFields[2].SetValue(null, new MetalV2Backend());
        _queue = MetalNative.Send(device, MetalNative.Selector("newCommandQueue"));
        _pages = new PageGuard(_space);
        // The guest GPU memory registry the emulator attaches at boot: the device-address
        // page table a shader dereferences raw guest pointers through is built from its
        // spans, so the scene's block is registered as the guest's mapped memory.
        lock (RegistryGate)
        {
            if (_registryUsers++ == 0)
            {
                _registry = new GuestGpuMemory(new SceneAddressSpace());
                _registry.Register(SceneMemory.Base, SceneMemory.Size, SharpEmu.HLE.GuestPageProtection.Read | SharpEmu.HLE.GuestPageProtection.Write);
                GuestGpuMemoryHook.Attach(_registry);
            }

            if (ownMemory)
            {
                _registry!.Register(Memory.Origin, Memory.Length, SharpEmu.HLE.GuestPageProtection.Read | SharpEmu.HLE.GuestPageProtection.Write);
            }
        }
        Host = new MetalRenderHost(device, _queue, Memory, Memory, _pages, _relay);
        // Whatever the environment says: Memory.Write changes the scene's bytes without a page fault or a notice, so a scene
        // that watches its heap's records turns this on and tells of its writes itself.
        Host.HeapWatchEnabled = false;
        // Each rig learns its device-address reach from nothing: a profile left by earlier scenes or runs would
        // name granules a scene expects to be reached only through what it binds.
        _reachDirectory = Path.Combine(Path.GetTempPath(), $"sharpemu-scene-reach-{Guid.NewGuid():N}");
        Host.ReachProfileDirectory = _reachDirectory;
        _relay.BindCurrentThread();
        Host.InitializeCommandStream(flipTarget ?? new FlipTarget());
    }

    public SceneMemory Memory { get; }

    /// <summary>Whether this rig registered a block of its own (see the constructor).</summary>
    public bool OwnsMemory => _ownSlot >= 0;

    /// <summary>Every GPU fatal raised while this rig ran (each also threw <see cref="SceneFatalException"/>).</summary>
    public List<string> Fatals { get; } = [];

    public MetalRenderHost Host { get; }

    // Since upstream ae261989d the table holds the descriptor captured at registration (ShaderDescriptorSnapshot), not its address.
    private static ConcurrentDictionary<ulong, SharpEmu.Libs.Gpu.Pipelines.ShaderDescriptorSnapshot> Headers =>
        (ConcurrentDictionary<ulong, SharpEmu.Libs.Gpu.Pipelines.ShaderDescriptorSnapshot>)HeaderTable.GetValue(null)!;

    /// <summary>
    /// Places a program in guest memory and registers its AGC shader header, as
    /// sceAgcCreateShader leaves it: code size, user-data block and input semantics. The user-data block names no direct
    /// resources (offset table null, count 0 at +0x2C) unless their user-data words are given, 0xFFFF for none.
    /// </summary>
    public ulong RegisterShader(uint[] code, uint[]? inputSemantics = null, ushort[]? directResources = null)
    {
        var codeAddress = Memory.Upload<uint>(code, 256);
        var userDataBlock = new byte[0x40];
        if (directResources is not null)
        {
            BitConverter.TryWriteBytes(userDataBlock.AsSpan(0x00), Memory.Upload<ushort>(directResources, 16));
            BitConverter.TryWriteBytes(userDataBlock.AsSpan(0x2C), (ushort)directResources.Length);
        }

        var userData = Memory.Upload(userDataBlock, 16);
        var semantics = inputSemantics is { Length: > 0 } ? Memory.Upload<uint>(inputSemantics, 16) : 0UL;
        var header = new byte[0x60];
        var words = MemoryMarshal.Cast<byte, uint>(header.AsSpan());
        words[0] = 0x34333231;
        words[1] = 0x18;
        BitConverter.TryWriteBytes(header.AsSpan(0x08), userData);
        BitConverter.TryWriteBytes(header.AsSpan(0x10), codeAddress);
        BitConverter.TryWriteBytes(header.AsSpan(0x30), semantics);
        BitConverter.TryWriteBytes(header.AsSpan(0x44), (uint)(code.Length * 4));
        BitConverter.TryWriteBytes(header.AsSpan(0x50), (ushort)(inputSemantics?.Length ?? 0));
        var headerAddress = Memory.Upload(header, 16);
        if (!SharpEmu.Libs.Gpu.Pipelines.ShaderDescriptorSnapshot.TryCapture(Memory, headerAddress, out var snapshot))
        {
            throw new InvalidOperationException($"The scene's shader header at 0x{headerAddress:X16} could not be captured.");
        }

        Headers[codeAddress] = snapshot;
        _registeredShaders.Add(codeAddress);
        return codeAddress;
    }

    /// <summary>
    /// Unmaps a sub-range of an own-memory rig the way the memory manager does: the image store drops what it holds there, the
    /// registry stops listing it (the device-address table is rebuilt without it) and the backing no longer reads or writes it.
    /// Drains the GPU first, as an unmap waits for the queue.
    /// </summary>
    public void UnmapRange(ulong address, ulong size)
    {
        RequireOwnMemory();
        Drain();
        var end = address + size;
        foreach (var (start, stop) in Memory.MappedRanges())
        {
            var from = Math.Max(start, address);
            var to = Math.Min(stop, end);
            if (from >= to) continue;
            ((IGuestImageStore)Host.ImageCache).Unregister(from, to - from);
            lock (RegistryGate) _registry!.Unregister(from, to - from);
        }

        Memory.UnmapRange(address, size);
    }

    /// <summary>
    /// Maps a sub-range of an own-memory rig (new guest mapping): the backing reads it, the registry lists it, and the image
    /// store is told the mapped bytes are new, as GuestGpuMemory.Register does.
    /// </summary>
    public void MapRange(ulong address, ulong size)
    {
        RequireOwnMemory();
        var end = address + size;
        var holes = Memory.UnmappedRanges;
        Memory.MapRange(address, size);
        foreach (var (start, stop) in holes)
        {
            var from = Math.Max(start, address);
            var to = Math.Min(stop, end);
            if (from >= to) continue;
            lock (RegistryGate)
                _registry!.Register(from, to - from, SharpEmu.HLE.GuestPageProtection.Read | SharpEmu.HLE.GuestPageProtection.Write);
            ((IGuestImageStore)Host.ImageCache).MarkCpuWrite(from, to - from);
        }
    }

    /// <summary>
    /// A CPU write the image store hears of, as the page guard reports a guest store: the bytes are written and every image over
    /// them is stale. (A plain <c>Memory.Write</c> changes the bytes only.)
    /// </summary>
    public void WriteGuest(ulong address, ReadOnlySpan<byte> data)
    {
        Memory.Write(address, data);
        ((IGuestImageStore)Host.ImageCache).MarkCpuWrite(address, (ulong)data.Length);
    }

    private void RequireOwnMemory()
    {
        if (!OwnsMemory) throw new InvalidOperationException("Only a rig created with ownMemory can map and unmap ranges.");
    }

    /// <summary>Writes the stream into guest memory, runs it on the graphics queue to completion and waits for the GPU.</summary>
    public void Submit(ScenePm4 stream) => Submit(stream.ToArray());

    /// <summary>Runs <paramref name="words"/> on the graphics queue (0) or a compute queue (0x20 to 0x57).</summary>
    public void Submit(uint[] words, int queue = 0)
    {
        Enqueue(words, queue);
        Drain();
    }

    /// <summary>Hands <paramref name="words"/> to the command stream without running it.</summary>
    public void Enqueue(uint[] words, int queue = 0)
    {
        var address = Memory.Upload<uint>(words, 256);
        if (queue == 0)
        {
            Host.CommandStream.EnqueueGraphics(address, (uint)words.Length, _submissionId++, null);
        }
        else
        {
            Host.CommandStream.EnqueueCompute((uint)queue, address, (uint)words.Length, _submissionId++, null);
        }
    }

    /// <summary>The relay the rig's host posts GPU-queue work through, for driving the worker's own pass.</summary>
    internal MetalGpuWorkerRelay Relay => _relay;

    // One pass of the worker in an autorelease pool of its own, as MetalV2Presenter.RunWorkerStep runs it: without one,
    // what Metal autoreleases while recording (encoders, command buffers) piles up and every new encoder costs far more
    // than it does in game.
    private void RunWorkerStep()
    {
        using var pool = MetalAutoreleasePool.Enter();
        Host.RunPendingCommands();
        Host.RunCommandStreamSlices(64);
    }

    /// <summary>One pass of the worker loop (the command thread starts on the first).</summary>
    public void Step() => RunWorkerStep();

    /// <summary>
    /// Records all queued packets without waiting for their GPU work to finish. around: runs each pass of the worker, for a
    /// measurement without the wait for the command thread between them.
    /// </summary>
    public void RecordPending(Action<Action>? around = null)
    {
        var recorded = 0;
        if (!Host.CommandStream.TryEnqueueControlBarrier(
                () => Volatile.Write(ref recorded, 1), () => Volatile.Write(ref recorded, -1)))
            throw new InvalidOperationException("The scene could not enqueue its recording barrier.");
        var deadline = DateTime.UtcNow.AddSeconds(30);
        do
        {
            if (DateTime.UtcNow > deadline || Volatile.Read(ref recorded) < 0)
                throw new TimeoutException("The scene's recording barrier did not finish.");
            if (around is null)
            {
                RunWorkerStep();
            }
            else
            {
                around(RunWorkerStep);
            }

            Thread.Yield();
        } while (Volatile.Read(ref recorded) != 1 || Host.CommandThreadHasWork || _relay.HasPendingCommands);
    }

    /// <summary>
    /// Waits until the command thread has read every queued packet, with the worker standing still. Packets are read from
    /// guest memory, so behind a store nobody evaluated the range of that read waits as any other does, and whether the
    /// worker has recorded the store by then is a race. For a scene that counts waits; the first pass starts the thread.
    /// </summary>
    public void ReadPackets()
    {
        if (!Host.UsesCommandThread) return;
        var read = 0;
        if (!Host.CommandStream.TryEnqueueControlBarrier(() => Volatile.Write(ref read, 1), () => Volatile.Write(ref read, -1)))
            throw new InvalidOperationException("The scene could not enqueue its packet barrier.");
        if (!SpinWait.SpinUntil(() => Volatile.Read(ref read) != 0, TimeSpan.FromSeconds(30)) || Volatile.Read(ref read) < 0)
            throw new TimeoutException($"The scene's packets were not read without the worker: {DescribeStream()}.");
    }

    /// <summary>Runs the worker loop until no submission is runnable, then waits for the GPU.</summary>
    public void Drain()
    {
        // HasPending excludes a slice the producer is currently interpreting. A
        // trailing control barrier proves it handed every earlier item to the worker.
        var producerDrained = Host.UsesCommandThread ? 0 : 1;
        if (Host.UsesCommandThread && !Host.CommandStream.TryEnqueueControlBarrier(
                () => Volatile.Write(ref producerDrained, 1),
                () => Volatile.Write(ref producerDrained, -1)))
            throw new InvalidOperationException("The scene could not enqueue its producer barrier.");
        var deadline = DateTime.UtcNow.AddSeconds(30);
        var steps = 0L;
        while (true)
        {
            // Which of the three it was: the barrier cancelled (the stream failed or stopped), never reached, or
            // reached with the worker still running items at the deadline.
            var barrier = Volatile.Read(ref producerDrained);
            if (barrier < 0)
                throw new TimeoutException("The scene's command stream cancelled its producer barrier (the stream failed or stopped).");
            if (DateTime.UtcNow > deadline)
                throw new TimeoutException(barrier == 0
                    ? $"The scene's command stream did not finish its producer barrier: worker steps={steps} {DescribeStream()}."
                    : $"The scene's command stream finished its producer barrier but still had work: worker steps={steps} {DescribeStream()}.");
            steps++;
            RunWorkerStep();
            if (Host.CommandStream.HasUnblockedPending || Host.CommandThreadHasWork || _relay.HasPendingCommands)
            {
                continue;
            }

            Host.CommitCoalescedFlush();
            Host.FlushAndWaitForGpu();
            Host.PollGpuCompletions();
            // A producer may have consumed the final packet while its worker items
            // still own the draws and result copies. Stream-empty alone is not done.
            if (Volatile.Read(ref producerDrained) == 1 && !Host.CommandStream.HasPending &&
                !Host.CommandThreadHasWork && !_relay.HasPendingCommands)
            {
                return;
            }

            if (DateTime.UtcNow > deadline)
            {
                throw new TimeoutException("The scene's command stream stayed blocked.");
            }

            Host.CommandStream.RetryBlocked();
        }
    }

    private string DescribeStream() =>
        $"pending={Host.CommandStream.HasPending} runnable={Host.CommandStream.HasUnblockedPending} " +
        $"command_thread_work={Host.CommandThreadHasWork} relay={_relay.HasPendingCommands}";

    /// <summary>Guest bytes after every GPU write to them landed (the host's synchronized read).</summary>
    public byte[] Read(ulong address, int length)
    {
        var bytes = new byte[length];
        if (!Host.TryReadGuest(address, bytes))
        {
            throw new InvalidOperationException($"The scene read failed: 0x{address:X16}+0x{length:X}.");
        }

        return bytes;
    }

    public T[] Read<T>(ulong address, int count) where T : unmanaged =>
        MemoryMarshal.Cast<byte, T>(Read(address, count * Marshal.SizeOf<T>())).ToArray();

    public void Dispose()
    {
        try
        {
            Host.ImageCache.StopWatching();
            Host.Dispose();
        }
        finally
        {
            foreach (var code in _registeredShaders)
            {
                Headers.TryRemove(code, out _);
            }

            try
            {
                if (Directory.Exists(_reachDirectory)) Directory.Delete(_reachDirectory, recursive: true);
            }
            catch (IOException)
            {
            }

            FatalHook.SetValue(null, _savedFatal);
            for (var index = 0; index < BackendFields.Length; index++)
            {
                BackendFields[index].SetValue(null, _savedBackend[index]);
            }

            lock (RegistryGate)
            {
                if (OwnsMemory)
                {
                    foreach (var (start, stop) in Memory.MappedRanges()) _registry!.Unregister(start, stop - start);
                    lock (OwnSlots) OwnSlots.Remove(_ownSlot);
                }

                if (--_registryUsers == 0)
                {
                    GuestGpuMemoryHook.Attach(null);
                    _registry!.Dispose();
                    _registry = null;
                }
            }

            _pages.Dispose();
            Memory.Dispose();
            MetalNative.SendVoid(_queue, MetalNative.Selector("release"));
        }
    }

    private sealed class FlipTarget : IMetalFlipTarget
    {
        public bool HasFlipSlot() => true;

        public bool HasFlipSlot(int reserved) => true;

        public void PublishGuestFrame(nint texture, uint width, uint height, ulong requestId, ulong serial, bool isHdr)
        {
        }
    }
}

/// <summary>A GPU fatal (a loud refusal) raised by the emulated GPU while a scene ran.</summary>
internal sealed class SceneFatalException(string message) : Exception(message);
