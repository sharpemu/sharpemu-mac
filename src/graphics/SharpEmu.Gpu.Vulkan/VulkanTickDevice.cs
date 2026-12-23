// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.VideoOut;
using Silk.NET.Vulkan;
using VkSemaphore = Silk.NET.Vulkan.Semaphore;
using SharpEmu.Gpu.Vulkan.Scheduling;

namespace SharpEmu.Gpu.Vulkan;

internal sealed unsafe class VulkanCommandPool : IGpuCommandBufferSource, IDisposable
{
    private readonly Vk _vk;
    private readonly Device _device;
    private readonly CommandPool _pool;
    private readonly VulkanCommandProfile? _profile;
    private readonly VulkanGpuBusyMeter? _busyMeter;

    public VulkanCommandPool(Vk vk, Device device, uint queueFamilyIndex, VulkanCommandProfile? profile,
        VulkanGpuBusyMeter? busyMeter = null)
    {
        _vk = vk;
        _device = device;
        _profile = profile;
        _busyMeter = busyMeter;
        var poolInfo = new CommandPoolCreateInfo
        {
            SType = StructureType.CommandPoolCreateInfo,
            QueueFamilyIndex = queueFamilyIndex,
            Flags = CommandPoolCreateFlags.TransientBit | CommandPoolCreateFlags.ResetCommandBufferBit,
        };
        VulkanTickDevice.RequireSuccess(_vk.CreateCommandPool(_device, &poolInfo, null, out _pool), "vkCreateCommandPool(scheduler)");
    }

    public nint[] AllocateBuffers(int count)
    {
        var allocateInfo = new CommandBufferAllocateInfo
        {
            SType = StructureType.CommandBufferAllocateInfo,
            CommandPool = _pool,
            Level = CommandBufferLevel.Primary,
            CommandBufferCount = (uint)count,
        };
        var buffers = new CommandBuffer[count];
        fixed (CommandBuffer* pointer = buffers)
        {
            VulkanTickDevice.RequireSuccess(_vk.AllocateCommandBuffers(_device, &allocateInfo, pointer), "vkAllocateCommandBuffers(scheduler)");
        }

        var handles = new nint[count];
        for (var i = 0; i < count; i++)
        {
            handles[i] = buffers[i].Handle;
        }

        return handles;
    }

    public void FreeBuffer(nint buffer)
    {
        var command = new CommandBuffer(buffer);
        _vk.FreeCommandBuffers(_device, _pool, 1, &command);
    }

    public void Trim() => _vk.TrimCommandPool(_device, _pool, 0);

    public void BeginBuffer(nint buffer) => BeginBuffer(buffer, CommandBufferUsageFlags.OneTimeSubmitBit);

    internal void BeginBuffer(nint buffer, CommandBufferUsageFlags usage)
    {
        var beginInfo = new CommandBufferBeginInfo
        {
            SType = StructureType.CommandBufferBeginInfo,
            Flags = usage,
        };
        VulkanTickDevice.RequireSuccess(_vk.BeginCommandBuffer(new CommandBuffer(buffer), &beginInfo), "vkBeginCommandBuffer(scheduler)");
        _profile?.BeginBuffer(new CommandBuffer(buffer));
        // A buffer in several outstanding submissions cannot own one query pair, so only one-time buffers are timed.
        if ((usage & CommandBufferUsageFlags.OneTimeSubmitBit) != 0) _busyMeter?.BeginBuffer(new CommandBuffer(buffer));
    }

    public void EndBuffer(nint buffer, bool hostRead)
    {
        var command = new CommandBuffer(buffer);
        _profile?.WriteMarker(command, VulkanCommandProfile.IntervalKind.Tail);
        _busyMeter?.EndBuffer(command);
        if (hostRead)
        {
            var barrier = new MemoryBarrier2
            {
                SType = StructureType.MemoryBarrier2,
                SrcAccessMask = AccessFlags2.MemoryWriteBit,
                DstAccessMask = AccessFlags2.HostReadBit,
            };
            VulkanSynchronization.PipelineBarrier(_vk, command, PipelineStageFlags.AllCommandsBit, PipelineStageFlags.HostBit, 0,
                1, &barrier, 0, null, 0, null, BarrierSource.HostRead);
        }

        VulkanTickDevice.RequireSuccess(_vk.EndCommandBuffer(command), "vkEndCommandBuffer(scheduler)");
    }

    public void Dispose() => _vk.DestroyCommandPool(_device, _pool, null);
}

// One transient command pool and one timeline semaphore on the presenter's queue.
internal sealed unsafe class VulkanTickDevice : IGpuTickDevice
{
    private readonly Vk _vk;
    private readonly Device _device;
    private readonly Queue _queue;
    private readonly uint _queueFamilyIndex;
    private readonly VulkanCommandPool _pool;
    private readonly List<VulkanCommandPool> _pools = new();
    private readonly VkSemaphore _timeline;
    private readonly VulkanGpuBusyMeter? _busyMeter;
    private readonly Dictionary<(MemoryBarrierRequest? Memory, bool HostRead), nint> _barrierBuffers = new();
    internal Action<nint, MemoryBarrierRequest>? RepeatableBarrierRecorder { get; init; }

    internal nint GetBarrierBuffer(MemoryBarrierRequest? memory, bool hostRead, Action<nint, MemoryBarrierRequest>? recorder)
    {
        // The presenter opts in only its stateless global memory barrier. Timestamp queries,
        // arbitrary recorder callbacks and unbounded new barrier combinations use ordinary recording.
        if (CommandProfile is not null || (memory.HasValue && (recorder is null || recorder != RepeatableBarrierRecorder))) return 0;
        var key = (memory, hostRead);
        if (_barrierBuffers.TryGetValue(key, out var buffer)) return buffer;
        if (_barrierBuffers.Count == 16) return 0;

        buffer = _pool.AllocateBuffers(1)[0];
        try
        {
            _pool.BeginBuffer(buffer, CommandBufferUsageFlags.SimultaneousUseBit);
            if (memory is { } barrier) recorder!(buffer, barrier);
            _pool.EndBuffer(buffer, hostRead);
            _barrierBuffers.Add(key, buffer);
        }
        catch
        {
            _pool.FreeBuffer(buffer);
            throw;
        }
        // The device's main pool owns these immutable primaries until scheduler shutdown drains the queue.
        return buffer;
    }

    // Queue owner only. The immutable buffer may occur in several outstanding submissions.
    private nint _hostReadTail;
    internal nint HostReadTail()
    {
        if (_hostReadTail != 0) return _hostReadTail;
        var buffer = _pool.AllocateBuffers(1)[0];
        try
        {
            _pool.BeginBuffer(buffer, CommandBufferUsageFlags.SimultaneousUseBit);
            _pool.EndBuffer(buffer, hostRead: true);
        }
        catch
        {
            _pool.FreeBuffer(buffer);
            throw;
        }
        return _hostReadTail = buffer;
    }

    public VulkanTickDevice(Vk vk, Device device, Queue queue, uint queueFamilyIndex, object queueGate, PhysicalDevice profilePhysicalDevice = default,
        VulkanGpuBusyMeter? busyMeter = null)
    {
        _vk = vk;
        _device = device;
        _queue = queue;
        _queueFamilyIndex = queueFamilyIndex;
        QueueGate = queueGate;
        var typeInfo = new SemaphoreTypeCreateInfo
        {
            SType = StructureType.SemaphoreTypeCreateInfo,
            SemaphoreType = SemaphoreType.Timeline,
            InitialValue = 0,
        };
        var createInfo = new SemaphoreCreateInfo
        {
            SType = StructureType.SemaphoreCreateInfo,
            PNext = &typeInfo,
        };
        RequireSuccess(_vk.CreateSemaphore(_device, &createInfo, null, out _timeline), "vkCreateSemaphore(scheduler timeline)");
        if (profilePhysicalDevice.Handle != 0)
            CommandProfile = new VulkanCommandProfile(vk, profilePhysicalDevice, device, queueFamilyIndex);
        _busyMeter = busyMeter;
        _pool = new VulkanCommandPool(vk, device, queueFamilyIndex, CommandProfile, busyMeter);
    }

    public VulkanCommandProfile? CommandProfile { get; }

    // MoltenVK records Metal command buffers with unretained references and signals the timeline
    // semaphore with a Metal event at the end of each one, which can fire before Metal has finished
    // with the command buffer. Destroying a resource once its tick signals is valid Vulkan but breaks
    // Metal's rule that unretained resources outlive the command buffer. On macOS each submission
    // also signals a fence, which MoltenVK signals from the command buffer's completion handler, and a
    // tick counts as complete to the host only once its fence has signaled too.
    // SHARPEMU_FENCE_RETIREMENT=0 reports the timeline value alone.
    private static readonly bool FenceRetirement = OperatingSystem.IsMacOS() &&
        Environment.GetEnvironmentVariable("SHARPEMU_FENCE_RETIREMENT") != "0";

    private readonly object _fenceGate = new();
    private sealed class InFlightFence(ulong tick, Fence fence)
    {
        public readonly ulong Tick = tick;
        public readonly Fence Fence = fence;
        // Host threads blocked on the fence; it is reset and pooled only once none are.
        public int Waiters;
    }

    private readonly Queue<InFlightFence> _inFlightFences = new();
    private readonly List<InFlightFence> _retiredWithWaiters = new();
    private readonly Stack<Fence> _freeFences = new();

    private Fence TakeFenceLocked()
    {
        if (_freeFences.TryPop(out var fence))
        {
            return fence;
        }

        var info = new FenceCreateInfo { SType = StructureType.FenceCreateInfo };
        RequireSuccess(_vk.CreateFence(_device, &info, null, out fence), "vkCreateFence(scheduler retirement)");
        return fence;
    }

    private void RecycleLocked(InFlightFence entry)
    {
        var fence = entry.Fence;
        RequireSuccess(_vk.ResetFences(_device, 1, &fence), "vkResetFences(scheduler retirement)");
        _freeFences.Push(fence);
    }

    // Retires the leading submissions whose fences signaled; returns the first tick still in flight.
    private ulong RetireSignaledFencesLocked()
    {
        for (var index = _retiredWithWaiters.Count - 1; index >= 0; index--)
        {
            if (_retiredWithWaiters[index].Waiters == 0)
            {
                RecycleLocked(_retiredWithWaiters[index]);
                _retiredWithWaiters.RemoveAt(index);
            }
        }

        while (_inFlightFences.TryPeek(out var entry))
        {
            if (_vk.GetFenceStatus(_device, entry.Fence) != Result.Success)
            {
                return entry.Tick;
            }

            _inFlightFences.Dequeue();
            if (entry.Waiters == 0)
            {
                RecycleLocked(entry);
            }
            else
            {
                _retiredWithWaiters.Add(entry);
            }
        }

        return ulong.MaxValue;
    }

    // The timeline value the host may treat as complete.
    private ulong RetiredValue(ulong timelineValue)
    {
        if (!FenceRetirement)
        {
            return timelineValue;
        }

        lock (_fenceGate)
        {
            // Below the oldest in-flight tick the timeline value is already retired; poll fences only
            // for ticks the timeline reports done.
            if (!_inFlightFences.TryPeek(out var oldest) || timelineValue < oldest.Tick)
            {
                return timelineValue;
            }

            var firstInFlight = RetireSignaledFencesLocked();
            return firstInFlight == ulong.MaxValue ? timelineValue : Math.Min(timelineValue, firstInFlight - 1);
        }
    }

    // Waits until every submission up to the tick has retired. The waited fence is counted so no
    // other thread resets and reuses it while this one blocks on it.
    private bool WaitRetired(ulong tick)
    {
        if (!FenceRetirement)
        {
            return true;
        }

        InFlightFence? waited = null;
        lock (_fenceGate)
        {
            if (RetireSignaledFencesLocked() > tick)
            {
                return true;
            }

            foreach (var entry in _inFlightFences)
            {
                if (entry.Tick > tick)
                {
                    break;
                }

                waited = entry;
            }

            if (waited is null)
            {
                return true;
            }

            waited.Waiters++;
        }

        var fence = waited.Fence;
        var result = _vk.WaitForFences(_device, 1, &fence, true, ulong.MaxValue);
        lock (_fenceGate)
        {
            waited.Waiters--;
            _ = RetireSignaledFencesLocked();
        }

        return result == Result.Success;
    }

    public object QueueGate { get; }

    public ulong TimelineHandle => _timeline.Handle;

    public ulong ReadTimeline()
    {
        ulong value;
        RequireSuccess(_vk.GetSemaphoreCounterValue(_device, _timeline, &value), "vkGetSemaphoreCounterValue");
        _busyMeter?.Poll();
        return RetiredValue(value);
    }

    public bool TryWaitTimeline(ulong tick, out string failure)
    {
        var target = tick;
        if (GpuWaitSpin.TrySpin(() => ReadTimeline() >= target))
        {
            failure = Result.Success.ToString();
            return true;
        }

        var semaphore = _timeline;
        var waitInfo = new SemaphoreWaitInfo
        {
            SType = StructureType.SemaphoreWaitInfo,
            SemaphoreCount = 1,
            PSemaphores = &semaphore,
            PValues = &tick,
        };
        Result result;
        var waitStart = GpuWaitSiteProfile.Begin();
        using (RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.GpuCompletionWait))
        {
            result = _vk.WaitSemaphores(_device, &waitInfo, ulong.MaxValue);
        }

        GpuWaitSiteProfile.End(waitStart);
        failure = result.ToString();
        return result == Result.Success && WaitRetired(tick);
    }

    public nint[] AllocateBuffers(int count) => _pool.AllocateBuffers(count);

    public void BeginBuffer(nint buffer) => _pool.BeginBuffer(buffer);

    public void EndBuffer(nint buffer, bool hostRead) => _pool.EndBuffer(buffer, hostRead);

    public void ReleaseBufferSource(IGpuCommandBufferSource source)
    {
        var pool = (VulkanCommandPool)source;
        lock (_pools)
        {
            if (!_pools.Remove(pool)) throw new InvalidOperationException("Command pool already released.");
        }
        pool.Dispose();
    }

    public IGpuCommandBufferSource CreateBufferSource()
    {
        var pool = new VulkanCommandPool(_vk, _device, _queueFamilyIndex, null, _busyMeter);
        lock (_pools)
        {
            _pools.Add(pool);
        }

        return pool;
    }

    public bool TrySubmit(ReadOnlySpan<nint> buffers, SubmitBundle bundle, out string failure) =>
        TrySubmit(buffers, bundle, markProfile: true, out failure);

    public void PrepareWorkerSubmit(ReadOnlySpan<nint> buffers)
    {
        // These entries belong to the recording thread. A buffer cannot be collected or reused
        // before its accepted timeline signal completes, even if it is marked here before submit.
        if (CommandProfile is not { } profile) return;
        foreach (var buffer in buffers) profile.MarkSubmitted(buffer);
    }

    public bool TrySubmitOnWorker(ReadOnlySpan<nint> buffers, SubmitBundle bundle, out string failure) =>
        TrySubmit(buffers, bundle, markProfile: false, out failure);

    private bool TrySubmit(ReadOnlySpan<nint> buffers, SubmitBundle bundle, bool markProfile, out string failure)
    {
        fixed (ulong* waitSemaphores = bundle.WaitSemaphores)
        fixed (ulong* waitTicks = bundle.WaitTicks)
        fixed (uint* waitStages = bundle.WaitStages)
        fixed (ulong* signalSemaphores = bundle.SignalSemaphores)
        fixed (ulong* signalTicks = bundle.SignalTicks)
        {
            var waitInfos = stackalloc SemaphoreSubmitInfo[bundle.WaitCount];
            for (var index = 0; index < bundle.WaitCount; index++)
            {
                waitInfos[index] = new SemaphoreSubmitInfo
                {
                    SType = StructureType.SemaphoreSubmitInfo,
                    Semaphore = new VkSemaphore(waitSemaphores[index]),
                    Value = waitTicks[index],
                    StageMask = (PipelineStageFlags2)waitStages[index],
                };
            }

            var signalInfos = stackalloc SemaphoreSubmitInfo[bundle.SignalCount];
            for (var index = 0; index < bundle.SignalCount; index++)
            {
                signalInfos[index] = new SemaphoreSubmitInfo
                {
                    SType = StructureType.SemaphoreSubmitInfo,
                    Semaphore = new VkSemaphore(signalSemaphores[index]),
                    Value = signalTicks[index],
                    StageMask = PipelineStageFlags2.AllCommandsBit,
                };
            }

            var commandInfos = stackalloc CommandBufferSubmitInfo[buffers.Length];
            for (var index = 0; index < buffers.Length; index++)
            {
                commandInfos[index] = new CommandBufferSubmitInfo
                {
                    SType = StructureType.CommandBufferSubmitInfo,
                    CommandBuffer = new CommandBuffer(buffers[index]),
                    DeviceMask = 1,
                };
            }

            var submitInfo = new SubmitInfo2
            {
                SType = StructureType.SubmitInfo2,
                WaitSemaphoreInfoCount = (uint)bundle.WaitCount,
                PWaitSemaphoreInfos = waitInfos,
                CommandBufferInfoCount = (uint)buffers.Length,
                PCommandBufferInfos = commandInfos,
                SignalSemaphoreInfoCount = (uint)bundle.SignalCount,
                PSignalSemaphoreInfos = signalInfos,
            };
            if (SharpEmu.Libs.Diagnostics.SubmitSiteTally.Enabled)
            {
                SharpEmu.Libs.Diagnostics.SubmitSiteTally.Note();
            }

            Fence fence = default;
            ulong fenceTick = 0;
            if (FenceRetirement && bundle.SignalCount != 0)
            {
                for (var index = 0; index < bundle.SignalCount; index++)
                {
                    if (signalSemaphores[index] == _timeline.Handle)
                    {
                        fenceTick = Math.Max(fenceTick, signalTicks[index]);
                    }
                }

                if (fenceTick != 0)
                {
                    // Tracked before the submit so no reader sees the tick signal without its fence.
                    lock (_fenceGate)
                    {
                        fence = TakeFenceLocked();
                        _inFlightFences.Enqueue(new InFlightFence(fenceTick, fence));
                    }
                }
            }

            Result result;
            // One fence covers the whole submission, so a tick signaled halfway would be reported before its
            // fence. With fence retirement the batch is not split: its final signal also completes the readback tick.
            if (!FenceRetirement && bundle.ReadbackEnd > 0 && bundle.ReadbackEnd < buffers.Length &&
                bundle.WaitCount == 0 && bundle.SignalCount == 1 && bundle.ReadbackTick < signalTicks[0])
            {
                var split = stackalloc SubmitInfo2[2];
                split[0] = split[1] = submitInfo;
                var writer = signalInfos[0];
                writer.Value = bundle.ReadbackTick;
                split[0].PSignalSemaphoreInfos = &writer;
                split[0].CommandBufferInfoCount = (uint)bundle.ReadbackEnd;
                split[1].PCommandBufferInfos += bundle.ReadbackEnd;
                split[1].CommandBufferInfoCount -= (uint)bundle.ReadbackEnd;
                result = _vk.QueueSubmit2(_queue, 2, split, default);
            }
            else
            {
                result = _vk.QueueSubmit2(_queue, 1, &submitInfo, fence);
            }
            if (fence.Handle != 0 && result != Result.Success)
            {
                lock (_fenceGate)
                {
                    // Submissions are serialized by the queue gate, so the failed one is the newest.
                    var kept = _inFlightFences.Where(entry => entry.Fence.Handle != fence.Handle).ToArray();
                    _inFlightFences.Clear();
                    foreach (var entry in kept)
                    {
                        _inFlightFences.Enqueue(entry);
                    }

                    _freeFences.Push(fence);
                }
            }

            if (result == Result.Success && markProfile) PrepareWorkerSubmit(buffers);

            if (result == Result.Success && _busyMeter is { } meter)
            {
                foreach (var buffer in buffers)
                {
                    meter.MarkSubmitted(buffer);
                }
            }

            failure = result.ToString();
            return result == Result.Success;
        }
    }

    public void Dispose()
    {
        CommandProfile?.Dispose();
        _busyMeter?.Dispose();
        lock (_fenceGate)
        {
            foreach (var entry in _inFlightFences.Concat(_retiredWithWaiters))
            {
                var fence = entry.Fence;
                _ = _vk.WaitForFences(_device, 1, &fence, true, ulong.MaxValue);
                _vk.DestroyFence(_device, fence, null);
            }

            _inFlightFences.Clear();
            _retiredWithWaiters.Clear();
            while (_freeFences.TryPop(out var fence))
            {
                _vk.DestroyFence(_device, fence, null);
            }
        }

        _vk.DestroySemaphore(_device, _timeline, null);
        _pool.Dispose();
        lock (_pools)
        {
            foreach (var pool in _pools)
            {
                pool.Dispose();
            }

            _pools.Clear();
        }
    }

    internal static void RequireSuccess(Result result, string operation)
    {
        if (result != Result.Success)
        {
            throw SubmissionScheduler.Fatal($"{operation} failed with {result}");
        }
    }
}
