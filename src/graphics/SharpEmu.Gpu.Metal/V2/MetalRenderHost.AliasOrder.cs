// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The order of command buffers that reach the same guest bytes at different GPU addresses. The encoder fence runs their
/// encoders one after another, but a store through one no-copy buffer is only sure to be seen through another buffer over the
/// same pages once the command buffer that made it has completed. Two things give a byte another address:
/// <list type="bullet">
/// <item>A guest-memory window is replaced (MetalWindowPartition: a cut moves, idle windows are cut back, a single-copy window is
/// renewed). A window the command buffer being recorded has used stays, and one an earlier command buffer still uses is only
/// replaced as a new command buffer begins, which then waits for that earlier one (<see cref="OrderBehindSubmission"/>).</item>
/// <item>A guest view (MetalGuestMemory.GuestViews.cs) is bound beside the windows: a view of bytes an earlier command buffer
/// is still writing is bound behind it, and the command buffer after one that stored through a view waits for that one.</item>
/// </list>
/// Everything else a shader reaches guest memory through is a window itself or goes through one: image uploads and writebacks,
/// textures made over a window, the device-address table, fills, copies, labels, and the gathers and writebacks of staged copies.
///
/// A BVH builder sorts its keys in place, pass after pass; a change of scene uses many ranges for the first time and so moves
/// cuts. When a command buffer ended between two passes and the next one moved the keys' window, the passes on either side missed
/// some of each other's stores: records out of order or there twice, a tree with cycles, and kernels that store wherever its
/// links point.
///
/// The wait is the GPU's, so the worker goes on recording. It is for a shared event: behind an MTLEvent or the fence alone the
/// second command buffer still reads the old bytes (MetalWindowPartition has the measurement). An event a failed command buffer
/// never signals would hold the queue for good: the completion handler sets it, whatever became of the buffer.
/// SHARPEMU_METAL_V2_ALIAS_ORDER=0 leaves such command buffers to the fence alone, as before.
/// </summary>
internal sealed partial class MetalRenderHost
{
    internal bool AliasOrder
    {
        get => _guestMemory.OrdersReplacedWindows;
        set => _guestMemory.OrdersReplacedWindows = value;
    }

    internal static readonly bool AliasOrderDefault = Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_ALIAS_ORDER") != "0";

    private static readonly nint SelAliasSetSignaledValue = MetalNative.Selector("setSignaledValue:");

    private readonly object _aliasEventGate = new();
    private nint _aliasEvent;

    // Every submission through this one completes before what is recorded now runs.
    private ulong _aliasOrderedThrough;

    // The submission being recorded, and the newest one the wait at its start is for (an upload prelude runs ahead of it).
    private ulong _aliasOrderBuffer;
    private ulong _aliasOrderAtStart;

    // The last submission that stored through a written guest view.
    private ulong _viewStoreSerial;
    private long _aliasOrders;
    private long _aliasOrdersInside;
    private long _aliasHostWaits;

    /// <summary>GPU waits for an earlier submission encoded at the start of a command buffer, inside one, and waits the worker made instead.</summary>
    internal (long AtStart, long Inside, long OnHost) AliasOrderCounts =>
        (Interlocked.Read(ref _aliasOrders), Interlocked.Read(ref _aliasOrdersInside), Interlocked.Read(ref _aliasHostWaits));

    private void InitAliasOrder()
    {
        _aliasEvent = MetalNative.Send(_device, MetalNative.Selector("newSharedEvent"));
        if (_aliasEvent == 0)
        {
            throw Fatal("A Metal shared event could not be created to order command buffers.");
        }

        AliasOrder = AliasOrderDefault;
        _guestMemory.WaitForSubmission = serial =>
        {
            Interlocked.Increment(ref _aliasHostWaits);
            WaitForCommittedSerial(serial, MetalWaitReason.Other);
        };
        _completions.SubmissionFinished = ReleaseAliasOrder;
    }

    private void DisposeAliasOrder()
    {
        lock (_aliasEventGate)
        {
            if (_aliasEvent != 0)
            {
                MetalNative.SendVoid(_aliasEvent, SelRelease);
                _aliasEvent = 0;
            }
        }
    }

    // As a command buffer is committed, its last act.
    private void SignalAliasOrder(nint commandBuffer, ulong serial)
    {
        if (AliasOrder)
        {
            MetalV2Native.SendEventValue(commandBuffer, SelEncodeSignalEvent, _aliasEvent, serial);
        }
    }

    // On Metal's handler thread, for every finished command buffer. One that failed did not signal, and a value set here over a
    // newer buffer's is raised again by that buffer's own call.
    private void ReleaseAliasOrder(ulong serial)
    {
        lock (_aliasEventGate)
        {
            if (_aliasEvent != 0 && MetalV2Native.SendValue64(_aliasEvent, SelSignaledValue) < serial)
            {
                MetalNative.SendVoid(_aliasEvent, SelAliasSetSignaledValue, (nint)serial);
            }
        }
    }

    // As a command buffer opens, before any encoder: behind the submissions whose windows were replaced for it, and behind the
    // last one that stored through a guest view.
    private void OrderBehindReplacedWindows()
    {
        _aliasOrderBuffer = _submissionSerial;
        _aliasOrderAtStart = 0;
        var serial = Math.Max(_guestMemory.TakeReplacedSerial(), _viewStoreSerial);
        _viewStoreSerial = 0;
        OrderBehindSubmission(serial);
    }

    /// <summary>
    /// What is recorded from now on runs once the submission has completed, and every one before it. Free when it has, or when
    /// something recorded before already waits that long. Ends the open encoder.
    /// </summary>
    internal void OrderBehindSubmission(ulong serial)
    {
        if (!AliasOrder || serial <= _aliasOrderedThrough || serial >= _submissionSerial || serial <= CompletedSerial)
        {
            return;
        }

        var inside = _renderEncoder != 0 || _computeEncoder != 0 || _encodersInBuffer != 0 || _recordedCommands != 0;
        if (inside)
        {
            EndEncoders(PassEndCause.Other);
        }

        if (!_completions.WantsCompletionHandler)
        {
            // Nothing would release the event for a buffer that failed.
            Interlocked.Increment(ref _aliasHostWaits);
            WaitForCommittedSerial(serial, MetalWaitReason.Other);
        }
        else
        {
            MetalV2Native.SendEventValue(EnsureCommandBuffer(), SelEncodeWaitForEvent, _aliasEvent, serial);
            Interlocked.Increment(ref inside ? ref _aliasOrdersInside : ref _aliasOrders);
            if (!inside)
            {
                _aliasOrderAtStart = serial;
            }
        }

        _aliasOrderedThrough = serial;
    }

    // An upload prelude is committed ahead of the open command buffer, but reads windows replaced for that one.
    private void OrderPreludeBehindReplacedWindows(nint prelude)
    {
        if (_aliasOrderBuffer == _submissionSerial && _aliasOrderAtStart != 0)
        {
            MetalV2Native.SendEventValue(prelude, SelEncodeWaitForEvent, _aliasEvent, _aliasOrderAtStart);
        }
    }

    private string AliasOrderCounters() =>
        $"windows_replaced={_guestMemory.WindowsReplaced} windows_replaced_in_flight={_guestMemory.WindowsReplacedInFlight} " +
        $"window_moves_held={_guestMemory.WindowMovesHeld} alias_orders={Interlocked.Read(ref _aliasOrders)} " +
        $"alias_orders_inside={Interlocked.Read(ref _aliasOrdersInside)} alias_host_waits={Interlocked.Read(ref _aliasHostWaits)}";
}
