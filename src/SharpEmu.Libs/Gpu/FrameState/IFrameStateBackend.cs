// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.Gpu.FrameState;

/// <summary>GPU backends that can put their state between two frames into a stream, and start from one (docs/macos/frame-replay.md).</summary>
public interface IFrameStateBackend
{
    /// <summary>
    /// Behind every accepted submission: waits for the GPU, writes each image the GPU owns back to guest memory, and saves what guest
    /// memory does not hold: the queues' registers, the data share, the clear state of the images' metadata. Returns one line for each
    /// thing neither holds (an image no writeback could carry).
    /// </summary>
    /// <param name="begin">Asked once every accepted submission is finished; false: nobody waits any more, nothing is to be done.</param>
    /// <exception cref="InvalidOperationException">The state cannot be saved; the message has every reason found.</exception>
    IReadOnlyList<string> SaveFrameState(BinaryWriter writer, Func<bool> begin);

    /// <summary>Every queue with work left and what it waits for, for a report.</summary>
    string DescribeQueues();

    /// <summary>
    /// Behind every accepted submission: takes a saved state over. <paramref name="images"/>: guest memory was put back too, so the
    /// images' metadata state goes with it. Returns one line for each thing the recording and this build do not share.
    /// </summary>
    IReadOnlyList<string> LoadFrameState(BinaryReader reader, bool images);

    /// <summary>Waits for the GPU and writes every image it owns back to guest memory.</summary>
    void Settle();

    /// <summary>The guest words the command streams wait for, when nothing but a store to one of them can move the GPU; else empty.</summary>
    IReadOnlyList<ulong> StandsAt();

    /// <summary>Whether the GPU has nothing to do and no queue can go on by itself: only the guest can move it. From any thread.</summary>
    bool StandsStill();

    /// <summary>Whether no queue can go on by itself, whatever the GPU still does. From any thread.</summary>
    bool StreamsStand();

    /// <summary>Has every queue that waits look again whether it may go on (FrameRecordHooks.Gate).</summary>
    void LookAgain();

    /// <summary>The number of the GPU work being recorded; asked on the thread that records, inside a note of FrameRecordHooks.</summary>
    ulong RecordedWork { get; }

    /// <summary>All GPU work up to this number is finished. From any thread.</summary>
    ulong FinishedWork { get; }

    /// <summary>
    /// From now on the GPU gets work of no use whenever it has none of the recording, so that its clock stays up: never both at a
    /// time. <paramref name="filled"/> hears the start and end of each piece in the GPU's own seconds, on a thread of its own.
    /// </summary>
    void KeepGpuBusy(Action<double, double> filled);

    /// <summary>What holds back the first submission (shaders compiled ahead), with how far it is; null: nothing does.</summary>
    string? Preparing { get; }
}
