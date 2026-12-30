// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;

namespace SharpEmu.Gpu.Metal.V2;

// A draw or dispatch takes what it reads while it is prepared: ring space for its constants, argument buffers and staged
// bytes, and the guest windows its encoder names. All of it belongs to the submission then being recorded. A commit
// before the draw is encoded gives the ring space back once that submission completes, while the draw, encoded into the
// next one, still reads it; and it empties the list of windows to name (MetalGuestMemory.BeginSubmission), so a window
// only this draw resolved is unnamed and may read as zeros. So nothing may commit between BeginPreparation and
// ApplyStageBindings. Every commit goes through FlushCommandBuffer, which notes one here; the draw that is then encoded
// is counted by the commit's cause.
internal sealed partial class MetalRenderHost
{
    private const int PreparationCommitLines = 4;

    private readonly long[] _encodedAfterCommit = new long[(int)MetalFlushCause.Other + 1];
    private ulong _preparationSerial;
    private MetalFlushCause _preparationCommitCause;
    private string? _preparationCommitStack;
    private int _preparationCommitLines;

    /// <summary>Test seam: runs once a draw or dispatch has resolved its resources, before it is encoded.</summary>
    internal Action? ResourcesPreparedForTest { get; set; }

    /// <summary>Draws and dispatches encoded into a later submission than the one their resources were taken in.</summary>
    internal long EncodedAfterCommit
    {
        get
        {
            var total = 0L;
            foreach (ref var count in _encodedAfterCommit.AsSpan())
            {
                total += Interlocked.Read(ref count);
            }

            return total;
        }
    }

    // On every commit of an open command buffer.
    private void NotePreparationCommit(MetalFlushCause why)
    {
        if (_preparation is null || _submissionSerial != _preparationSerial)
        {
            return;
        }

        _preparationCommitCause = why;
        // Some titles commit here at dozens of draws a frame, and a stack for each took ~1.5 ms of the worker's frame. So
        // stacks are taken once the first line has said that there is something to look for.
        _preparationCommitStack = _preparationCommitLines is > 0 and < PreparationCommitLines
            ? new StackTrace(1, fNeedFileInfo: false).ToString()
            : null;
    }

    // On every draw and dispatch, as its bindings go onto the encoder.
    private void CheckPreparationSubmission(bool graphics)
    {
        if (_preparation is null || _submissionSerial == _preparationSerial)
        {
            return;
        }

        HoldPreparedDeviceAddressTable();
        Interlocked.Increment(ref _encodedAfterCommit[(int)_preparationCommitCause]);
        if (_preparationCommitLines < PreparationCommitLines)
        {
            _preparationCommitLines++;
            ErrorLines.WriteLine(
                $"[METAL-V2][ERROR] A {(graphics ? "draw" : "dispatch")} is encoded into submission {_submissionSerial}, but took its " +
                $"resources in {_preparationSerial}: the ring space it reads may be reused and the guest windows only it resolved " +
                $"are not named. cause={_preparationCommitCause}. After {PreparationCommitLines} of these lines they are counted " +
                $"only (encoded_after_commit). Committed at: {_preparationCommitStack ?? "not kept; the next line names it"}");
        }
    }

    // The PERF line: which commits left a prepared draw behind; all stay 0.
    private string EncodedAfterCommitText()
    {
        var total = EncodedAfterCommit;
        if (total == 0)
        {
            return " encoded_after_commit=0";
        }

        var causes = Enum.GetValues<MetalFlushCause>()
            .Select(cause => (Cause: cause, Count: Interlocked.Read(ref _encodedAfterCommit[(int)cause])))
            .Where(entry => entry.Count != 0)
            .Select(entry => $"{entry.Cause.ToString().ToLowerInvariant()}={entry.Count}");
        return $" encoded_after_commit={total} [{string.Join(' ', causes)}]";
    }
}
