// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Gpu.Metal.V2;

// ---- a guest submission's own command buffer behind a present (SHARPEMU_METAL_V2_SUBMISSION_BUFFERS_AFTER_PRESENT) ----
//
// A label lands when its command buffer completes. Demon's Souls hands in some twenty short submissions right after its
// flip and begins the next frame when their labels have landed; the coalescing limits put eight of them into one buffer of
// ~4 ms, so labels written 0.4 ms into it landed with the last. At 1080p every other frame began 5.5 ms after the GPU had
// finished the picture and the ones between 1.8 ms.
//
// So while the last present is still queued on the GPU, a submission that begins sends the flushed buffer of the one before
// it on its way, if that buffer carries labels. The GPU has the rest of a frame to run by then: more buffers join its queue
// and leave it no idler, and once the present has completed the usual limits hold again. An open render pass is not ended
// for this, and no more than MaxSubmissionBuffersAfterPresent buffers are made a present: a guest that hands in hundreds of
// submissions a frame would pay for each. `stream-after-present` in stream_by counts them. A live switch; 0 gathers
// submissions behind a present as everywhere else.
internal sealed partial class MetalRenderHost
{
    internal const int MaxSubmissionBuffersAfterPresent = 32;

    internal bool SubmissionBuffersAfterPresent { get; set; } = LiveSwitches.SubmissionBuffersAfterPresent.Value != 0;

    /// <summary>Test seam: whether the last present is still queued on the GPU, instead of the serials.</summary>
    internal bool? AssumePresentQueued { get; set; }

    // The serial of the last present's command buffer, and the buffers committed for a submission of their own since.
    private ulong _presentSerial;
    private int _submissionBuffersAfterPresent;

    // Worker: this command buffer presents a picture.
    private void NotePresentCommit(ulong serial)
    {
        _presentSerial = serial;
        _submissionBuffersAfterPresent = 0;
    }

    /// <summary>
    /// Whether a submission that begins sends the open buffer on its way first. Pure, so the policy is testable without a
    /// device.
    /// </summary>
    internal static bool SubmissionBeginsItsOwnBuffer(
        bool enabled, bool flushed, bool sameSubmission, bool passOpen, ulong labels, bool presentQueued, int made) =>
        enabled && flushed && !sameSubmission && !passOpen && labels > 0 && presentQueued &&
        made < MaxSubmissionBuffersAfterPresent;

    // Worker, before NoteStreamSubmission: the open buffer still ends with the submission before this one.
    private bool BeginsItsOwnBuffer(int queueId, ulong submissionId) =>
        SubmissionBeginsItsOwnBuffer(
            SubmissionBuffersAfterPresent, _commitWantedSince != 0, _streamQueue == queueId && _streamSubmission == submissionId,
            !_renderEncoder.IsNull, _pendingLabelWrites, AssumePresentQueued ?? _presentSerial > CompletedSerial,
            _submissionBuffersAfterPresent);

    private void CommitSubmissionAfterPresent()
    {
        _submissionBuffersAfterPresent++;
        CommitStream("stream-after-present");
    }
}
