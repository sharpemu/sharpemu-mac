// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Libs.Gpu.Rendering;

// The reads of a dispatch through pointers no range places, followed on the CPU as it is recorded (FollowedReads), so that
// they are compared like any other read instead of meeting every buffer write of another program.
//
// The stream's mark says only that the guest asked for no wait; a short producer that is always done before its consumer on
// the console leaves none either, and here the two would race. So the mark is not trusted. The places are read, and an order
// is dropped only where they are proven apart:
// - Every pointer on the way is read, or the reads stay unknown (FollowedReads.TryResolve).
// - What the shader reads on the way are reads of the dispatch as well: a later dispatch that writes a pointer is ordered.
// - A word the GPU has yet to write is refused (IRenderHost.TryReadGuestIfLanded), so no write recorded before this dispatch,
//   one of the group's among them, can change what was read here.
internal sealed partial class DispatchChain
{
    /// <summary>How this chain reads guest memory; without it reads through pointers nothing places stay unknown.</summary>
    public LandedGuestReader? ReadLanded { get; init; }

    private const int VerifyMode = 2;
    private const int MaxAudits = 1024;

    // Dispatches followed while the oldest audit waits for its output, before it is given up: a later dispatch that writes the
    // same bytes keeps them from ever counting as landed.
    private const int AuditPatience = 1024;

    // SHARPEMU_DISPATCH_OVERLAP_FOLLOW=verify: a dispatch whose reads were followed, looked at again once what it writes has
    // landed. Its pointers were read when it was recorded; they have to be the ones the GPU used.
    private readonly record struct Audit(ulong Written, ulong Program, (ulong Address, uint Word)[] Words);

    private readonly List<GuestSpan> _recordFollowed = new();
    private readonly OverlapSpans _groupFollowed = new();
    private readonly Queue<Audit> _audits = new();
    private int _auditWait;
    private LandedWords? _landedWords;
    private ResourceRuntimeInputs? _followInputs;
    private bool _recordFollowKnown;
    private bool _groupFollowKnown = true;

    // Whether the reads no range places are known after all: they are added to the dispatch's reads, or, with verify, only
    // kept beside them.
    private bool TryFollowReads(ResolvedDispatch record, in ShaderStageResources stage)
    {
        var mode = LiveSwitches.OverlapFollowedReads.Value;
        if (mode != VerifyMode && _audits.Count != 0)
        {
            // What is left when verify goes off is not looked at any more. Kept, it would be once verify comes back, against
            // memory the guest has used for something else since: every one of them would read as changed.
            DropAudits(_audits.Count);
        }

        if (mode == 0 || ReadLanded is not { } landed || stage.Program?.Plan is not { FollowedReads: { } followed } plan)
        {
            return false;
        }

        if (mode == VerifyMode)
        {
            LookAgain(landed);
        }

        var started = Stopwatch.GetTimestamp();
        var words = _landedWords ??= new LandedWords(landed);
        var inputs = _followInputs ??= new ResourceRuntimeInputs { ReadMemory = words.Read, ReadCleanMemory = words.Read, ReadsClean = true };
        words.Clear();
        inputs.UserData = stage.Resources.UserData;
        inputs.ShaderBase = record.ShaderAddress;
        _recordFollowKnown = followed.TryResolve(plan, inputs, _recordFollowed);
        DispatchChainTally.NoteFollowedReads(_recordFollowKnown, words.BytesRead, Stopwatch.GetTimestamp() - started);
        if (!_recordFollowKnown || mode == VerifyMode)
        {
            return false;
        }

        _groupRecordTouched.AddRange(_recordFollowed);
        _groupRecordRead.AddRange(_recordFollowed);
        _recordAddressed.AddRange(_recordFollowed);
        return true;
    }

    // With verify: whether the followed reads would have kept this dispatch beside the group that unknown ones order it behind.
    private void NoteFollowVerdict()
    {
        if (LiveSwitches.OverlapFollowedReads.Value == VerifyMode)
        {
            DispatchChainTally.NoteFollowVerdict(
                (!_recordUnprovenReads || _recordFollowKnown) && _groupFollowKnown &&
                !_groupWritten.Meets(_recordFollowed) && !_groupFollowed.Meets(_groupRecordWritten));
        }
    }

    private void AddFollowedToGroup()
    {
        if (LiveSwitches.OverlapFollowedReads.Value != VerifyMode)
        {
            return;
        }

        _groupFollowed.Add(_recordFollowed, _recordProgram);
        _groupFollowKnown &= !_recordUnprovenReads || _recordFollowKnown;
        if (!_recordFollowKnown)
        {
            return;
        }

        if (_groupRecordWritten.Count != 0 && _audits.Count < MaxAudits)
        {
            _audits.Enqueue(new Audit(_groupRecordWritten[0].Address, _recordProgram, _landedWords!.Used()));
        }
        else
        {
            DispatchChainTally.NoteFollowAudits(looked: 0, dropped: 1);
        }
    }

    private void ResetFollowedGroup()
    {
        _groupFollowed.Clear();
        _groupFollowKnown = true;
    }

    private void DropAudits(int count)
    {
        for (var index = 0; index < count; index++)
        {
            _audits.Dequeue();
        }

        _auditWait = 0;
        DispatchChainTally.NoteFollowAudits(looked: 0, dropped: count);
    }

    // The first look after a dispatch's output has landed, so after it read its words: one that differs now was either another
    // one when the GPU read it, or was written by the guest in the moment since. One that does not was the one read, unless it
    // was changed and changed back in between. A word that cannot be read leaves its audit out of the ones looked at.
    private void LookAgain(LandedGuestReader landed)
    {
        Span<byte> bytes = stackalloc byte[sizeof(uint)];
        while (_audits.TryPeek(out var audit))
        {
            if (!landed(audit.Written, bytes))
            {
                if (++_auditWait > AuditPatience)
                {
                    DropAudits(1);
                }

                return;
            }

            _audits.Dequeue();
            _auditWait = 0;
            var looked = true;
            foreach (var (address, word) in audit.Words)
            {
                if (!landed(address, bytes))
                {
                    looked = false;
                }
                else if (BitConverter.ToUInt32(bytes) is var now && now != word)
                {
                    DispatchChainTally.NoteFollowChanged(audit.Program, address, word, now);
                    break;
                }
            }

            DispatchChainTally.NoteFollowAudits(looked ? 1 : 0, looked ? 0 : 1);
        }
    }
}
