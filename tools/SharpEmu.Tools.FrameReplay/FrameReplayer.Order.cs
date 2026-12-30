// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.InteropServices;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.FrameState;

namespace SharpEmu.FrameReplay;

// When the recorded guest may go on, and when the command streams may: kept in the order the recording saw.
internal sealed unsafe partial class FrameReplayer
{
    // Labels that packets write, of which a later value came and nothing had written the recorded one.
    private readonly HashSet<string> _passed = [];

    // The same of labels no packet writes, a counter in a shader for one: there every value the replay did not see looks like this.
    private readonly HashSet<string> _passedUntold = [];

    private void WaitForLabel(ulong address, byte[] value, int index)
    {
        var host = _guest.Host(address, out _);
        var length = value.Length;
        if (_storesBefore.TryGetValue(index, out var ahead))
        {
            ahead.ForEach(StoreAll);
        }

        if (new ReadOnlySpan<byte>(host, length).SequenceEqual(value))
        {
            _ = TakeNote(address, value, ulong.MaxValue);
            return;
        }

        // The GPU may be further than it was then: a value the recording saw there later says that this one was there too.
        // A value the GPU has overwritten since is not there to be seen, but its work is finished (TakeNote).
        List<byte[]> accepted = [value];
        var seen = _labelEvents[(address, length)];
        for (var later = seen.BinarySearch(index) + 1; later < seen.Count; later++)
        {
            accepted.Add(LabelValue(seen[later], length));
        }

        var waited = Stopwatch.StartNew();
        GuestWaitsAt(index);
        WaitUntil(
            () =>
            {
                if (accepted.Exists(bytes => new ReadOnlySpan<byte>(host, length).SequenceEqual(bytes)))
                {
                    // Used up, or the same value would be taken as seen once more before it is written again.
                    if (!TakeNote(address, value, ulong.MaxValue) && !new ReadOnlySpan<byte>(host, length).SequenceEqual(value))
                    {
                        (_tells.ContainsKey(address) ? _passed : _passedUntold).Add($"0x{address:X} = {Convert.ToHexString(value)} (event {index})");
                    }

                    return true;
                }

                if (TakeNote(address, value, _backend.FinishedWork))
                {
                    return true;
                }

                // Seldom: the question takes a lock of the thread that is measured.
                if (waited.ElapsedMilliseconds >= 3)
                {
                    // A value stored without any GPU work of its own is there as soon as nothing is under way.
                    if (_backend.StandsStill())
                    {
                        if (TakeNote(address, value, ulong.MaxValue))
                        {
                            return true;
                        }

                        // The GPU counts here by itself and is through with all it has: past the last value the guest looked at.
                        if (!_tells.ContainsKey(address) && CountsUp([.. seen.Select(at => LabelValue(at, length))]) &&
                            IsPast(new ReadOnlySpan<byte>(host, length), value))
                        {
                            _passedUntold.Add($"0x{address:X} = {Convert.ToHexString(value)} (event {index})");
                            return true;
                        }
                    }

                    _ = TryStoreAhead(index);
                    waited.Restart();
                }

                return false;
            },
            $"label 0x{address:X} = {Convert.ToHexString(value)} (event {index} of {_index.Count})", () => $"0x{address:X} holds {Convert.ToHexString(new ReadOnlySpan<byte>(host, length))}, last written: {DescribeNotes(address)}",
            // A value some packet gives is told as soon as a stream comes to it; one the GPU finds out itself is there once it is through.
            () => _tells.ContainsKey(address) ? _backend.StreamsStand() && !IsTold(address, value) : _backend.StandsStill());
    }

    private byte[] LabelValue(int index, int length) => _events.AsSpan(_index[index].At + sizeof(ulong), length).ToArray();

    /// <summary>Whether a label is a counter by all the recording saw of it: whole words that only grow, and did.</summary>
    internal static bool CountsUp(IReadOnlyList<byte[]> values) =>
        values.Count > 1 && values.All(static value => value.Length is 4 or 8) && values.Zip(values.Skip(1)).All(static pair => !IsPast(pair.First, pair.Second)) &&
        IsPast(values[^1], values[0]);

    internal static bool IsPast(ReadOnlySpan<byte> held, ReadOnlySpan<byte> value) => held.Length switch
    {
        4 => MemoryMarshal.Read<uint>(held) > MemoryMarshal.Read<uint>(value),
        8 => MemoryMarshal.Read<ulong>(held) > MemoryMarshal.Read<ulong>(value),
        _ => false,
    };

    private void FindLabelStores()
    {
        foreach (var (address, _) in _labelEvents.Keys)
        {
            _told[address] = [];
        }

        var labels = _labelEvents.Keys.OrderBy(static label => label.Address).ToArray();
        var longest = (ulong)labels.Select(static label => label.Length).DefaultIfEmpty().Max();
        for (var index = 0; index < _index.Count; index++)
        {
            var (kind, at, length) = _index[index];
            if (kind != FrameEventKind.Write)
            {
                continue;
            }

            for (var body = _events.AsSpan(at, length); !body.IsEmpty;)
            {
                var address = MemoryMarshal.Read<ulong>(body);
                var bytes = MemoryMarshal.Read<int>(body[8..]);
                // The first label that can reach the range.
                var (low, high) = (0, labels.Length);
                while (low < high)
                {
                    var middle = (low + high) / 2;
                    (low, high) = labels[middle].Address + longest <= address ? (middle + 1, high) : (low, middle);
                }

                for (; low < labels.Length && labels[low].Address < address + (ulong)bytes; low++)
                {
                    if (labels[low].Address + (ulong)labels[low].Length > address)
                    {
                        if (!_labelStores.TryGetValue(index, out var touched))
                        {
                            _labelStores[index] = touched = [];
                        }

                        touched.Add(labels[low].Address);
                    }
                }

                body = body[(12 + bytes)..];
            }
        }
    }

    // ---- the order of the guest's stores and the command streams ----

    // The guest fills in packets while the GPU runs: it closes a gate (a REWIND, a label the stream waits for), stores behind it, and
    // opens it. A recording has the outcome of those stores, not each of them, so a stream that ran beside them could read a packet
    // half stored, or one that the guest had not come to yet: this GPU may be faster than the recorded one. So the guest goes first.
    // In the first pass a stream passes a gate only while the guest waits for something that is not there yet, one gate at a time. That
    // says for each gate which wait of the guest it is needed for. Every later pass opens them all as soon as the guest comes to that wait.
    private readonly Lock _gatesGate = new();
    private readonly Dictionary<(int Queue, int Number), (ulong Packet, int Wait)> _gates = [];
    private readonly Dictionary<int, int> _passedGates = [];
    private const int BeforePass = -1;
    private const int BehindPass = int.MaxValue;
    // The event the guest waits at, or waited at last.
    private int _guestAt = BehindPass;
    private int _steps;
    private int _changedGates;
    private bool _streamsMoved = true;
    private volatile bool _inCall;

    // On the thread that runs the command streams, as they come to an open gate.
    private bool MayGoOn(int queue, ulong packet)
    {
        lock (_gatesGate)
        {
            var number = _passedGates.GetValueOrDefault(queue);
            var known = _gates.TryGetValue((queue, number), out var gate) && gate.Packet == packet;
            if (!known || gate.Wait > _guestAt)
            {
                if (_guestAt != BehindPass)
                {
                    if (_steps == 0)
                    {
                        return false;
                    }

                    _steps--;
                }

                _changedGates++;
                _gates[(queue, number)] = (packet, _guestAt);
            }

            _passedGates[queue] = number + 1;
            return true;
        }
    }

    private void GuestWaitsAt(int index)
    {
        lock (_gatesGate)
        {
            if (index == BeforePass)
            {
                _passedGates.Clear();
                _changedGates = 0;
            }

            _guestAt = index;
            _steps = 0;
        }

        _streamsMoved = true;
        _backend.LookAgain();
    }

    // The streams stand and what the guest waits for is not there. They look once more first: one may have come to a gate just before
    // the guest came to its wait.
    private void Step(ref bool looked)
    {
        if (looked)
        {
            lock (_gatesGate)
            {
                _steps = 1;
            }
        }

        looked = !looked;
        _backend.LookAgain();
    }

    // While the thread that plays the guest is inside a call.
    private void StepInCalls()
    {
        var looked = false;
        while (!_stopping)
        {
            Thread.Sleep(1);
            if (_inCall && _backend.StandsStill() && _inCall)
            {
                Step(ref looked);
            }
        }
    }

    // Before the guest stores.
    private void HoldStreams()
    {
        lock (_gatesGate)
        {
            _steps = 0;
        }

        if (_streamsMoved)
        {
            WaitUntil(_backend.StreamsStand, "the end of what the command streams do before the next gate");
            _streamsMoved = false;
        }
    }

    // On the thread that records the GPU's work.
    private void NoteLabel(ulong address, ReadOnlySpan<byte> value)
    {
        var start = FrameRecordingFiles.LabelStart(value.Length);
        value = value[start..];
        if (_told.TryGetValue(address + (ulong)start, out var told))
        {
            lock (told)
            {
                told.Add((value.ToArray(), _backend.RecordedWork));
                var last = _tells.GetOrAdd(address + (ulong)start, static _ => []);
                last.Enqueue(told[^1].Value);
                while (last.Count > 8)
                {
                    _ = last.Dequeue();
                }
            }
        }
    }

    // Labels some packet gave the value of, with the last ones.
    private readonly ConcurrentDictionary<ulong, Queue<byte[]>> _tells = [];

    private bool IsTold(ulong address, byte[] value)
    {
        lock (_told[address])
        {
            return _told[address].Exists(note => note.Value.AsSpan().SequenceEqual(value));
        }
    }

    private string DescribeNotes(ulong address)
    {
        lock (_told[address])
        {
            return _tells.TryGetValue(address, out var last) ? string.Join(' ', last.Select(Convert.ToHexString)) : "by no packet";
        }
    }

    private void ForgetLabels()
    {
        foreach (var told in _told.Values)
        {
            lock (told)
            {
                told.Clear();
            }
        }
    }

    // Whether finished work wrote the value: it was there, whatever the GPU made of the memory since. The guest made nothing of it: a
    // store of the guest forgets what was told before (StoreAll).
    private bool TakeNote(ulong address, byte[] value, ulong finished)
    {
        var told = _told[address];
        lock (told)
        {
            var found = told.FindIndex(note => note.Work <= finished && note.Value.AsSpan().SequenceEqual(value));
            if (found < 0)
            {
                return false;
            }

            told.RemoveRange(0, found + 1);
            return true;
        }
    }

    // One look of the recorder finds labels and stores together and puts the labels first. When the GPU waits for a store that the
    // same stretch holds behind the label, the label cannot have come first: that store, and those before it, go ahead of it, in
    // every pass. Nothing is decided by time: the GPU says what it stands at.
    private bool TryStoreAhead(int label)
    {
        if (label + 1 == _index.Count || _index[label + 1].Kind is not (FrameEventKind.LabelSeen or FrameEventKind.Write))
        {
            return false;
        }

        var words = _backend.StandsAt();
        if (words.Count == 0)
        {
            return false;
        }

        var writes = new List<int>();
        for (var index = label + 1; index < _index.Count && _index[index].Kind is FrameEventKind.LabelSeen or FrameEventKind.Write; index++)
        {
            if (_index[index].Kind == FrameEventKind.LabelSeen || _storedEarly.Contains(index))
            {
                continue;
            }

            writes.Add(index);
            if (words.Any(word => Holds(index, word)))
            {
                foreach (var write in writes)
                {
                    _storedEarly.Add(write);
                    StoreAll(write);
                }

                if (!_storesBefore.TryGetValue(label, out var before))
                {
                    _storesBefore[label] = before = [];
                }

                before.AddRange(writes);
                _backend.LookAgain();
                return true;
            }
        }

        return false;
    }

    private bool Holds(int index, ulong word)
    {
        var (_, at, length) = _index[index];
        for (var body = _events.AsSpan(at, length); !body.IsEmpty;)
        {
            var address = MemoryMarshal.Read<ulong>(body);
            var bytes = MemoryMarshal.Read<int>(body[8..]);
            if (address < word + sizeof(ulong) && word < address + (ulong)bytes)
            {
                return true;
            }

            body = body[(12 + bytes)..];
        }

        return false;
    }

    // The shaders compiled ahead of a cold start take minutes and hold back the first submission: no part of what is waited for later.
    private void WaitUntilPrepared()
    {
        var clock = Stopwatch.StartNew();
        var told = TimeSpan.Zero;
        for (string? last = null; _backend.Preparing is { } what; Thread.Sleep(50))
        {
            ThrowIfFailed();
            if (what != last)
            {
                // A new text is what the watchdog takes for progress.
                last = _doing = what;
            }

            if (clock.Elapsed - told > TimeSpan.FromSeconds(10))
            {
                told = clock.Elapsed;
                Say($"the first pass waits for {what}");
            }
        }

        if (clock.Elapsed.TotalSeconds >= 1)
        {
            Say($"the shaders compiled ahead took {clock.Elapsed.TotalSeconds:F0} s");
        }
    }

    // With instead: something the GPU does, and what is there in its place. Then a GPU that stands still ends the wait early.
    private void WaitUntil(Func<bool> done, string what, Func<string>? instead = null, Func<bool>? stands = null)
    {
        var looked = false;
        var step = Stopwatch.StartNew();
        var clock = Stopwatch.StartNew();
        var asked = TimeSpan.Zero;
        TimeSpan? still = null;
        // A pass that still compiles shaders may take minutes to a label, but never stands still for long: no progress ends the wait.
        var (finished, moved) = (0UL, TimeSpan.Zero);
        var spin = new SpinWait();
        while (true)
        {
            // Asked before what is waited for: that comes first.
            var steps = stands is not null && step.Elapsed.TotalMilliseconds >= 0.1 && stands();
            if (done())
            {
                break;
            }

            ThrowIfFailed();
            if (steps)
            {
                Step(ref looked);
                step.Restart();
            }

            var now = clock.Elapsed;
            if (instead is not null && now - asked > TimeSpan.FromMilliseconds(100))
            {
                asked = now;
                still = _backend.StandsStill() ? still ?? now : null;
                if (_backend.FinishedWork is var work && work != finished)
                {
                    (finished, moved) = (work, now);
                }

                // One program can take longer than all the patience there is, on a busy machine.
                if (GuestGpuProgress.Shared.Sample().Compiles > 0)
                {
                    moved = now;
                }
            }

            var over = now - still > _options.StillPatience;
            if (over || now - moved > _options.Patience)
            {
                var state = instead is null ? "" : $"; {instead()}; the queues: {_backend.DescribeQueues()}";
                Fail($"{what} did not come {(over ? $"and the GPU has stood still for {_options.StillPatience.TotalSeconds:F0} s" : $"within {_options.Patience.TotalSeconds:F0} s{(moved > TimeSpan.Zero ? " of the last finished GPU work or compile" : "")}")}{state}. " +
                    "The recording saw it at this point: either it is not complete, or this build does not do what the recorded one did");
                ThrowIfFailed();
            }

            spin.SpinOnce(sleep1Threshold: 200);
        }
    }
}
