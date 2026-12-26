// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler;

/// <summary>
/// The decoded instructions of a program. A title keeps every program it has used, but reads the instructions only to plan
/// and to translate it: 25 minutes into a large game 7.2 million of them held 706 of the heap's 3,464 MB. Once the program
/// can be decoded again (<see cref="DecodeAgainWith"/>), a list nobody has asked for during <see cref="Period"/> is let go
/// and the next reader decodes it from the code captured the first time. While anyone still holds the list, the next
/// reader gets that same list.
/// </summary>
internal sealed class Gen5InstructionStore : IEquatable<Gen5InstructionStore>
{
    /// <summary>A list is let go between one and two of these after it was last asked for.</summary>
    internal static readonly TimeSpan Period = TimeSpan.FromSeconds(15);

    internal static readonly bool Enabled = Environment.GetEnvironmentVariable("SHARPEMU_RELEASE_DECODED_SHADERS") != "0";

    // Every store that can decode again, looked over by the timer; those of programs no longer kept fall out.
    private static readonly List<WeakReference<Gen5InstructionStore>> Releasable = [];
    private static Timer? _timer;
    private static long _released;
    private static long _decodedAgain;
    private static (long Released, long DecodedAgain) _reported;
    private static long _reportedAt = Environment.TickCount64 - 60_000;

    private readonly int _identity;
    private volatile IReadOnlyList<Gen5ShaderInstruction>? _list;
    private volatile bool _used = true;
    private Func<IReadOnlyList<Gen5ShaderInstruction>>? _decode;
    private WeakReference<IReadOnlyList<Gen5ShaderInstruction>>? _let;

    public Gen5InstructionStore(IReadOnlyList<Gen5ShaderInstruction> list)
    {
        _list = list;
        _identity = System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(list);
        Count = list.Count;
    }

    /// <summary>How many instructions there are, without decoding a list that was let go.</summary>
    public int Count { get; }

    /// <summary>Whether the list is held now.</summary>
    internal bool IsHeld => _list is not null;

    /// <summary>Whether the list may be let go: there is a way to decode it again.</summary>
    internal bool CanRelease => _decode is not null;

    /// <summary>Lists let go, and lists decoded again, since the process started.</summary>
    internal static (long Released, long DecodedAgain) Totals =>
        (Interlocked.Read(ref _released), Interlocked.Read(ref _decodedAgain));

    public IReadOnlyList<Gen5ShaderInstruction> List
    {
        get
        {
            // Written only when it changes: many threads read the same program.
            if (!_used)
            {
                _used = true;
            }

            return _list ?? Restore();
        }
    }

    /// <summary>
    /// From now on the list may be let go. <paramref name="decode"/> gives an equal one, from what the first decode read;
    /// it runs on any thread.
    /// </summary>
    public void DecodeAgainWith(Func<IReadOnlyList<Gen5ShaderInstruction>> decode)
    {
        if (!Enabled || Count == 0 || Interlocked.CompareExchange(ref _decode, decode, null) is not null)
        {
            return;
        }

        lock (Releasable)
        {
            Releasable.Add(new WeakReference<Gen5InstructionStore>(this));
            _timer ??= new Timer(static _ => ReleaseAndReport(), null, Period, Period);
        }
    }

    // One line a minute while the totals change.
    private static void ReleaseAndReport()
    {
        ReleaseUnused();
        var now = Environment.TickCount64;
        var totals = Totals;
        if (totals == _reported || now - _reportedAt < 60_000)
        {
            return;
        }

        _reported = totals;
        _reportedAt = now;
        int programs, held = 0;
        long heldInstructions = 0;
        lock (Releasable)
        {
            programs = Releasable.Count;
            foreach (var reference in Releasable)
            {
                if (reference.TryGetTarget(out var store) && store.IsHeld)
                {
                    held++;
                    heldInstructions += store.Count;
                }
            }
        }

        Console.Error.WriteLine($"[GPU][INFO] Decoded shaders: programs={programs} held={held} held_instructions={heldInstructions} " +
            $"released={totals.Released} decoded_again={totals.DecodedAgain}");
    }

    /// <summary>Lets go of every list nobody has asked for since the last call; how many those were.</summary>
    internal static int ReleaseUnused()
    {
        var released = 0;
        lock (Releasable)
        {
            for (var index = Releasable.Count - 1; index >= 0; index--)
            {
                if (!Releasable[index].TryGetTarget(out var store))
                {
                    Releasable[index] = Releasable[^1];
                    Releasable.RemoveAt(Releasable.Count - 1);
                }
                else if (store.ReleaseIfUnused())
                {
                    released++;
                }
            }
        }

        Interlocked.Add(ref _released, released);
        return released;
    }

    internal bool ReleaseIfUnused()
    {
        if (_used)
        {
            _used = false;
            return false;
        }

        lock (this)
        {
            if (_decode is null || _list is not { } list)
            {
                return false;
            }

            // Whoever still works with the list (a translation can take a minute) and asks again gets the same objects.
            _let = new WeakReference<IReadOnlyList<Gen5ShaderInstruction>>(list);
            _list = null;
            return true;
        }
    }

    private IReadOnlyList<Gen5ShaderInstruction> Restore()
    {
        lock (this)
        {
            if (_list is { } current)
            {
                return current;
            }

            if (_let?.TryGetTarget(out var kept) == true)
            {
                _list = kept;
                return kept;
            }

            var list = _decode!();
            if (list.Count != Count)
            {
                throw new InvalidOperationException(
                    $"A shader program decoded again has other instructions: count={list.Count} before={Count}.");
            }

            Interlocked.Increment(ref _decodedAgain);
            _list = list;
            _let = null;
            return list;
        }
    }

    // As the list itself compared: by reference.
    public bool Equals(Gen5InstructionStore? other) =>
        ReferenceEquals(this, other) || (other is not null && _identity == other._identity && _list is { } list && ReferenceEquals(list, other._list));

    public override bool Equals(object? obj) => Equals(obj as Gen5InstructionStore);

    public override int GetHashCode() => _identity;
}
