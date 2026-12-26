// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>
/// movs, stos, lods, scas and cmps, alone and repeated. rsi, rdi and rcx are up to date before every access,
/// so one that faults can be resumed at the instruction, as on x86.
/// </summary>
internal sealed partial class RegionTranslator
{
    private const int GuestRsi = 6;
    private const int GuestRdi = 7;

    /// <summary>How much a repeated movs or stos moves at a time where nothing can tell the difference.</summary>
    private const int Log2Chunk = 5;
    internal const int ChunkBytes = 1 << Log2Chunk;

    /// <summary>The same for a copy between places that are closer than a chunk.</summary>
    private const int Log2Near = 3;

    private bool EmitString(in Instruction i, RflagsBits live)
    {
        var compares = i.Mnemonic is Mnemonic.Scasb or Mnemonic.Scasw or Mnemonic.Scasd or Mnemonic.Scasq or
            Mnemonic.Cmpsb or Mnemonic.Cmpsw or Mnemonic.Cmpsd or Mnemonic.Cmpsq;
        var repeated = i.HasRepPrefix || i.HasRepnePrefix;
        if (i.SegmentPrefix is Register.FS or Register.GS || i.HasRepnePrefix && !compares)
        {
            return false;
        }

        bool? accumulatorIsTarget = null;
        for (var n = 0; n < i.OpCount; n++)
        {
            switch (i.GetOpKind(n))
            {
                case OpKind.MemorySegRSI or OpKind.MemoryESRDI:
                    break;
                case OpKind.Register when i.GetOpRegister(n).GetFullRegister() == Register.RAX:
                    accumulatorIsTarget = n == 0;
                    break;
                default:
                    // 32-bit addresses and port instructions.
                    return false;
            }
        }

        var log2 = Log2(i.MemorySize.GetSize());
        EmitStep(log2);
        if (compares)
        {
            EmitStringCompare(i, log2, accumulatorIsTarget == true, repeated, live);
        }
        else
        {
            EmitStringMove(log2, accumulatorIsTarget, repeated);
        }

        return true;
    }

    /// <summary>T5 = the size of an element, negative while the direction flag is set.</summary>
    private void EmitStep(int log2)
    {
        _code.LoadStore(true, 3, T5, StateRegister, GuestState.DirectionOffset);
        _code.MovImmediate(T4, 1ul << log2);
        _code.Sub(true, T5, T4, T5, Shift.Lsl, log2 + 1);
    }

    /// <param name="log2">The element size.</param>
    /// <param name="accumulatorIsTarget">True for lods, false for stos, null for movs.</param>
    /// <param name="repeated">Whether rcx counts.</param>
    private void EmitStringMove(int log2, bool? accumulatorIsTarget, bool repeated)
    {
        var loads = accumulatorIsTarget != false;
        var stores = accumulatorIsTarget != true;
        var from = _looks ? T3 : GuestRsi;
        var to = _looks ? AddressRegister : GuestRdi;
        var start = NewLabel();
        var done = NewLabel();
        var single = NewLabel();
        if (stores && ordering == MemoryOrdering.Barriers)
        {
            // The accesses of one string instruction may pass each other, but not what comes before or after.
            StoreBarrier();
        }

        _code.Bind(start);
        if (repeated && stores)
        {
            _code.LoadStore(true, 3, T0, StateRegister, GuestState.DirectionOffset);
            _code.Cbnz(true, T0, single);
            var near = loads && !_looks && log2 < Log2Near ? NewLabel() : null;
            if (loads)
            {
                EmitBranchIfCloserThan(Log2Chunk, near ?? single);
            }
            else
            {
                _code.DuplicateGeneral(log2, V0, GuestRax);
            }

            var chunk = NewLabel();
            _code.Bind(chunk);
            _code.LsrImmediate(true, T0, GuestRcx, Log2Chunk - log2);
            var rest = _looks ? single : NewLabel();
            _code.Cbz(true, T0, rest);
            if (_looks)
            {
                // At an end of the moved range, single elements take over until it is passed.
                if (loads)
                {
                    EmitLookUpChunk(from, GuestRsi, 1 << Log2Chunk, single);
                }

                EmitLookUpChunk(to, GuestRdi, 1 << Log2Chunk, single);
            }

            if (loads)
            {
                _code.LoadStoreVectorPair(true, V0, V1, from);
            }

            _code.LoadStoreVectorPair(false, V0, loads ? V1 : V0, to);
            if (loads)
            {
                _code.AddSubImmediate(true, false, GuestRsi, GuestRsi, 1 << Log2Chunk);
            }

            _code.AddSubImmediate(true, false, GuestRdi, GuestRdi, 1 << Log2Chunk);
            _code.AddSubImmediate(true, true, GuestRcx, GuestRcx, 1ul << (Log2Chunk - log2));
            _code.B(chunk);
            if (!_looks)
            {
                // Less than a chunk is left, and the bits of rcx say what it is made of.
                _code.Bind(rest);
                for (var part = Log2Chunk - 1; part >= log2; part--)
                {
                    var without = NewLabel();
                    _code.Tbz(GuestRcx, part - log2, without);
                    EmitMovePart(part, log2, loads);
                    _code.Bind(without);
                }

                _code.B(done);
            }

            if (near is not null)
            {
                // Moving things in a list by one place is a copy like this.
                _code.Bind(near);
                EmitBranchIfCloserThan(Log2Near, single);
                var again = NewLabel();
                _code.Bind(again);
                _code.LsrImmediate(true, T0, GuestRcx, Log2Near - log2);
                _code.Cbz(true, T0, single);
                EmitMovePart(Log2Near, log2, loads);
                _code.B(again);
            }
        }

        _code.Bind(single);
        if (repeated)
        {
            _code.Cbz(true, GuestRcx, done);
        }

        if (loads)
        {
            if (_looks)
            {
                EmitLookUp(from, GuestRsi);
            }

            _code.LoadStore(true, log2, T2, from);
        }

        if (stores)
        {
            if (_looks)
            {
                EmitLookUp(to, GuestRdi);
            }

            _code.LoadStore(false, log2, loads ? T2 : GuestRax, to);
            _code.Add(true, GuestRdi, GuestRdi, T5);
        }

        if (loads)
        {
            _code.Add(true, GuestRsi, GuestRsi, T5);
        }

        if (accumulatorIsTarget == true)
        {
            WriteAccumulator(log2);
        }

        if (repeated)
        {
            _code.AddSubImmediate(true, true, GuestRcx, GuestRcx, 1);
            _code.B(_looks ? start : single);
        }

        _code.Bind(done);
        if (loads && ordering == MemoryOrdering.Barriers)
        {
            _code.DmbIshld();
        }
    }

    /// <summary>
    /// Goes to a label if source and destination are so close that a copy in pieces of this size would read what it
    /// has just written, or could not be resumed after half a piece.
    /// </summary>
    private void EmitBranchIfCloserThan(int log2Piece, Label label)
    {
        _code.Sub(true, T0, GuestRdi, GuestRsi);
        _code.AddSubImmediate(true, false, T0, T0, (1ul << log2Piece) - 1);
        _code.LsrImmediate(true, T0, T0, log2Piece + 1);
        _code.Cbz(true, T0, label);
    }

    /// <summary>One access of up to 16 bytes of a repeated movs or stos, and what x86 does to the registers for it.</summary>
    private void EmitMovePart(int log2Part, int log2, bool loads)
    {
        if (loads)
        {
            _code.LoadStoreVector(true, log2Part, V0, GuestRsi, 0);
        }

        _code.LoadStoreVector(false, log2Part, V0, GuestRdi, 0);
        if (loads)
        {
            _code.AddSubImmediate(true, false, GuestRsi, GuestRsi, 1ul << log2Part);
        }

        _code.AddSubImmediate(true, false, GuestRdi, GuestRdi, 1ul << log2Part);
        _code.AddSubImmediate(true, true, GuestRcx, GuestRcx, 1ul << (log2Part - log2));
    }

    private void WriteAccumulator(int log2)
    {
        if (log2 >= 2)
        {
            _code.Mov(log2 == 3, GuestRax, T2);
        }
        else
        {
            _code.Bfi(true, GuestRax, T2, 0, 8 << log2);
        }
    }

    private void EmitStringCompare(in Instruction i, int log2, bool withAccumulator, bool repeated, RflagsBits live)
    {
        var bits = 8 << log2;
        var from = _looks ? AddressRegister : GuestRsi;
        var to = _looks ? AddressRegister : GuestRdi;
        var again = NewLabel();
        var done = NewLabel();
        _code.Bind(again);
        if (repeated)
        {
            // Without a single comparison the flags stay as they are.
            _code.Cbz(true, GuestRcx, done);
        }

        if (withAccumulator)
        {
            _code.Ubfx(true, T2, GuestRax, 0, bits);
        }
        else
        {
            if (_looks)
            {
                EmitLookUp(from, GuestRsi);
            }

            LoadInOrder(log2, T2, from);
        }

        if (_looks)
        {
            EmitLookUp(to, GuestRdi);
        }

        LoadInOrder(log2, T3, to);
        _code.Add(true, GuestRdi, GuestRdi, T5);
        if (!withAccumulator)
        {
            _code.Add(true, GuestRsi, GuestRsi, T5);
        }

        if (repeated)
        {
            _code.AddSubImmediate(true, true, GuestRcx, GuestRcx, 1);
        }

        AddSubCore(true, bits, T4, T2, T3, repeated ? live | RflagsBits.ZF : live);
        if (repeated)
        {
            _code.B(i.HasRepnePrefix ? Cond.Ne : Cond.Eq, again);
        }

        _code.Bind(done);
    }

    /// <summary>One element of scas or cmps. Unlike those of movs, x86 promises to read them one after the other.</summary>
    private void LoadInOrder(int log2, int target, int address)
    {
        _code.LoadStore(true, log2, target, address);
        if (ordering == MemoryOrdering.Barriers)
        {
            _code.DmbIshld();
        }
    }
}
