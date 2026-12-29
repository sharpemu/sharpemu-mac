// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>
/// Decodes the instructions of one region at a time. Asking for the code of every instruction by itself would ask the
/// system about its memory each time, so this copies a piece and decodes from that. Belongs to one thread.
/// </summary>
internal sealed class RegionReader : CodeReader
{
    private const int WindowBytes = 1024;
    private const int LongestInstruction = 15;

    private readonly GuestCodeReader _reader;
    private readonly Decoder _decoder;
    private readonly byte[] _bytes = new byte[WindowBytes];
    private ulong _start;
    private int _length;
    private int _next;

    public RegionReader(GuestCodeReader reader)
    {
        _reader = reader;
        _decoder = Decoder.Create(64, this);
    }

    /// <summary>Forgets the copy. The guest may have changed its code since the last region.</summary>
    public void Reset() => _length = 0;

    /// <inheritdoc cref="GuestDecoder.TryRead"/>
    public bool TryRead(ulong address, out Instruction instruction)
    {
        var offset = address - _start;
        if (offset > (ulong)_length || (ulong)_length - offset < LongestInstruction)
        {
            _start = address;
            _length = _reader(address, _bytes);
            offset = 0;
        }

        _next = (int)offset;
        _decoder.IP = address;
        _decoder.Decode(out instruction);
        return !instruction.IsInvalid || _decoder.LastError != DecoderError.NoMoreBytes;
    }

    public override int ReadByte() => _next < _length ? _bytes[_next++] : -1;
}
