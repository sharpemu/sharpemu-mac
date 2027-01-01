// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>Reads guest memory without a wait: false when the GPU has yet to write some of the bytes (IRenderHost.TryReadGuestIfLanded).</summary>
public delegate bool LandedGuestReader(ulong address, Span<byte> destination);

/// <summary>
/// The words one evaluation reads through a <see cref="LandedGuestReader"/>, taken a line of 64 bytes at a time: the pointers
/// and V#s of a list lie side by side, and each read asks the host for the GPU writes over its bytes. Which words were used is
/// kept with them, so that they can be looked at again.
/// </summary>
internal sealed class LandedWords(LandedGuestReader read)
{
    private const int LineBytes = 64;
    private const int MaxLines = 64;

    private readonly ulong[] _addresses = new ulong[MaxLines];
    private readonly byte[] _bytes = new byte[MaxLines * LineBytes];
    private readonly ushort[] _used = new ushort[MaxLines];
    private int _count;

    /// <summary>The bytes asked of the host since <see cref="Clear"/>.</summary>
    public int BytesRead { get; private set; }

    public void Clear()
    {
        _count = 0;
        BytesRead = 0;
    }

    public bool Read(ulong address, out uint word)
    {
        var line = address & ~(ulong)(LineBytes - 1);
        var offset = (int)(address - line);
        for (var index = _count - 1; (address & 3) == 0 && index >= 0; index--)
        {
            if (_addresses[index] == line)
            {
                return Take(index, offset, out word);
            }
        }

        if ((address & 3) == 0 && _count < MaxLines && read(line, _bytes.AsSpan(_count * LineBytes, LineBytes)))
        {
            BytesRead += LineBytes;
            _addresses[_count] = line;
            _used[_count] = 0;
            return Take(_count++, offset, out word);
        }

        // The line may end at a page nothing maps, or hold other bytes the GPU has yet to write.
        word = 0;
        BytesRead += sizeof(uint);
        return read(address, MemoryMarshal.AsBytes(new Span<uint>(ref word)));
    }

    private bool Take(int index, int offset, out uint word)
    {
        _used[index] |= (ushort)(1 << (offset / sizeof(uint)));
        word = MemoryMarshal.Read<uint>(_bytes.AsSpan((index * LineBytes) + offset));
        return true;
    }

    /// <summary>The words used so far, for a look at them later.</summary>
    public (ulong Address, uint Word)[] Used()
    {
        var used = new List<(ulong, uint)>();
        for (var index = 0; index < _count; index++)
        {
            for (var word = 0; word < LineBytes / sizeof(uint); word++)
            {
                if ((_used[index] & (1 << word)) != 0)
                {
                    var offset = word * sizeof(uint);
                    used.Add((_addresses[index] + (ulong)offset, MemoryMarshal.Read<uint>(_bytes.AsSpan((index * LineBytes) + offset))));
                }
            }
        }

        return [.. used];
    }
}
