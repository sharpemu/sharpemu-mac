// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.Win32.SafeHandles;

namespace SharpEmu.Libs.Gpu.FrameState;

/// <summary>What happened between two frames of a recording, in the order the GPU side saw it (docs/macos/frame-replay.md).</summary>
public enum FrameEventKind : byte
{
    /// <summary>What the guest gave the GPU side: its type (<see cref="FrameRecordKind"/>, (u32), its payload.</summary>
    Record = 1,

    /// <summary>A question of the guest that waits for its answer: its opcode (<see cref="FrameCallKind"/>, u32), the length of the request (u32), the request, the response.</summary>
    Call = 2,

    /// <summary>Stores of the guest CPU: address (u64), length (u32), bytes; repeated.</summary>
    Write = 3,

    /// <summary>A guest view changed: kind (u32), protection (u32), address, size, offset (u64).</summary>
    View = 4,

    /// <summary>The display buffers' hold table took these bytes.</summary>
    DisplayTable = 5,

    /// <summary>The guest could read this GPU label from here on: address (u64), bytes. What the guest does next may follow from it.</summary>
    LabelSeen = 6,

    /// <summary>The guest was told of the n-th step of this kind since the start: kind (u32), count (u32).</summary>
    Progress = 7,

    /// <summary>The GPU's memory manager heard of a mapping: <see cref="FrameSpanChange"/> (u32), protection (u32), address, size (u64).</summary>
    Span = 8,
}

public enum FrameSpanChange : uint
{
    Register = 1,
    Protect = 2,
    Unregister = 3,
}

public enum FrameProgress : uint
{
    Interrupt = 1,
    FlipOnGpu = 2,
}

public sealed record FrameRecordingHeader
{
    public const int CurrentFormat = 1;
    public const uint SplitProtocol = 29;
    public const uint CurrentProtocol = 30;

    public int Format { get; init; } = CurrentFormat;

    /// <summary>
    /// What the records are laid out as. 29: a recording of the time the GPU side was a process of its own, whose last protocol this
    /// was; its records and answers are read as they are (FrameRecordingMessages.cs). 30: one of a single process.
    /// </summary>
    public uint Protocol { get; init; } = CurrentProtocol;
    public int Frames { get; init; }
    public ulong BackingBytes { get; init; }
    public long PageBytes { get; init; }
    public long StoredBytes { get; init; }
    public long EventBytes { get; init; }
    public int Events { get; init; }
    public int Submissions { get; init; }
    public long GuestWriteBytes { get; init; }
    public int LabelsSeen { get; init; }
    public long AmbiguousBytes { get; init; }
    public int UnexplainedPages { get; init; }
    public double SnapshotSeconds { get; init; }
    public string[] Lost { get; init; } = [];
    public string TitleId { get; init; } = "";

    /// <summary>The SHARPEMU_* settings of the process that recorded, without those that name a place on its disk.</summary>
    public Dictionary<string, string> Settings { get; init; } = [];
}

/// <summary>The files of one recording. The header is written last: a folder without one is no recording.</summary>
public static class FrameRecordingFiles
{
    public const string Header = "header.json";
    public const string Pages = "pages.bin";
    public const string Events = "events.bin";
    public const string State = "state.bin";

    public static readonly JsonSerializerOptions Json = new() { WriteIndented = true };

    // Settings that say where a process writes or who controls it, not how it draws.
    private static readonly string[] OfTheRun = ["SHARPEMU_LIVE_", "SHARPEMU_FRAME_RECORD", "SHARPEMU_FRAME_TRACE", "SHARPEMU_GPU_HOST_", "SHARPEMU_WINID", "SHARPEMU_GPU_PROCESS",
        "SHARPEMU_FRAME_REPLAY", "SHARPEMU_METAL_V2_PROFILE_", "SHARPEMU_MEM_LIMIT_MB"];

    /// <summary>Whether a setting says how frames are drawn, so that a replay takes it over from the recording.</summary>
    public static bool IsOfTheFrames(string name) => !Array.Exists(OfTheRun, prefix => name.StartsWith(prefix, StringComparison.Ordinal));

    /// <summary>Of a long write the guest is taken to look at the end.</summary>
    public static int LabelStart(int length) => length > 64 ? length - 8 : 0;

    public static Dictionary<string, string> ReadSettings() => Environment.GetEnvironmentVariables().Cast<System.Collections.DictionaryEntry>()
        .Select(static entry => (Name: (string)entry.Key, Value: (string?)entry.Value ?? ""))
        .Where(static entry => entry.Name.StartsWith("SHARPEMU_", StringComparison.Ordinal) && !entry.Value.Contains('/') &&
            IsOfTheFrames(entry.Name))
        .OrderBy(static entry => entry.Name, StringComparer.Ordinal)
        .ToDictionary(static entry => entry.Name, static entry => entry.Value);

    public static FrameRecordingHeader ReadHeader(string folder)
    {
        var path = Path.Combine(folder, Header);
        if (!File.Exists(path))
        {
            throw new InvalidDataException($"{folder} is no complete recording: it has no {Header} (the recording was cut short).");
        }

        var header = JsonSerializer.Deserialize<FrameRecordingHeader>(File.ReadAllText(path), Json)
            ?? throw new InvalidDataException($"{path} is empty.");
        if (header.Format != FrameRecordingHeader.CurrentFormat || header.Protocol is not (FrameRecordingHeader.SplitProtocol or FrameRecordingHeader.CurrentProtocol))
        {
            throw new InvalidDataException(
                $"{folder} has format {header.Format}, protocol {header.Protocol}; this build reads {FrameRecordingHeader.CurrentFormat} " +
                $"and {FrameRecordingHeader.SplitProtocol} or {FrameRecordingHeader.CurrentProtocol}. Record again.");
        }

        if (new FileInfo(Path.Combine(folder, Pages)).Length != header.StoredBytes ||
            new FileInfo(Path.Combine(folder, Events)).Length != header.EventBytes)
        {
            throw new InvalidDataException($"{folder} is damaged: its files are not as long as its header says.");
        }

        return header;
    }
}

/// <summary>
/// The guest memory of a recording: blocks of 4 MiB of the backing object, each with the 16 KiB pages of it that hold anything,
/// compressed together. A page that is not there is zero.
/// </summary>
public static unsafe class FramePages
{
    public const int PageBytes = 16 * 1024;
    public const int BlockPages = 256;
    public const int BlockBytes = PageBytes * BlockPages;
    private const int MaskWords = BlockPages / 64;
    private const int HeaderBytes = sizeof(ulong) * (1 + MaskWords) + sizeof(int);

    /// <summary>Writes the pages of <paramref name="ranges"/> (offsets into the backing, page aligned) that are not all zero.</summary>
    /// <param name="hashes">Takes one hash per page of each block touched, 0 for a zero page.</param>
    public static (long PageBytes, long StoredBytes) Save(
        string path, byte* backing, IReadOnlyList<(ulong Offset, ulong Size)> ranges, long mostBytes, ConcurrentDictionary<ulong, ulong[]> hashes)
    {
        var blocks = new Dictionary<ulong, ulong[]>();
        foreach (var (offset, size) in ranges)
        {
            for (var page = offset / PageBytes; page < (offset + size + PageBytes - 1) / PageBytes; page++)
            {
                var block = page / BlockPages * BlockBytes;
                if (!blocks.TryGetValue(block, out var mask))
                {
                    blocks[block] = mask = new ulong[MaskWords];
                }

                mask[page % BlockPages / 64] |= 1UL << (int)(page % 64);
            }
        }

        using var file = File.OpenHandle(path, FileMode.CreateNew, FileAccess.Write, FileShare.Read);
        long position = 0;
        long pages = 0;
        Parallel.ForEach(
            blocks,
            new ParallelOptions { MaxDegreeOfParallelism = Math.Clamp(Environment.ProcessorCount - 2, 1, 8) },
            static () => (Raw: new byte[BlockBytes], Packed: new byte[HeaderBytes + BlockBytes + BlockBytes / 16 + 4096]),
            (entry, _, buffers) =>
            {
                var (block, mask) = entry;
                var kept = new ulong[MaskWords];
                var blockHashes = new ulong[BlockPages];
                var length = 0;
                var present = HostPages.Present(backing + block, BlockBytes);
                for (var page = 0; page < BlockPages; page++)
                {
                    var source = new ReadOnlySpan<byte>(backing + block + (ulong)(page * PageBytes), PageBytes);
                    if ((mask[page / 64] & (1UL << (page % 64))) == 0 || !present[page] || !source.ContainsAnyExcept((byte)0))
                    {
                        continue;
                    }

                    // Hashed from the copy: the guest may store into the page meanwhile, and that store is recorded as one.
                    source.CopyTo(buffers.Raw.AsSpan(length));
                    blockHashes[page] = Hash(buffers.Raw.AsSpan(length, PageBytes));
                    kept[page / 64] |= 1UL << (page % 64);
                    length += PageBytes;
                }

                hashes[block] = blockHashes;
                if (length == 0)
                {
                    return buffers;
                }

                var packed = Lz4.Encode(buffers.Raw.AsSpan(0, length), buffers.Packed.AsSpan(HeaderBytes));
                if (packed == 0)
                {
                    buffers.Raw.AsSpan(0, length).CopyTo(buffers.Packed.AsSpan(HeaderBytes));
                    packed = length;
                }

                MemoryMarshal.Write(buffers.Packed, block);
                MemoryMarshal.AsBytes<ulong>(kept).CopyTo(buffers.Packed.AsSpan(sizeof(ulong)));
                MemoryMarshal.Write(buffers.Packed.AsSpan(HeaderBytes - sizeof(int)), packed);
                var total = HeaderBytes + packed;
                var at = Interlocked.Add(ref position, total) - total;
                if (at + total > mostBytes)
                {
                    throw new IOException($"The guest memory takes more than the {mostBytes >> 30} GiB a recording may have.");
                }

                RandomAccess.Write(file, buffers.Packed.AsSpan(0, total), at);
                Interlocked.Add(ref pages, length);
                return buffers;
            },
            static _ => { });
        return (pages, position);
    }

    /// <summary>One block: the pages that hold anything, in <paramref name="pages"/> one behind the other. Called on several threads.</summary>
    public delegate void BlockReader(ulong block, ulong[] mask, ReadOnlySpan<byte> pages);

    public static bool Holds(ulong[] mask, int page) => (mask[page / 64] & (1UL << (page % 64))) != 0;

    public static void Load(string path, byte* backing, ulong backingBytes) => Read(path, backingBytes, (block, mask, pages) =>
    {
        for (var (page, from) = (0, 0); page < BlockPages; page++)
        {
            if (Holds(mask, page))
            {
                pages.Slice(from, PageBytes).CopyTo(new Span<byte>(backing + block + (ulong)(page * PageBytes), PageBytes));
                from += PageBytes;
            }
        }
    });

    public static void Read(string path, ulong backingBytes, BlockReader take)
    {
        using var file = File.OpenHandle(path);
        var length = RandomAccess.GetLength(file);
        var blocks = new List<long>();
        var head = new byte[HeaderBytes];
        for (long at = 0; at < length;)
        {
            ReadExactly(file, head, at);
            blocks.Add(at);
            at += HeaderBytes + MemoryMarshal.Read<int>(head.AsSpan(HeaderBytes - sizeof(int)));
        }

        Parallel.ForEach(blocks, new ParallelOptions { MaxDegreeOfParallelism = Math.Clamp(Environment.ProcessorCount - 2, 1, 8) },
            static () => (Raw: new byte[BlockBytes], Packed: new byte[HeaderBytes + BlockBytes]),
            (at, _, buffers) =>
            {
                ReadExactly(file, buffers.Packed.AsSpan(0, HeaderBytes), at);
                var block = MemoryMarshal.Read<ulong>(buffers.Packed);
                var mask = MemoryMarshal.Cast<byte, ulong>(buffers.Packed.AsSpan(sizeof(ulong), MaskWords * sizeof(ulong))).ToArray();
                var packed = MemoryMarshal.Read<int>(buffers.Packed.AsSpan(HeaderBytes - sizeof(int)));
                var raw = mask.Sum(static word => System.Numerics.BitOperations.PopCount(word)) * PageBytes;
                if (block + BlockBytes > backingBytes && block >= backingBytes || packed <= 0 || packed > raw)
                {
                    throw new InvalidDataException($"The recording's memory is damaged at 0x{at:X}.");
                }

                ReadExactly(file, buffers.Packed.AsSpan(0, packed), at + HeaderBytes);
                var source = buffers.Packed;
                if (packed != raw)
                {
                    if (Lz4.Decode(buffers.Packed.AsSpan(0, packed), buffers.Raw) != raw)
                    {
                        throw new InvalidDataException($"The recording's memory does not decompress at 0x{at:X}.");
                    }

                    source = buffers.Raw;
                }

                take(block, mask, source.AsSpan(0, raw));
                return buffers;
            },
            static _ => { });
    }

    /// <summary>A hash of whole pages; never 0 for bytes that are not all zero (0 stands for a zero page).</summary>
    public static ulong Hash(ReadOnlySpan<byte> bytes)
    {
        ulong a = 0x9E3779B97F4A7C15, b = 0xC2B2AE3D27D4EB4F, any = 0;
        var words = MemoryMarshal.Cast<byte, ulong>(bytes);
        for (var index = 0; index + 1 < words.Length; index += 2)
        {
            any |= words[index] | words[index + 1];
            a = System.Numerics.BitOperations.RotateLeft((a ^ words[index]) * 0x9FB21C651E98DF25, 29);
            b = System.Numerics.BitOperations.RotateLeft((b ^ words[index + 1]) * 0xD6E8FEB86659FD93, 31);
        }

        if (any == 0)
        {
            return 0;
        }

        var mixed = (a ^ System.Numerics.BitOperations.RotateLeft(b, 32)) * 0xBF58476D1CE4E5B9;
        mixed ^= mixed >> 31;
        return mixed == 0 ? 1 : mixed;
    }

    private static void ReadExactly(SafeFileHandle file, Span<byte> into, long at)
    {
        while (!into.IsEmpty)
        {
            var read = RandomAccess.Read(file, into, at);
            if (read == 0)
            {
                throw new InvalidDataException("The recording ends early.");
            }

            into = into[read..];
            at += read;
        }
    }
}

/// <summary>Which pages of this process's own mapping exist at all, so that a look at memory nobody ever touched does not create it.</summary>
public static unsafe class HostPages
{
    private const byte InCore = 0x1;
    private const byte PagedOut = 0x20;

    /// <summary>One answer per 16 KiB page. A page the system says nothing sure about counts as there.</summary>
    public static bool[] Present(byte* address, int bytes)
    {
        var hostPage = Environment.SystemPageSize;
        var answers = new byte[bytes / hostPage];
        var present = new bool[bytes / FramePages.PageBytes];
        fixed (byte* into = answers)
        {
            if (MinCore(address, (nuint)bytes, into) != 0)
            {
                Array.Fill(present, true);
                return present;
            }
        }

        for (var index = 0; index < answers.Length; index++)
        {
            present[index * hostPage / FramePages.PageBytes] |= (answers[index] & (InCore | PagedOut)) != 0;
        }

        return present;
    }

    public static bool IsPresent(byte* address) => Present(address, FramePages.PageBytes)[0];

    [DllImport("libSystem.dylib", EntryPoint = "mincore")]
    private static extern int MinCore(void* address, nuint length, byte* vector);
}

/// <summary>The system's LZ4 (libcompression).</summary>
public static unsafe class Lz4
{
    private const int Raw = 0x101;

    /// <summary>The compressed length, or 0 when it does not get smaller.</summary>
    public static int Encode(ReadOnlySpan<byte> source, Span<byte> into)
    {
        fixed (byte* from = source, to = into)
        {
            var length = (int)Encode(to, (nuint)Math.Min(into.Length, source.Length - 1), from, (nuint)source.Length, null, Raw);
            return length;
        }
    }

    public static int Decode(ReadOnlySpan<byte> source, Span<byte> into)
    {
        fixed (byte* from = source, to = into)
        {
            return (int)Decode(to, (nuint)into.Length, from, (nuint)source.Length, null, Raw);
        }
    }

    [DllImport("libcompression.dylib", EntryPoint = "compression_encode_buffer")]
    private static extern nuint Encode(byte* to, nuint toBytes, byte* from, nuint fromBytes, void* scratch, int algorithm);

    [DllImport("libcompression.dylib", EntryPoint = "compression_decode_buffer")]
    private static extern nuint Decode(byte* to, nuint toBytes, byte* from, nuint fromBytes, void* scratch, int algorithm);
}

/// <summary>Guest addresses that show a range of the backing object.</summary>
/// <param name="Protection">The host's: 2 reads and writes.</param>
public readonly record struct FrameView(ulong Address, ulong Size, ulong Offset, uint Protection)
{
    public ulong End => Address + Size;
}

/// <summary>Everything a replay needs before the first event (state.bin).</summary>
public sealed class FrameState
{
    public byte[] Start = [];
    public List<(uint Type, byte[] Payload)> Records = [];
    public List<byte[]> ResidencyRanges = [];
    public FrameView[] Views = [];
    public List<(ulong Address, ulong Size, uint Protection)> Spans = [];
    public byte[] DisplayTable = [];
    public byte[] Backend = [];
    // The guest's answers to the GPU process's questions, in order: opcode, question, answer.
    public List<(uint Opcode, byte[] Question, byte[] Answer)> Answers = [];

    public void Save(string path)
    {
        using var writer = new BinaryWriter(new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.Read, 1 << 20));
        WriteBytes(writer, Start);
        writer.Write(Records.Count);
        foreach (var (type, payload) in Records)
        {
            writer.Write(type);
            WriteBytes(writer, payload);
        }

        writer.Write(ResidencyRanges.Count);
        ResidencyRanges.ForEach(range => WriteBytes(writer, range));
        writer.Write(Views.Length);
        foreach (var view in Views)
        {
            writer.Write(view.Address);
            writer.Write(view.Size);
            writer.Write(view.Offset);
            writer.Write(view.Protection);
        }

        writer.Write(Spans.Count);
        foreach (var (address, size, protection) in Spans)
        {
            writer.Write(address);
            writer.Write(size);
            writer.Write(protection);
        }

        WriteBytes(writer, DisplayTable);
        WriteBytes(writer, Backend);
        writer.Write(Answers.Count);
        foreach (var (opcode, question, answer) in Answers)
        {
            writer.Write(opcode);
            WriteBytes(writer, question);
            WriteBytes(writer, answer);
        }
    }

    public static FrameState Load(string path)
    {
        using var reader = new BinaryReader(new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20));
        var state = new FrameState { Start = ReadBytes(reader) };
        for (var count = reader.ReadInt32(); count > 0; count--)
        {
            state.Records.Add((reader.ReadUInt32(), ReadBytes(reader)));
        }

        for (var count = reader.ReadInt32(); count > 0; count--)
        {
            state.ResidencyRanges.Add(ReadBytes(reader));
        }

        state.Views = new FrameView[reader.ReadInt32()];
        for (var index = 0; index < state.Views.Length; index++)
        {
            state.Views[index] = new FrameView(
                reader.ReadUInt64(), reader.ReadUInt64(), reader.ReadUInt64(), reader.ReadUInt32());
        }

        for (var count = reader.ReadInt32(); count > 0; count--)
        {
            state.Spans.Add((reader.ReadUInt64(), reader.ReadUInt64(), reader.ReadUInt32()));
        }

        state.DisplayTable = ReadBytes(reader);
        state.Backend = ReadBytes(reader);
        for (var count = reader.ReadInt32(); count > 0; count--)
        {
            state.Answers.Add((reader.ReadUInt32(), ReadBytes(reader), ReadBytes(reader)));
        }

        return state;
    }

    private static void WriteBytes(BinaryWriter writer, byte[] bytes)
    {
        writer.Write(bytes.Length);
        writer.Write(bytes);
    }

    private static byte[] ReadBytes(BinaryReader reader)
    {
        var length = reader.ReadInt32();
        var bytes = reader.ReadBytes(length);
        return bytes.Length == length ? bytes : throw new InvalidDataException("The recording's state ends early.");
    }
}
