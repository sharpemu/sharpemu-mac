// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Globalization;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>
/// Under a dump-triggered frame (<see cref="IRenderHost.TraceFrameActive"/>), what each dispatch can touch, one
/// <c>[FRAME-ACCESS]</c> line behind its <c>[FRAME-DISPATCH]</c> line: whether the guest marked it to run beside the ones
/// before it, its user data, the host-evaluated table words and every bound buffer, the stored ones with a <c>w</c>.
/// A descriptor often spans an arena many dispatches share, and the part each one stores to starts at an index the shader
/// reads from a record. SHARPEMU_TRACE_FRAME_RECORDS=&lt;hash&gt;[+&lt;hash&gt;...]:&lt;buffer&gt;:&lt;user data slot&gt;:&lt;stride&gt; (hash and stride hex,
/// several separated by commas) adds that record's words, from the buffer at user data[slot] * stride, so which of them
/// share stored bytes can be worked out from the log. Diagnostic only: the read may wait for the GPU.
/// </summary>
internal static class FrameAccessTrace
{
    internal readonly record struct RecordSource(HashSet<ulong> Hashes, int Buffer, int Slot, uint Stride);

    private const uint MaxRecordBytes = 4096;

    private static readonly RecordSource[] Records = ParseRecords(Environment.GetEnvironmentVariable("SHARPEMU_TRACE_FRAME_RECORDS"));

    internal static RecordSource[] ParseRecords(string? text)
    {
        var records = new List<RecordSource>();
        foreach (var entry in (text ?? string.Empty).Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var parts = entry.Split(':');
            var hashes = parts[0].Split('+').Select(static hash =>
                ulong.TryParse(hash, NumberStyles.HexNumber, CultureInfo.InvariantCulture, out var value) ? value : 0).Where(static hash => hash != 0).ToHashSet();
            if (parts.Length == 4 && hashes.Count != 0 &&
                int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out var buffer) &&
                int.TryParse(parts[2], NumberStyles.None, CultureInfo.InvariantCulture, out var slot) &&
                uint.TryParse(parts[3], NumberStyles.HexNumber, CultureInfo.InvariantCulture, out var stride) && stride is >= 4 and <= MaxRecordBytes)
            {
                records.Add(new RecordSource(hashes, buffer, slot, stride));
            }
            else
            {
                Console.Error.WriteLine($"[GPU][WARN] SHARPEMU_TRACE_FRAME_RECORDS entry ignored: {entry}");
            }
        }

        return [.. records];
    }

    public static void Dispatch(IRenderHost host, in ShaderStageResources stage, bool marked)
    {
        if (host.TraceFrameActive && stage.Program is { } program && stage.Resources is not null)
        {
            Console.Error.WriteLine(Describe(host, in stage, program, marked, Records));
        }
    }

    internal static string Describe(IRenderHost host, in ShaderStageResources stage, ShaderProgramInfo program, bool marked, RecordSource[] sources)
    {
        var resources = stage.Resources;
        var userData = resources.UserData ?? [];
        var buffers = new List<string>();
        for (var index = 0; index < resources.Buffers.Length; index++)
        {
            if (resources.Buffers[index] is { Length: >= 4 } words && BufferDescriptorWords.From(words) is { Address: not 0 } descriptor)
            {
                var written = index < program.Buffers.Length && program.Buffers[index].Written;
                buffers.Add($"{index}{(written ? "w" : string.Empty)}:0x{descriptor.Address:X}+0x{descriptor.Footprint() ?? 0:X}/{descriptor.Stride}");
            }
        }

        var text = $"[FRAME-ACCESS] hash=0x{program.Hash:X16} marked={(marked ? 1 : 0)} ud=[{Words(userData)}] " +
            $"table=[{Words(resources.FlattenedResourceTable)}] buffers=[{string.Join(' ', buffers)}]";
        foreach (var source in sources)
        {
            if (!source.Hashes.Contains(program.Hash) || source.Slot >= userData.Length || source.Buffer >= resources.Buffers.Length ||
                resources.Buffers[source.Buffer] is not { Length: >= 4 } table || BufferDescriptorWords.From(table) is not { Address: not 0 } descriptor)
            {
                continue;
            }

            var bytes = new byte[source.Stride & ~3u];
            var address = descriptor.Address + ((ulong)userData[source.Slot] * source.Stride);
            text += host.TryReadGuest(address, bytes)
                ? $" record=0x{address:X}:[{Words(Enumerable.Range(0, bytes.Length / 4).Select(word => BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(word * 4))))}]"
                : $" record=0x{address:X}:unreadable";
        }

        return text;
    }

    private static string Words(IEnumerable<uint>? words) =>
        string.Join(',', (words ?? []).Select(static word => word.ToString("X", CultureInfo.InvariantCulture)));
}
