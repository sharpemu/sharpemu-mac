// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using System.Text.Json;
using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Tests.Shared;

/// <summary>A frame trace file read back: what the writer promises to scripts/macos/frametrace.py.</summary>
internal sealed class FrameTraceFile
{
    public required JsonElement Header { get; init; }

    public required List<(int Id, string Name, FrameTraceRecord[] Records)> Threads { get; init; }

    public IEnumerable<FrameTraceRecord> Records => Threads.SelectMany(static thread => thread.Records);

    public string Text(ulong number) => number == 0 ? string.Empty : Header.GetProperty("strings")[(int)number - 1].GetString()!;

    public IEnumerable<FrameTraceRecord> Of(FrameTraceKind kind) => Records.Where(record => record.Kind == kind);

    public IEnumerable<FrameTraceRecord> Of(FrameTraceWait reason) =>
        Of(FrameTraceKind.Wait).Where(record => record.Sub == (byte)reason);

    public static FrameTraceFile Read(string path)
    {
        var bytes = File.ReadAllBytes(path);
        if (!bytes.AsSpan(0, 8).SequenceEqual("SEFRTRC1"u8))
        {
            throw new InvalidDataException($"{path} does not begin as a frame trace.");
        }

        var length = BitConverter.ToInt32(bytes, 8);
        var header = JsonDocument.Parse(bytes.AsMemory(12, length)).RootElement;
        var rest = bytes.AsSpan(12 + length);
        var threads = new List<(int, string, FrameTraceRecord[])>();
        foreach (var thread in header.GetProperty("threads").EnumerateArray())
        {
            var size = thread.GetProperty("records").GetInt32() * header.GetProperty("record_bytes").GetInt32();
            threads.Add((thread.GetProperty("id").GetInt32(), thread.GetProperty("name").GetString()!,
                MemoryMarshal.Cast<byte, FrameTraceRecord>(rest[..size]).ToArray()));
            rest = rest[size..];
        }

        return rest.IsEmpty ? new FrameTraceFile { Header = header, Threads = threads }
            : throw new InvalidDataException($"{path} has {rest.Length} bytes its header does not tell of.");
    }
}
