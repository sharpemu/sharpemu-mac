// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// SHARPEMU_METAL_V2_DUMP_WRITERS=1 (diagnostic): remembers the guest ranges the last WriteProvenanceSlots dispatches and
// draws bound for writing (storage buffers and evaluated device-address ranges) and the command processor's fills, copies and
// data writes, with the program (or the fill value / copy source) and submission. When a
// storage buffer of some dispatch starts in unmapped memory and binds as null, the stage's small buffers (where a program
// keeps the pointers it builds its other buffers from) are looked up in that history: who wrote the bytes that produced
// the bad pointer. One title's BVH build 0x3E5BD01488E36C0B finds a bounding box over its "PSR_BVHL" header's
// node offset; its node buffer starts at the header, so a node 0 write lands there.
internal sealed partial class MetalRenderHost
{
    private const int WriteProvenanceSlots = 1 << 17;
    private const ulong WriteProvenanceSmallBytes = 64UL << 10;
    private const int MaxWriterReports = 6;

    private static readonly bool WriteProvenanceEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DUMP_WRITERS") == "1";

    private readonly (ulong Start, ulong End, ulong Hash, ulong Serial, byte Kind)[] _writeProvenance =
        WriteProvenanceEnabled ? new (ulong, ulong, ulong, ulong, byte)[WriteProvenanceSlots] : [];

    private long _writeProvenanceCount;
    private int _writerReports;

    private void NoteWriteProvenance(ulong address, ulong size, ulong hash, byte kind)
    {
        if (!WriteProvenanceEnabled || size == 0)
        {
            return;
        }

        _writeProvenance[(int)(_writeProvenanceCount++ & (WriteProvenanceSlots - 1))] =
            (address, address + size, hash, SubmissionSerial, kind);
    }

    // The newest writes over each small buffer the stage binds, for a dispatch one of whose buffers came out unmapped.
    private void ReportWritersOfSmallBuffers(MetalStageBindings stage, ResourceSnapshot snapshot, int badIndex, ulong badAddress)
    {
        if (!WriteProvenanceEnabled || _writerReports >= MaxWriterReports)
        {
            return;
        }

        _writerReports++;
        var lines = new List<string>
        {
            $"[METAL-V2][WRITERS] hash=0x{stage.Program.Hash:X16} buffer {badIndex} at 0x{badAddress:X} is unmapped; serial={SubmissionSerial} " +
            $"history={Math.Min(_writeProvenanceCount, WriteProvenanceSlots)} writes",
        };
        for (var index = 0; index < snapshot.Buffers.Length; index++)
        {
            var words = snapshot.Buffers[index];
            if (index == badIndex || words.Length < 4)
            {
                continue;
            }

            var start = (words[0] | ((ulong)(words[1] & 0xFFFF) << 32)) & 0x0000_FFFF_FFFF_FFFFul;
            var stride = (words[1] >> 16) & 0x3FFFu;
            var size = stride == 0 ? (ulong)words[2] : (ulong)stride * words[2];
            if (start == 0 || size == 0 || size > WriteProvenanceSmallBytes)
            {
                continue;
            }

            var found = 0;
            var newest = _writeProvenanceCount - 1;
            var oldest = Math.Max(0, _writeProvenanceCount - WriteProvenanceSlots);
            for (var at = newest; at >= oldest && found < 8; at--)
            {
                var entry = _writeProvenance[(int)(at & (WriteProvenanceSlots - 1))];
                if (entry.Start < start + size && start < entry.End)
                {
                    found++;
                    var what = entry.Kind switch
                    {
                        0 => $"program 0x{entry.Hash:X16} storage",
                        1 => $"program 0x{entry.Hash:X16} device-address",
                        2 => $"CP fill value=0x{entry.Hash:X8}",
                        3 => $"CP copy from 0x{entry.Hash:X}",
                        _ => "CP write",
                    };
                    lines.Add($"  buffer {index} 0x{start:X}+0x{size:X} written by {what} 0x{entry.Start:X}+0x{entry.End - entry.Start:X} " +
                        $"serial={entry.Serial} ({newest - at} writes ago)");
                }
            }

            if (found == 0)
            {
                lines.Add($"  buffer {index} 0x{start:X}+0x{size:X}: no GPU write in the history");
            }
        }

        Console.Error.WriteLine(string.Join('\n', lines));
    }
}
