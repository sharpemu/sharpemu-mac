// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

// SHARPEMU_METAL_V2_RECORD_TABLE_DUMP_DIR=<dir> (diagnostic): the first time a program's device-address stores are left
// unbounded, every buffer of at least 1 MiB its stage binds is written to <dir>/record-table-<hash>-<n>-<base>.bin (the
// guest bytes as they are now), once per program. One title's record tables (196608 16-byte V# records) are what
// leave three compute programs' stores unbounded; their contents say how much memory those stores can reach.
internal sealed partial class MetalRenderHost
{
    private static readonly string? RecordTableDumpDirectory =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_RECORD_TABLE_DUMP_DIR");

    private readonly HashSet<ulong> _recordTablesDumped = new();

    private void DumpLargeStageBuffers(MetalStageBindings stage, SharpEmu.ShaderCompiler.Resources.ResourceSnapshot snapshot)
    {
        if (RecordTableDumpDirectory is not { Length: > 0 } directory || !_recordTablesDumped.Add(stage.Program.Hash))
        {
            return;
        }

        try
        {
            Directory.CreateDirectory(directory);
            for (var index = 0; index < snapshot.Buffers.Length; index++)
            {
                var words = snapshot.Buffers[index];
                if (words.Length < 3)
                {
                    continue;
                }

                var address = words[0] | ((ulong)(words[1] & 0xFFFF) << 32);
                var stride = (words[1] >> 16) & 0x3FFF;
                var size = stride == 0 ? (ulong)words[2] : (ulong)stride * words[2];
                if (address == 0 || size < (1UL << 20) || size > (256UL << 20))
                {
                    continue;
                }

                var bytes = new byte[size];
                var read = _memory.TryRead(address, bytes);
                var path = Path.Combine(directory, $"record-table-{stage.Program.Hash:X16}-{index}-{address:X}.bin");
                File.WriteAllBytes(path, bytes);
                Console.Error.WriteLine(
                    $"[METAL-V2][RECORD-TABLE] hash=0x{stage.Program.Hash:X16} buffer={index} base=0x{address:X} stride={stride} " +
                    $"records={words[2]} bytes=0x{size:X} read={read} -> {path}");
            }
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[METAL-V2][RECORD-TABLE] dump failed: {error.Message}");
        }
    }
}
