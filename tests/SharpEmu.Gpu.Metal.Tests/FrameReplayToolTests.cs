// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Diagnostics;
using System.IO.Compression;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// Frames of a guest the tool itself plays, recorded by the recorder of the game process and replayed by another process: the same
/// memory and the same picture (docs/macos/frame-replay.md). Both processes run the real backend on the device.
/// </summary>
public sealed class FrameReplayToolTests(ITestOutputHelper output)
{
    private const string Name = "SharpEmu.FrameReplay";

    [Fact]
    public void ARecordedGuestReplaysToTheSameMemoryAndPicture()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Runs on the device only behind the exclusive device gate (SHARPEMU_TEST_REQUIRE_DEVICE=1).");
            return;
        }

        var folder = Directory.CreateTempSubdirectory("sharpemu-frame-replay-").FullName;
        try
        {
            var recorded = Run(folder, "--record-synthetic", Path.Combine(folder, "frames"));
            var said = recorded.Split('\n').Single(static line => line.Contains("[SYNTHETIC] recorded", StringComparison.Ordinal));
            var values = said.Split(' ').Where(static word => word.Contains('=')).Select(static word => word.Split('=')).ToDictionary(static word => word[0], static word => word[1]);
            var recording = Path.GetDirectoryName(Directory.GetFiles(Path.Combine(folder, "frames"), "header.json", SearchOption.AllDirectories).Single())!;
            var header = File.ReadAllText(Path.Combine(recording, "header.json"));
            Assert.Contains("\"UnexplainedPages\": 0", header);
            Assert.Contains("\"Frames\": 5", header);

            var replayed = Run(folder, recording, "--loops", "3", "--warm-up", "1", "--hash", "--pictures", folder, "--dump", $"{values["base"]}:{values["bytes"]}");
            Assert.Contains("RESULT passes=2", replayed);
            Assert.Contains("unknown_answers=0", replayed);
            var expected = File.ReadAllBytes(Path.Combine(folder, "frames", "expected.bin"));
            foreach (var pass in new[] { "first", "last" })
            {
                AssertSame(expected, File.ReadAllBytes(Directory.GetFiles(folder, $"replay-{pass}-*.bin").Single()), pass);
                var grey = int.Parse(values["grey"], System.Globalization.CultureInfo.InvariantCulture);
                var (red, green, blue) = MiddleOf(Path.Combine(folder, $"replay-{pass}.png"));
                Assert.All(new[] { red, green, blue }, channel => Assert.InRange(channel, grey - 3, grey + 3));
            }

            // One process, two values of a live switch: whole groups A B B A behind a warm-up that met both.
            var switched = Run(folder, recording, "--loops", "10", "--warm-up", "1", "--switch", "SHARPEMU_METAL_V2_FIXED_STORE_RECORDS=1,0");
            Assert.Contains("RESULT passes=8", switched);
            Assert.Contains("SWITCH SHARPEMU_METAL_V2_FIXED_STORE_RECORDS worker_minstr: 1 ", switched);
            Assert.Contains("2 groups)", switched);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private string Run(string folder, params string[] arguments)
    {
        var start = new ProcessStartInfo(Environment.ProcessPath is { } host && Path.GetFileNameWithoutExtension(host) == "dotnet" ? host : "dotnet",
            [Path.Combine(AppContext.BaseDirectory, Name + ".dll"), .. arguments]) { RedirectStandardError = true };
        start.Environment["SHARPEMU_DATA_ROOT"] = folder;
        start.Environment["SHARPEMU_LOG_DIR"] = folder;
        start.Environment["SHARPEMU_WINDOW_BACKGROUND"] = "1";
        start.Environment["SHARPEMU_SHADER_PREWARM"] = "0";
        using var process = Process.Start(start)!;
        var said = process.StandardError.ReadToEndAsync();
        Assert.True(process.WaitForExit(90_000), $"{arguments[0]} does not end");
        output.WriteLine(string.Join('\n', said.Result.Split('\n').Where(static line => line.StartsWith("[FRAME-", StringComparison.Ordinal))));
        Assert.True(process.ExitCode == 0, said.Result);
        return said.Result;
    }

    private static void AssertSame(byte[] expected, byte[] got, string pass)
    {
        Assert.Equal(expected.Length, got.Length);
        Assert.True(expected.AsSpan().ContainsAnyExcept((byte)0));
        var wrong = Enumerable.Range(0, expected.Length / 4).Where(word => !expected.AsSpan(word * 4, 4).SequenceEqual(got.AsSpan(word * 4, 4))).Take(12)
            .Select(word => $"+0x{word * 4:X}: 0x{BitConverter.ToUInt32(expected, word * 4):X8} recorded, 0x{BitConverter.ToUInt32(got, word * 4):X8} in the {pass} pass");
        Assert.Empty(wrong);
    }

    // Of a picture the replay wrote: 8 bits, RGB, no filters.
    private static (int R, int G, int B) MiddleOf(string path)
    {
        var bytes = File.ReadAllBytes(path);
        int Word(int at) => BinaryPrimitives.ReadInt32BigEndian(bytes.AsSpan(at));
        var (width, height) = (Word(16), Word(20));
        using var zlib = new ZLibStream(new MemoryStream(bytes, 41, Word(33)), CompressionMode.Decompress);
        var pixels = new byte[height * (1 + (width * 3))];
        zlib.ReadExactly(pixels);
        var middle = (height / 2 * (1 + (width * 3))) + 1 + (width / 2 * 3);
        return (pixels[middle], pixels[middle + 1], pixels[middle + 2]);
    }
}
