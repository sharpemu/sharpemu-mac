// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// The entry EXEC of a group a dispatch by thread count ends inside: the hardware launches only the threads inside the
/// dispatch, so EXEC holds those lanes and nothing else (upstream EmulatedWave64Lowering.StartWithRunningLanes stores
/// the running lanes' ballot as s[126:127]). The program never writes EXEC, so this is about the launch alone.
/// </summary>
public sealed class Gen5MslPartialDispatchExecTests(ITestOutputHelper output)
{
    // Every launched lane stores the population count of the entry EXEC at its lane slot.
    private static readonly Gen5ComputeFixture CountExec = new(
        "partial-dispatch-exec-count",
        [
            0xBE80107E,             // s_bcnt1_i32_b64 s0, exec
            0x7E060200,             // v_mov_b32 v3, s0
            0x340C0082,             // v_lshlrev_b32 v6, 2, v0
            0xE0701000, 0x80020306, // buffer_store_dword v3, v6, s[8:11], 0 offen
            0xBF810000,             // s_endpgm
        ],
        StoreScalarResourceBase: 8,
        StoreBackingBytes: 256);

    private static Gen5MslShader Compile(uint wave, uint threads, uint limit)
    {
        var request = Gen5ComputeFixtures.CreateComputeRequest(
            CountExec, waveLaneCount: wave, localSizeX: threads, threadCountX: limit);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        return shader;
    }

    [Theory]
    [InlineData(64u, 64u, 40u)]
    [InlineData(64u, 64u, 1u)]
    [InlineData(64u, 64u, 33u)]
    [InlineData(64u, 32u, 20u)]
    [InlineData(32u, 32u, 20u)]
    public void TheEntryExecOfAPartialGroupHoldsOnlyTheLaunchedLanes(uint wave, uint threads, uint limit)
    {
        if (SkipWithoutMetalDevice("the execution test")) return;

        var shader = Compile(wave, threads, limit);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), $"{compileError}\n{shader.Source}");
        var backing = new byte[256];
        Array.Fill(backing, (byte)0xAA);
        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(
                library,
                shader.EntryPoint,
                backing,
                new byte[Resources.PushData.ByteSize],
                shader.ArgumentLayout ?? throw new InvalidOperationException("no argument layout"),
                shader.ThreadgroupSizeX * shader.ThreadgroupSizeY * shader.ThreadgroupSizeZ,
                out var result,
                out var runError),
            runError);

        for (var lane = 0u; lane < 64; lane++)
        {
            var expected = lane < limit ? limit : 0xAAAAAAAAu;
            Assert.True(
                expected == BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan((int)lane * 4)),
                $"lane {lane}: want 0x{expected:X8}, got 0x{BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan((int)lane * 4)):X8}");
        }
    }

    private bool SkipWithoutMetalDevice(string activity)
    {
        if (MetalNative.IsAvailable) return false;
        Assert.False(
            OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            $"The required gate cannot run {activity} without a Metal device.");
        output.WriteLine($"No Metal device on this host; {activity} skipped.");
        return true;
    }
}
