// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

// Each structured loop charges the step cap against a counter of its own, zeroed each time
// the loop is entered (Gen5MslCodegenOptions.PerLoopStepCounters, as upstream's SPIR-V
// 378277e5d8): loops that together run past the cap complete, while one entry of one loop
// that runs past it still ends the invocation and reports it.
// SHARPEMU_SHADER_MAX_STEPS_PER_LOOP=0 shares one counter across the invocation again.
// These run at the default cap of 100000.
public sealed class Gen5MslLoopStepCounterTests(ITestOutputHelper output)
{
    private const uint Sentinel = 0xDEADBEEFu;
    private const uint Threads = 4;

    // 400 trips of an outer loop around 300 trips of an inner one: v1 counts 120000 inner
    // iterations, 119999 back edges in all, though no loop entry takes more than 399.
    private static readonly Gen5ComputeFixture NestedLoops = new(
        "nested-loops",
        [
            0xBE8003FF, 400,        // s_mov_b32 s0, 400
            0x7E020280,             // v_mov_b32 v1, 0
            0xBE8103FF, 300,        // outer: s_mov_b32 s1, 300
            0x4A020281,             // inner: v_add_nc_u32 v1, 1, v1
            0x81818101,             // s_sub_i32 s1, s1, 1
            0xBF078001,             // s_cmp_lg_u32 s1, 0
            0xBF85FFFC,             // s_cbranch_scc1 inner
            0x81808100,             // s_sub_i32 s0, s0, 1
            0xBF078000,             // s_cmp_lg_u32 s0, 0
            0xBF85FFF7,             // s_cbranch_scc1 outer
            0xE0700000, 0x80020100, // buffer_store_dword v1, off, s[8:11], 0
            0xBF810000,             // s_endpgm
        ],
        StoreScalarResourceBase: 8,
        StoreBackingBytes: 16);

    // Two loops of 60000 trips one after the other: 119998 back edges, v1 = 120000.
    private static readonly Gen5ComputeFixture ConsecutiveLoops = new(
        "consecutive-loops",
        [
            0xBE8003FF, 60000,      // s_mov_b32 s0, 60000
            0x7E020280,             // v_mov_b32 v1, 0
            0x4A020281,             // first: v_add_nc_u32 v1, 1, v1
            0x81808100,             // s_sub_i32 s0, s0, 1
            0xBF078000,             // s_cmp_lg_u32 s0, 0
            0xBF85FFFC,             // s_cbranch_scc1 first
            0xBE8003FF, 60000,      // s_mov_b32 s0, 60000
            0x4A020281,             // second: v_add_nc_u32 v1, 1, v1
            0x81808100,             // s_sub_i32 s0, s0, 1
            0xBF078000,             // s_cmp_lg_u32 s0, 0
            0xBF85FFFC,             // s_cbranch_scc1 second
            0xE0700000, 0x80020100, // buffer_store_dword v1, off, s[8:11], 0
            0xBF810000,             // s_endpgm
        ],
        StoreScalarResourceBase: 8,
        StoreBackingBytes: 16);

    // One loop of 150000 trips: past the cap on its own.
    private static readonly Gen5ComputeFixture LongLoop = new(
        "long-loop",
        [
            0xBE8003FF, 150000,     // s_mov_b32 s0, 150000
            0x7E020280,             // v_mov_b32 v1, 0
            0x4A020281,             // loop: v_add_nc_u32 v1, 1, v1
            0x81808100,             // s_sub_i32 s0, s0, 1
            0xBF078000,             // s_cmp_lg_u32 s0, 0
            0xBF85FFFC,             // s_cbranch_scc1 loop
            0xE0700000, 0x80020100, // buffer_store_dword v1, off, s[8:11], 0
            0xBF810000,             // s_endpgm
        ],
        StoreScalarResourceBase: 8,
        StoreBackingBytes: 16);

    private static readonly Gen5MslCodegenOptions SharedCounter = new() { PerLoopStepCounters = false };

    [Fact]
    public void EachLoopDeclaresItsOwnCounterInTheScopeThatEntersIt()
    {
        var source = Compile(NestedLoops, options: null).Source;

        Assert.DoesNotContain("uint steps", source, StringComparison.Ordinal);
        var counters = System.Text.RegularExpressions.Regex.Matches(source, @"uint (sharpemu_loop_steps_\d+) = 0u;");
        Assert.Equal(2, counters.Count);
        foreach (System.Text.RegularExpressions.Match counter in counters)
        {
            var name = counter.Groups[1].Value;
            // Declared just before its loop, so every entry starts it from zero.
            Assert.Matches($@"uint {name} = 0u;\s*while \(true\)", source);
            // The cap of this loop alone: another invocation that was capped ends no healthy loop (SHARPEMU_SHADER_STEP_CAP_SHARED).
            Assert.Contains($"if (++{name} >= 100000u)", source, StringComparison.Ordinal);
        }
    }

    [Fact]
    public void TheSwitchRestoresTheSharedCounter()
    {
        var source = Compile(NestedLoops, SharedCounter).Source;

        Assert.Contains("uint steps = 0u;", source, StringComparison.Ordinal);
        Assert.DoesNotContain("sharpemu_loop_steps_", source, StringComparison.Ordinal);
        Assert.NotEqual(Compile(NestedLoops, options: null).Source, source);
    }

    [Fact]
    public void NestedLoopsPastTheCapInAllComplete()
    {
        if (SkipWithoutMetalDevice()) return;

        var (result, hits) = Execute(NestedLoops, options: null);
        Assert.Equal(0u, hits);
        Assert.Equal(120000u, ReadDword(result, 0));
    }

    [Fact]
    public void ConsecutiveLoopsEachUnderTheCapBothComplete()
    {
        if (SkipWithoutMetalDevice()) return;

        var (result, hits) = Execute(ConsecutiveLoops, options: null);
        Assert.Equal(0u, hits);
        Assert.Equal(120000u, ReadDword(result, 0));
    }

    [Fact]
    public void ASingleLoopPastTheCapStillEndsAndReports()
    {
        if (SkipWithoutMetalDevice()) return;

        var (result, hits) = Execute(LongLoop, options: null);
        Assert.Equal(Threads, hits);
        // The invocation ended inside the loop, before its store.
        Assert.Equal(Sentinel, ReadDword(result, 0));
    }

    [Fact]
    public void WithTheSwitchLoopsShareOneBudgetAgain()
    {
        if (SkipWithoutMetalDevice()) return;

        foreach (var fixture in new[] { NestedLoops, ConsecutiveLoops })
        {
            var (result, hits) = Execute(fixture, SharedCounter);
            Assert.Equal(Threads, hits);
            Assert.Equal(Sentinel, ReadDword(result, 0));
        }
    }

    private static Gen5MslShader Compile(Gen5ComputeFixture fixture, Gen5MslCodegenOptions? options)
    {
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, localSizeX: Threads);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), $"[{fixture.Name}] {error}");
        Assert.DoesNotContain("switch (pc)", shader.Source, StringComparison.Ordinal);
        return shader;
    }

    private static (byte[] Result, uint Hits) Execute(Gen5ComputeFixture fixture, Gen5MslCodegenOptions? options)
    {
        var shader = Compile(fixture, options);
        Assert.True(
            MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError),
            $"[{fixture.Name}] {compileError}");
        var buffer = new byte[fixture.StoreBackingBytes];
        BinaryPrimitives.WriteUInt32LittleEndian(buffer, Sentinel);
        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(
                library,
                shader.EntryPoint,
                buffer,
                new byte[Resources.PushData.ByteSize],
                shader.ArgumentLayout!,
                Threads,
                out var result,
                out var hits,
                out var runError),
            $"[{fixture.Name}] {runError}");
        return (result, hits);
    }

    private static uint ReadDword(byte[] buffer, int offset) =>
        BinaryPrimitives.ReadUInt32LittleEndian(buffer.AsSpan(offset));

    private bool SkipWithoutMetalDevice()
    {
        if (MetalNative.IsAvailable) return false;
        Assert.False(
            OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            "The required gate cannot run the loop step counter tests without a Metal device.");
        output.WriteLine("No Metal device on this host; the loop step counter tests skipped.");
        return true;
    }
}
