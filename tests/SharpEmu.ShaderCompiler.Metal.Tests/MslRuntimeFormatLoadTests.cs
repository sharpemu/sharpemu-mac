// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

public sealed partial class MslRuntimeFormatLoadTests(ITestOutputHelper output)
{
    private const int BufferBytes = 128;

    // Independent read and write descriptors, as for a vertex stream and an output buffer.
    // s0 is the byte offset, supplied at execution rather than translation time.
    private static Gen5ComputeFixture Fixture(uint components, bool glc = false) => new(
        "runtime-format-load",
        [
            0x7E020200, // v_mov_b32 v1, s0
            0xE0001000 | ((components - 1) << 18) | (glc ? 1u << 14 : 0), 0x80020401,
            0xE0700000, 0x80030400,
            0xE0700004, 0x80030500,
            0xE0700008, 0x80030600,
            0xE070000C, 0x80030700,
            0xBF810000,
        ], 12, BufferBytes);

    private static (Gen5MslShader Shader, BindingLayout Layout) Compile(
        Gen5ComputeFixture fixture, bool fast, uint threads = 1) =>
        Compile(fixture, new Gen5MslCodegenOptions(RuntimeDwordFormatLoads: fast, ForceRegisterInitialization: true), threads);

    private static (Gen5MslShader Shader, BindingLayout Layout) Compile(
        Gen5ComputeFixture fixture, Gen5MslCodegenOptions options, uint threads = 1, bool portable = true)
    {
        var program = Gen5ComputeFixtures.DecodeOrThrow(fixture);
        var plan = ShaderResourcePlan.Extract(program, ShaderStage.Compute, 0x1234, 0, 16);
        var resources = ResourceMaterializer.ApplyTo(plan, ResourceSpecialization.Default(plan.Info));
        var layout = BindingLayout.Allocate(resources.Info,
            BindingLayout.CollectUserDataRegisters(program, 0, 16),
            false, false, false, portableBuffers: portable);
        var request = new ShaderCompileRequest(plan, resources, layout)
        {
            LocalSizeX = threads,
            ComputeSystemRegisters = new Gen5ComputeSystemRegisters(16, null, null, null),
        };
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
        return (shader, layout);
    }

    private static byte[] Push(BindingLayout layout, uint word3, uint offset)
    {
        var push = new byte[PushData.ByteSize];
        for (var i = 0; i < layout.UserDataRegisters.Count; i++)
        {
            if (layout.UserDataRegisters[i] == 0)
                BinaryPrimitives.WriteUInt32LittleEndian(push.AsSpan(i * 4), offset);
        }
        for (uint i = 0; i < layout.MemoryOffsetCount; i++)
            BinaryPrimitives.WriteUInt32LittleEndian(push.AsSpan((int)(layout.FirstBufferWordDword() + i * 2 + 1) * 4), word3);
        return push;
    }

    // Executions per command buffer. Every case is still its own dispatch with its own buffers.
    private const int CasesPerBatch = 1024;

    // Each case run through both kernels, in batches (MetalNative.TryExecuteEachWithArgumentBuffer):
    // the case, the first kernel's result, the second's.
    private static IEnumerable<(T Case, byte[] Expected, byte[] Actual)> ExecuteBoth<T>(
        T[] cases, Func<T, byte[]> push, byte[] data,
        (nint Library, Gen5MslShader Shader) first, (nint Library, Gen5MslShader Shader) second)
    {
        for (var start = 0; start < cases.Length; start += CasesPerBatch)
        {
            var batch = cases.AsSpan(start, Math.Min(CasesPerBatch, cases.Length - start)).ToArray();
            var pushes = batch.Select(push).ToArray();
            Assert.True(MetalNative.TryExecuteEachWithArgumentBuffer(first.Library, first.Shader.EntryPoint, data, pushes,
                first.Shader.ArgumentLayout!, 1, out var expected, out var firstError), firstError);
            Assert.True(MetalNative.TryExecuteEachWithArgumentBuffer(second.Library, second.Shader.EntryPoint, data, pushes,
                second.Shader.ArgumentLayout!, 1, out var actual, out var secondError), secondError);
            for (var index = 0; index < batch.Length; index++)
                yield return (batch[index], expected[index], actual[index]);
        }
    }

    // A batch is that many single executions: each dispatch reads its own push data and writes its own
    // copy of the data buffer, whatever ran before it in the command buffer.
    [Fact]
    public void EachExecutionOfABatchIsItsOwnSingleExecution()
    {
        var (shader, layout) = Compile(Fixture(4), false);
        if (!RequireDevice()) return;
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), compileError);
        var data = Enumerable.Range(0, BufferBytes).Select(i => (byte)(i * 37 + 11)).ToArray();
        var pushes = (from format in new uint[] { 20, 63, 74, 77, 14 }
                      from offset in new uint[] { 0, 33, 113, 124, 200 }
                      select Push(layout, (format << 12) | 0xFAC, offset)).ToArray();
        Assert.True(MetalNative.TryExecuteEachWithArgumentBuffer(library, shader.EntryPoint, data, pushes,
            shader.ArgumentLayout!, 1, out var batched, out var batchError), batchError);
        Assert.Equal(pushes.Length, batched.Length);
        for (var index = 0; index < pushes.Length; index++)
        {
            Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, data, pushes[index],
                shader.ArgumentLayout!, 1, out var single, out var singleError), singleError);
            Assert.True(single.AsSpan().SequenceEqual(batched[index]), $"execution {index}");
        }

        // The cases write different results, so a batch that gave every dispatch one push could not pass.
        Assert.True(batched.Select(Convert.ToHexString).Distinct().Count() > pushes.Length / 2);
    }

    private bool RequireDevice()
    {
        if (MetalNative.IsAvailable) return true;
        Assert.False(Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            "A Metal device is required for runtime-format validation.");
        output.WriteLine("No Metal device; runtime-format execution skipped.");
        return false;
    }

    // SHARPEMU_METAL_V2_PORTABLE_BUFFERS=0: the specialization still leaves a compute load's format out
    // (BufferResource.FormatSlot), so the program reads word 3 from the slot the layout gives it and loads the same.
    [Theory]
    [InlineData(1u)]
    [InlineData(4u)]
    public void WithoutPortableWordsTheFormatIsReadFromItsSlot(uint components)
    {
        var options = new Gen5MslCodegenOptions(ForceRegisterInitialization: true);
        var (portable, portableLayout) = Compile(Fixture(components), options);
        var (slotted, slottedLayout) = Compile(Fixture(components), options, portable: false);
        Assert.Equal(0u, portableLayout.BufferFormatCount);
        Assert.Equal((0u, 1u), (slottedLayout.BufferWordCount, slottedLayout.BufferFormatCount));
        if (!RequireDevice()) return;
        Assert.True(MetalNative.TryCompileLibrary(portable.Source, out var portableLibrary, out var error), error);
        Assert.True(MetalNative.TryCompileLibrary(slotted.Source, out var slottedLibrary, out error), error);
        var data = Enumerable.Range(0, BufferBytes).Select(i => (byte)(i * 37 + 11)).ToArray();
        uint[] words = [.. from format in Enumerable.Range(0, 128)
                           from swizzle in new uint[] { 0xFAC, 0x977, 0x204 }
                           select ((uint)format << 12) | swizzle];
        var results = Execute(portableLibrary, portable, word => Push(portableLayout, word, 32));
        Assert.Equal(results, Execute(slottedLibrary, slotted, word =>
        {
            var push = Push(slottedLayout, 0, 32);
            BinaryPrimitives.WriteUInt32LittleEndian(push.AsSpan((int)slottedLayout.BufferFormatsDword * 4), word);
            return push;
        }));
        Assert.True(results.Distinct().Count() > 8, "the formats must load differently");

        string[] Execute(nint library, Gen5MslShader shader, Func<uint, byte[]> push)
        {
            Assert.True(MetalNative.TryExecuteEachWithArgumentBuffer(library, shader.EntryPoint, data, words.Select(push).ToArray(),
                shader.ArgumentLayout!, 1, out var actual, out var failure), failure);
            return [.. actual.Select(Convert.ToHexString)];
        }
    }

    [Theory]
    [InlineData(1u, false)]
    [InlineData(2u, false)]
    [InlineData(3u, false)]
    [InlineData(4u, false)]
    [InlineData(4u, true)]
    public void ChangingDescriptorsAndBoundsMatchTheGeneralDecoder(uint components, bool glc)
    {
        var (fast, layout) = Compile(Fixture(components, glc), true);
        var (slow, _) = Compile(Fixture(components, glc), false);
        Assert.Contains($"sharpemu_load_words{(glc ? "_coherent" : "")}<{components}>", fast.Source);
        Assert.NotEqual(fast.Source, slow.Source);
        if (!RequireDevice()) return;
        Assert.True(MetalNative.TryCompileLibrary(fast.Source, out var fastLibrary, out var fastError), fastError);
        Assert.True(MetalNative.TryCompileLibrary(slow.Source, out var slowLibrary, out var slowError), slowError);
        // Same two compiled libraries, changing the descriptor each time. All 128
        // unified-format codes and nonidentity/constant selectors exercise fallback.
        var cases = Enumerable.Range(0, 128).Select(format => ((uint)format, 0xFACu, 32u))
            .Concat(from format in new uint[] { 20, 21, 22, 62, 63, 64, 72, 73, 74, 75, 76, 77 }
                    from swizzle in new uint[] { 0xFAC, 0x977, 0x204, 0xFFF }
                    from offset in new uint[] { 33, 112, 113, 124 }
                    select (format, swizzle, offset));
        var data = Enumerable.Range(0, BufferBytes).Select(i => (byte)(i * 37 + 11)).ToArray();
        foreach (var ((format, swizzle, offset), expected, actual) in ExecuteBoth(cases.ToArray(),
                     c => Push(layout, (c.Item1 << 12) | c.Item2, c.Item3), data, (slowLibrary, slow), (fastLibrary, fast)))
        {
            Assert.True(expected.AsSpan().SequenceEqual(actual),
                $"components={components} glc={glc} format={format} swizzle=0x{swizzle:X} offset={offset}");
            // Independent reference for all optimized formats, including missing components.
            var present = format switch { >= 20 and <= 22 => 1u, >= 62 and <= 64 => 2u,
                >= 72 and <= 74 => 3u, >= 75 and <= 77 => 4u, _ => 0u };
            if (present != 0 && swizzle == 0xFAC)
            {
                var valid = offset <= BufferBytes - Math.Min(components, present) * 4;
                var one = format is 22 or 64 or 74 or 77 ? 0x3F800000u : 1u;
                for (var c = 0; c < components; c++)
                    Assert.Equal(!valid ? 0u : c >= present ? (c == 3 ? one : 0u) :
                            BinaryPrimitives.ReadUInt32LittleEndian(data.AsSpan((int)offset + c * 4)),
                        BinaryPrimitives.ReadUInt32LittleEndian(actual.AsSpan(c * 4)));
            }
        }
    }

    [Theory]
    [InlineData(1u)]
    [InlineData(2u)]
    [InlineData(3u)]
    [InlineData(4u)]
    public void TheCalledDecoderMatchesTheInlineOne(uint components)
    {
        // Without the whole-dword fast path every load takes the general decoder: inline below
        // the threshold, sharpemu_format_load_decoded at or above it.
        Gen5MslCodegenOptions Options(int threshold) =>
            new(RuntimeDwordFormatLoads: false, ForceRegisterInitialization: true)
            {
                DecodedFormatLoadThreshold = threshold,
                FormatFetch = false,
            };
        var (inline, layout) = Compile(Fixture(components), Options(0));
        var (called, _) = Compile(Fixture(components), Options(1));
        Assert.DoesNotContain("sharpemu_format_load_decoded", inline.Source);
        Assert.Contains($"sharpemu_format_load_decoded(b", called.Source);
        if (!RequireDevice()) return;
        Assert.True(MetalNative.TryCompileLibrary(inline.Source, out var inlineLibrary, out var inlineError), inlineError);
        Assert.True(MetalNative.TryCompileLibrary(called.Source, out var calledLibrary, out var calledError), calledError);
        // Every unified format with the identity, reversed, constant and repeated selectors,
        // at aligned, unaligned and end-straddling offsets.
        var cases = from format in Enumerable.Range(0, 128).Select(format => (uint)format)
                    from swizzle in new uint[] { 0xFAC, 0x977, 0x204, 0xFFF, 0x0D1 }
                    from offset in new uint[] { 0, 33, 113, 122, 124, 127 }
                    select (format, swizzle, offset);
        var data = Enumerable.Range(0, BufferBytes).Select(i => (byte)(i * 37 + 11)).ToArray();
        foreach (var ((format, swizzle, offset), expected, actual) in ExecuteBoth(cases.ToArray(),
                     c => Push(layout, (c.format << 12) | c.swizzle, c.offset), data, (inlineLibrary, inline), (calledLibrary, called)))
        {
            Assert.True(expected.AsSpan().SequenceEqual(actual),
                $"components={components} format={format} swizzle=0x{swizzle:X} offset={offset}");
        }
    }
    [Theory]
    [InlineData(1u, true)]
    [InlineData(2u, true)]
    [InlineData(3u, true)]
    [InlineData(4u, true)]
    [InlineData(3u, false)]
    public void TheFetchHelperMatchesTheInlineDecoder(uint components, bool dwordRun)
    {
        // SHARPEMU_MSL_FORMAT_FETCH off is the inline decoder (no called helper below the
        // threshold); on, every general decode is one sharpemu_format_fetch call.
        Gen5MslCodegenOptions Options(bool fetch) =>
            new(RuntimeDwordFormatLoads: dwordRun, ForceRegisterInitialization: true)
            {
                DecodedFormatLoadThreshold = 0,
                FormatFetch = fetch,
            };
        var (inline, layout) = Compile(Fixture(components), Options(false));
        var (fetched, _) = Compile(Fixture(components), Options(true));
        Assert.DoesNotContain("sharpemu_format_fetch", inline.Source);
        Assert.Contains($"sharpemu_format_fetch(b", fetched.Source);
        Assert.Contains("static inline uint4 sharpemu_format_fetch(", fetched.Source);
        if (!RequireDevice()) return;
        Assert.True(MetalNative.TryCompileLibrary(inline.Source, out var inlineLibrary, out var inlineError), inlineError);
        Assert.True(MetalNative.TryCompileLibrary(fetched.Source, out var fetchedLibrary, out var fetchedError), fetchedError);
        // Every unified format with the identity, reversed, constant, repeated and W-reading
        // selectors, at aligned, unaligned, end-straddling and past-the-end offsets.
        var cases = from format in Enumerable.Range(0, 128).Select(format => (uint)format)
                    from swizzle in new uint[] { 0xFAC, 0x977, 0x204, 0xFFF, 0x0D1, 0xE3E, 0x1C8 }
                    from offset in new uint[] { 0, 1, 2, 33, 64, 113, 120, 122, 124, 126, 127, 128, 200 }
                    select (format, swizzle, offset);
        var data = Enumerable.Range(0, BufferBytes).Select(i => (byte)(i * 37 + 11)).ToArray();
        foreach (var ((format, swizzle, offset), expected, actual) in ExecuteBoth(cases.ToArray(),
                     c => Push(layout, (c.format << 12) | c.swizzle, c.offset), data, (inlineLibrary, inline), (fetchedLibrary, fetched)))
        {
            Assert.True(expected.AsSpan().SequenceEqual(actual),
                $"components={components} format={format} swizzle=0x{swizzle:X} offset={offset}");
        }
    }
}
