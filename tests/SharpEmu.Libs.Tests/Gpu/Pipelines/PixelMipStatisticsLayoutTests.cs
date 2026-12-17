// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

[CollectionDefinition("PixelMipStatisticsLayout", DisableParallelization = true)]
public sealed class PixelMipStatisticsLayoutCollection;

[Collection("PixelMipStatisticsLayout")]
public sealed class PixelMipStatisticsLayoutTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void FlippingTheEnableBitMatchesAColdPixelBindingLayout(bool startsEnabled)
    {
        const ulong code = PipelineTestGuest.MemoryBase + 0x1000;
        const ulong data = PipelineTestGuest.MemoryBase + 0x40000;
        var previous = ResourceMaterializer.RecordMipStatistics;
        try
        {
            ResourceMaterializer.RecordMipStatistics = true;
            var guest = new PipelineTestGuest();
            uint[] sample = [0xF4080600, 0xFA000020, 0xF40C0400, 0xFA000000, 0xF09C0F08, 0x00C40400, 0xBF810000];
            guest.RegisterProgram(code, PipelineTestGuest.MemoryBase + 0x8000, sample);
            var source = guest.Source(code, ShaderStage.Pixel, [unchecked((uint)data), (uint)(data >> 32), 0]);
            var options = new StageCompileOptions { PixelInfo = new() };
            uint[] words = [0x20, 71u << 20, 3u | (3u << 14), 0x90000FAC, 0,
                startsEnabled ? ResourceSnapshot.MipStatisticsEnableWordMask : 0, 4, 0, 0, 0, 0, 0];

            // The fork reads MIP_STATS_ENABLE at run time (ResourceMaterializer.RecordsMipStatistics is eligibility only;
            // Gen5MslTranslator.RecordsMipStatistics reads the image's field), so the eligible image keeps its counter
            // binding either way and the bit reaches the draw in its resources (ResourceSnapshot.MipStatistics, or the image
            // words). Upstream specialized the layout on the bit; what this test checks for both designs is that a flip of
            // the bit reaches a cached program's draw exactly as a cold resolution sees it.
            (uint Count, bool Enabled) Binding(ShaderProgramCache cache)
            {
                uint cursor = 0;
                cache.GetOrCompile(source, options, ref cursor, out var stage);
                var images = stage.Resources.Images;
                var statistics = stage.Resources.MipStatistics?[0] ?? ResourceSnapshot.MipStatisticsOf(images[0][5], images[0][6]);
                return (stage.Program!.Bindings!.MipStatisticsCount, (statistics & ResourceSnapshot.MipStatisticsEnabled) != 0);
            }

            guest.WriteWords(data, words);
            Assert.Equal((1u, startsEnabled), Binding(guest.Programs));
            words[5] ^= ResourceSnapshot.MipStatisticsEnableWordMask;
            guest.WriteWords(data, words);
            var cached = Binding(guest.Programs);
            var fresh = Binding(new ShaderProgramCache(guest.Context, guest.Compiler, guest.Host));
            Assert.Equal((1u, !startsEnabled), fresh);
            Assert.Equal(fresh, cached);
        }
        finally
        {
            ResourceMaterializer.RecordMipStatistics = previous;
        }
    }
}
