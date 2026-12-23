// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A formatted load through a V# the program reads at an address it computes from its lanes. The host can neither bind that
/// V# nor list the V#s it may be, so the load takes the address, the bounds and the format from the scalar registers when it
/// runs (Gen5MslTranslator.TryEmitBoundedCandidateTableMemory). It used to read zeros with the planner as the Metal backend
/// sets it up (MetalGpuBackend.ConfigureSharedGpuCode), which the scene rig does not do.
/// </summary>
public sealed class RuntimeDescriptorFormatSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    // User data s[0:1] = the source V#, s[2:3] = the result V#:
    // s_load_dwordx4 s[4:7], s[2:3], 0; v_add_nc_u32 v3, s0, v0; v_readfirstlane_b32 s8, v3; s_mov_b32 s9, s1;
    // s_load_dwordx4 s[12:15], s[8:9], 0; s_waitcnt 0; v_lshlrev_b32 v4, 4, v0;
    // buffer_load_format_xyzw v[8:11], v0, s[12:15], 0 idxen; s_waitcnt vmcnt(0);
    // buffer_store_dwordx4 v[8:11], v4, s[4:7], 0 offen; s_endpgm.
    private static readonly uint[] Program =
    [
        0xF4080101, 0xFA000000, 0x4A060000, 0x7E100503, 0xBE890301, 0xF4080304, 0xFA000000, 0xBF8C0000, 0x34080084,
        0xE00C2000, 0x80030800, 0xBF8C3F70, 0xE0781000, 0x80010804, 0xBF810000,
    ];

    private const int Lanes = 64;
    private const int Records = 48;

    [Theory]
    [InlineData(56u, 4, false)] // 8_8_8_8_UNORM
    [InlineData(77u, 16, false)] // 32_32_32_32_FLOAT
    [InlineData(56u, 4, true)]
    public void AFormattedLoadThroughAComputedDescriptorReadsItsRecords(uint format, int stride, bool addressWordsAreMemory)
    {
        var configured = ResourceTracker.UnvalidatedAddressWordsAreMemory;
        ResourceTracker.UnvalidatedAddressWordsAreMemory = addressWordsAreMemory;
        try
        {
            ReadThroughAComputedDescriptor(format, stride);
        }
        finally
        {
            ResourceTracker.UnvalidatedAddressWordsAreMemory = configured;
        }
    }

    private void ReadThroughAComputedDescriptor(uint format, int stride)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var source = rig.Memory.Allocate(Lanes * 16, 256);
        var expected = new float[Lanes * 4];
        for (var record = 0; record < Lanes; record++)
        {
            for (var component = 0; component < 4; component++)
            {
                var value = (byte)(record * 3 + component * 17 + 1);
                // The records past the V#'s count hold data too: the load has to stop at the count.
                expected[record * 4 + component] = record >= Records ? 0f : stride == 4 ? value / 255f : value + 0.25f;
                if (stride == 4)
                    rig.Memory.Write<byte>(source + (ulong)(record * 4 + component), [value]);
                else
                    rig.Memory.Write<float>(source + (ulong)(record * 16 + component * 4), [value + 0.25f]);
            }
        }

        var result = rig.Memory.Allocate(Lanes * 16, 256);
        rig.Memory.Write<uint>(result, Enumerable.Repeat(0xFFFFFFFFu, Lanes * 4).ToArray());
        var descriptors = rig.Memory.Allocate(64, 256);
        rig.Memory.Write<uint>(descriptors, Descriptors.Buffer(source, (uint)stride, Records, format));
        rig.Memory.Write<uint>(descriptors + 32, Descriptors.Buffer(result, 4, Lanes * 4, 20));

        rig.Submit(rig.Dispatch(new ScenePm4(), Program,
            [Descriptors.Lo(descriptors), Descriptors.Hi(descriptors), Descriptors.Lo(descriptors + 32), Descriptors.Hi(descriptors + 32)],
            1, threadsX: Lanes));

        var actual = rig.Read<float>(result, Lanes * 4);
        for (var index = 0; index < actual.Length; index++)
        {
            Assert.True(MathF.Abs(actual[index] - expected[index]) < 1e-5f,
                $"format {format} lane {index / 4} component {index % 4}: got {actual[index]} expected {expected[index]}");
        }

        Assert.Empty(rig.Fatals);
    }
}
