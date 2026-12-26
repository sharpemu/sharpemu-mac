// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// A draw whose image slot holds a null T# (a zero base address) takes the program a draw with a real texture there
// compiled, when the slot's class is all that differs (ShaderProgramCache.ServesNullSlots): a null slot reads zero
// whatever the program declares, and its placeholder follows the program. With SHARPEMU_NULL_SLOT_PERMUTATIONS off, the
// null slot's 2D float specialization keys a second program, as before.
[Collection(SchedulingStateCollection.Name)]
public sealed class NullSlotPermutationTests : IDisposable
{
    private const ulong CodeAddress = PipelineTestGuest.MemoryBase + 0x1_0000;
    private const ulong HeaderAddress = PipelineTestGuest.MemoryBase + 0x8000;
    private const uint ImageType2D = 9;

    // MRT0 = (T#0.r, T#0.g, T#1.r, T#1.g): T#0 s[0:7], T#1 s[8:15], S# s[16:19] at PARAM0.xy (s20 is the primitive mask).
    private static readonly uint[] TwoSlotProgram =
    [
        0xBEFC0314,                // s_mov_b32 m0, s20
        0xC8080000,                // v_interp_p1_f32_e32 v2, v0, attr0.x
        0xC8090001,                // v_interp_p2_f32_e32 v2, v1, attr0.x
        0xC80C0100,                // v_interp_p1_f32_e32 v3, v0, attr0.y
        0xC80D0101,                // v_interp_p2_f32_e32 v3, v1, attr0.y
        0xF0800F08, 0x00800402,    // image_sample v[4:7], v[2:3], s[0:7], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xF0800F08, 0x00820802,    // image_sample v[8:11], v[2:3], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF800180F, 0x09080504,    // exp mrt0 v4, v5, v8, v9 done vm
        0xBF810000,                // s_endpgm
    ];

    private readonly FatalScope _fatal = new();
    private readonly bool _switch = ShaderProgramCache.NullSlotsTakeAnyPermutation;

    public void Dispose()
    {
        ShaderProgramCache.NullSlotsTakeAnyPermutation = _switch;
        _fatal.Dispose();
    }

    // Slot 0 an 8_8_8_8 unorm texture; slot 1 a 32 uint texture, or a null T# (no base address).
    private static uint[] UserData(bool nullSecond)
    {
        var userData = new uint[21];
        WriteTexture(userData, 0, 0x20, 71);
        if (!nullSecond)
        {
            WriteTexture(userData, 8, 0x40, GuestImageFormat.Format32Uint);
        }

        return userData;
    }

    private static void WriteTexture(uint[] userData, int at, uint baseAddress, uint format)
    {
        userData[at] = baseAddress;
        userData[at + 1] = format << 20;
        userData[at + 2] = (63u << 14) | 63u;                                       // 64 x 64
        userData[at + 3] = (ImageType2D << 28) | Gen5ShaderTranslator.IdentityImageDstSelect;
    }

    private static List<ShaderProgram> Draw(bool reuse, params bool[] nullSecond)
    {
        ShaderProgramCache.NullSlotsTakeAnyPermutation = reuse;
        var compiled = 0;
        var guest = new PipelineTestGuest(request =>
        {
            Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
            compiled++;
            return Encoding.UTF8.GetBytes(shader.Source);
        });
        guest.Host.GraphicsImageDescriptorLimits = MetalStableImagePrewarmTests.MetalLimits;
        guest.Host.ComputeImageDescriptorLimits = MetalStableImagePrewarmTests.MetalLimits;
        guest.RegisterProgram(CodeAddress, HeaderAddress, TwoSlotProgram);
        var programs = new List<ShaderProgram>();
        foreach (var isNull in nullSecond)
        {
            var cursor = 0u;
            programs.Add(guest.Programs.GetOrCompile(guest.Source(CodeAddress, ShaderStage.Pixel, UserData(isNull)),
                new StageCompileOptions { PixelInfo = new PixelInputInfo() }, ref cursor, out _));
        }

        Assert.Equal(programs.Distinct().Count(), compiled);
        return programs;
    }

    [Fact]
    public void ANullSlotTakesTheProgramARealTextureCompiled()
    {
        var programs = Draw(reuse: true, false, true, false);
        Assert.Single(programs.Distinct());
    }

    [Fact]
    public void WithTheSwitchOffANullSlotKeysItsOwnProgram()
    {
        var programs = Draw(reuse: false, false, true);
        Assert.Equal(2, programs.Distinct().Count());
    }

    // The null slot only stands in where its class differs: a program for another real texture there is not taken.
    [Fact]
    public void TheSpecializationOutsideTheNullSlotsStillHasToMatch()
    {
        var have = new ResourceSpecialization { Images = [new ImageSpecialization { NumericClass = ImageNumericClass.Uint, MipCount = 1 }] };
        var nullWant = new ResourceSpecialization { Images = [new ImageSpecialization { NumericClass = ImageNumericClass.Float, MipCount = 1 }] };
        uint[][] nullImages = [new uint[8]];
        uint[][] realImages = [[0x40, GuestImageFormat.Format32Uint << 20, 0, 0, 0, 0, 0, 0]];
        Assert.True(ShaderProgramCache.ServesNullSlots(have, nullWant, nullImages));
        Assert.False(ShaderProgramCache.ServesNullSlots(have, nullWant, realImages));
        var otherMips = new ResourceSpecialization { Images = [new ImageSpecialization { NumericClass = ImageNumericClass.Float, MipCount = 2 }] };
        Assert.False(ShaderProgramCache.ServesNullSlots(have, otherMips, nullImages));
        Assert.False(ShaderProgramCache.ServesNullSlots(have, have, nullImages));
    }
}
