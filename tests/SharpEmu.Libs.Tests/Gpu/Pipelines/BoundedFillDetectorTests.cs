// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Tests.Agc;
using SharpEmu.ShaderCompiler;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

public sealed class BoundedFillDetectorTests
{
    private const ulong ShaderAddress = 0x1_0000_0000;

    private static readonly uint[] ZeroRangeFromConstantBuffer =
    [
        0xBEFC03FF, 0x24311A8B,
        0xBF960000,
        0xBFA00001,
        0xD7460000, 0x04010C08,
        0xF4201A82, 0xFA000004,
        0xBF8CC07F,
        0x7DA8006A,
        0xBF880007,
        0x7E020280,
        0xF4201A82, 0xFA000000,
        0xBF8CC07F,
        0x4A00006A,
        0xE0102000, 0x80000100,
    ];

    private static readonly uint[] ValueRangeFromPointer =
    [
        0xBEFC03FF, 0xDCFA31EA,
        0xBF960000,
        0xBFA00001,
        0xD7460000, 0x04010C02,
        0xF4040100, 0xFA000000,
        0xBF8CC07F,
        0xF4001A82, 0xFA000004,
        0xBF8CC07F,
        0x7DA8006A,
        0xBF88000C,
        0xF4001A82, 0xFA000000,
        0xF4001AC2, 0xFA000008,
        0xBF8CC07F,
        0x4A00006A,
        0x7E02026B,
        0xF4080002, 0xFA000010,
        0xBF8CC07F,
        0xE0702000, 0x80000100,
    ];

    private static readonly uint[] PatternFromUserData =
    [
        0xBFA00003,
        0xD7460002, 0x04010C0A,
        0x7DA80408,
        0xBF88003F,
        0x7E000C09,
        0xBF070980,
        0x858A807E,
        0x7E005700,
        0x100000FF, 0x4F800000,
        0x7E060F00,
        0xD5766A00, 0x02020609,
        0x7D8A0280,
        0x4C020080,
        0x02000101,
        0xD56A0001, 0x00020700,
        0x4C000303,
        0x4A020303,
        0x02000101,
        0xD56A0000, 0x00020500,
        0xD5690001, 0x00020009,
        0x4C060302,
        0x7D860609,
        0x7D8C02F9, 0x06068C02,
        0x87EA6A0C,
        0x50000080,
        0xD5286A00, 0x003200C1,
        0xD5010000, 0x002A00C1,
        0xD5690000, 0x00020009,
        0x4C000102,
        0x7D0A0080,
        0xBE88246A,
        0xBF880015,
        0x7D0A0081,
        0xBE8A246A,
        0xBF88000C,
        0x7D0A0082,
        0xBEEA246A,
        0xBF880003,
        0x7E000207,
        0xE0102000, 0x80000002,
        0x8AFE7E6A,
        0xBF880003,
        0x7E000206,
        0xE0102000, 0x80000002,
        0xBEFE046A,
        0x8AFE7E0A,
        0xBF880003,
        0x7E000205,
        0xE0102000, 0x80000002,
        0xBEFE040A,
        0x8AFE7E08,
        0xBF880003,
        0x7E000204,
        0xE0102000, 0x80000002,
    ];

    [Fact]
    public void ARepeatingPatternFillFromUserDataIsRecognized()
    {
        var fill = BoundedFillDetector.Detect(Decode(PatternFromUserData));

        Assert.NotNull(fill);
        static FillWord User(uint register) => new(FillWordSource.UserData, register, 0, 0);
        Assert.Equal(10u, fill.GroupScalarRegister);
        Assert.Equal(User(8), fill.Count);
        Assert.Null(fill.Start);
        Assert.Equal(User(4), fill.Value);
        Assert.Equal(User(9), fill.PatternLength);
        Assert.Equal([User(4), User(5), User(6), User(7)], fill.Pattern!);
        Assert.Equal([User(0), User(1), User(2), User(3)], fill.Destination);
        Assert.True(fill.Formatted);
    }

    private static readonly uint[] IndexedPatternFromUserData =
    [
        0xBFA00001,
        0xD7460004, 0x04010C09,
        0x7E000204,
        0x7E020205,
        0x7E040206,
        0x7E060207,
        0x7DA80808,
        0xBF88000D,
        0x360A0883,
        0xBE84047E,
        0xBE86047E,
        0x7E100505,
        0x7DA40A08,
        0xBEFC0308,
        0x7E0C8700,
        0x8A867E06,
        0xBEFE0406,
        0xBF85FFF9,
        0xBEFE0404,
        0xE0102000, 0x80000604,
        0xBF810000,
    ];

    [Fact]
    public void AnIndexedPatternFillFromUserDataIsRecognized()
    {
        var fill = BoundedFillDetector.Detect(Decode(IndexedPatternFromUserData));

        Assert.NotNull(fill);
        static FillWord User(uint register) => new(FillWordSource.UserData, register, 0, 0);
        Assert.Equal(9u, fill.GroupScalarRegister);
        Assert.Equal(User(8), fill.Count);
        Assert.Null(fill.Start);
        Assert.Equal(User(4), fill.Value);
        Assert.Null(fill.PatternLength);
        Assert.Equal([User(4), User(5), User(6), User(7)], fill.Pattern!);
        Assert.Equal([User(0), User(1), User(2), User(3)], fill.Destination);
        Assert.True(fill.Formatted);
    }

    [Theory]
    [InlineData(0xBF85FFF9u, 0xBF85FFF8u)]
    [InlineData(0x360A0883u, 0x360A0884u)]
    [InlineData(0xBEFC0308u, 0xBEFC0309u)]
    public void AnIndexedPatternWithAnotherLoopOrMaskIsRejected(uint original, uint replacement)
    {
        var words = IndexedPatternFromUserData.ToArray();
        words[Array.IndexOf(words, original)] = replacement;
        Assert.Null(BoundedFillDetector.Detect(Decode(words)));
    }

    private static readonly uint[] DemonsSoulsModuloCopy =
    [
        0xBEFC03FF, 0xA65CD91E, 0xBF960000, 0xBFA00003, 0xD7460002, 0x04010C0C, 0xF4201A84, 0xFA000000,
        0xBF8CC07F, 0x7DA8046A, 0xBF88002A, 0xF4200304, 0xFA000004, 0xBF8CC07F, 0x7E000C0C, 0xBF070C80,
        0x8588807E, 0x7E005700, 0x100000FF, 0x4F800000, 0x7E060F00, 0xD5766A00, 0x0202060C, 0x7D8A0280,
        0x4C020080, 0x02000101, 0xD56A0001, 0x00020700, 0x4C000303, 0x4A020303, 0x02000101, 0xD56A0000,
        0x00020500, 0xD5690001, 0x0002000C, 0x4C060302, 0x7D8C02F9, 0x06068A02, 0x7D86060C, 0x87EA6A0A,
        0x50000080, 0xD5286A00, 0x002A00C1, 0xD5010000, 0x002200C1, 0xD5690000, 0x0002000C, 0x4C000102,
        0xE0002000, 0x80000000, 0xBF8C3F70, 0xE0102000, 0x80010002, 0xBF810000,
    ];

    [Fact]
    public void TheDemonsSoulsModuloCopyIsRecognized()
    {
        var program = Decode(DemonsSoulsModuloCopy);
        var copy = BoundedFillDetector.DetectCopy(program);

        Assert.NotNull(copy);
        static FillWord User(uint register) => new(FillWordSource.UserData, register, 0, 0);
        Assert.Equal(12u, copy.GroupScalarRegister);
        Assert.Equal(new FillWord(FillWordSource.BufferResource, 8, 0, 0), copy.Count);
        Assert.Equal(new FillWord(FillWordSource.BufferResource, 8, 0, 4), copy.Modulus);
        Assert.Equal([User(0), User(1), User(2), User(3)], copy.Source);
        Assert.Equal([User(4), User(5), User(6), User(7)], copy.Destination);
        Assert.Null(BoundedFillDetector.Detect(program));
    }

    // Demon's Souls 0xDC18751CB6791EF9: if (gid < cb[0]) dst[gid] = src[gid & cb[1]], with src in
    // s[0:3], dst in s[4:7] and the constants in s[8:11].
    private static readonly uint[] DemonsSoulsMaskedCopy =
    [
        0xBEFC03FF, 0x94E6DD39, 0xBF960000, 0xBFA00003, 0xD7460000, 0x04010C0C, 0xF4201A84, 0xFA000000,
        0xBF8CC07F, 0x7DA8006A, 0xBF880009, 0xF4201A84, 0xFA000004, 0xBF8CC07F, 0x3602006A, 0xE0002000,
        0x80000101, 0xBF8C3F70, 0xE0102000, 0x80010100, 0xBF810000,
    ];

    [Fact]
    public void TheDemonsSoulsMaskedCopyIsRecognized()
    {
        var program = Decode(DemonsSoulsMaskedCopy);
        Assert.Equal("VAndB32", program.Instructions.Single(instruction => instruction.Pc == 0x38).Opcode);
        var copy = BoundedFillDetector.DetectCopy(program);

        Assert.NotNull(copy);
        static FillWord User(uint register) => new(FillWordSource.UserData, register, 0, 0);
        Assert.True(copy.MaskIndex);
        Assert.Equal(12u, copy.GroupScalarRegister);
        Assert.Equal(new FillWord(FillWordSource.BufferResource, 8, 0, 0), copy.Count);
        Assert.Equal(new FillWord(FillWordSource.BufferResource, 8, 0, 4), copy.Modulus);
        Assert.Equal([User(0), User(1), User(2), User(3)], copy.Source);
        Assert.Equal([User(4), User(5), User(6), User(7)], copy.Destination);
        Assert.Null(BoundedFillDetector.Detect(program));
        Assert.False(BoundedFillDetector.DetectCopy(Decode(DemonsSoulsModuloCopy))!.MaskIndex);
    }

    [Theory]
    [InlineData(0x80010100u, 0x80010101u)] // stores at the masked index
    [InlineData(0x80000101u, 0x80000100u)] // loads at the unmasked index
    [InlineData(0xBF880009u, 0xBF880008u)] // the empty exec mask skips somewhere else
    [InlineData(0x80010100u, 0x80010000u)] // stores the index, not the loaded value
    public void AMaskedCopyThatIsNotDstAtIndexFromSrcAtMaskIsRejected(uint original, uint replacement)
    {
        var words = DemonsSoulsMaskedCopy.ToArray();
        words[Array.IndexOf(words, original)] = replacement;
        Assert.Null(BoundedFillDetector.DetectCopy(Decode(words)));
    }

    // Demon's Souls v01.005 0x81BB2B1B9C751ECA: if (gid < cb[0]) dst[gid] = src[gid % cb[1]], with
    // src in s[0:3], dst in s[4:7] and the constants in s[8:11], its remainder computed with
    // the reciprocal expansion (readfirstlane, s_mul_hi_u32, two subrev corrections) instead
    // of the 33-instruction form above. The words are the game's own, from
    // coredata/enginesupport/shaders/_ps5/cs_memset32/cs_main_b72106ba.csdr at 0x4C (the same
    // in the _trinity variant); the test below checks they decode to the listing the game's
    // shader dump wrote for 0x81BB2B1B9C751ECA.
    private static readonly uint[] ReciprocalRemainderCopy =
    [
        0xBFA00002,                         // 0x00 s_inst_prefetch
        0xD7460000, 0x04010C0C,             // 0x04 v_lshl_add_u32 v0, s12, 6, v0
        0xF4201A84, 0xFA000000,             // 0x0C s_buffer_load_dword s106, s[8:11], 0
        0xBF8CC07F,                         // 0x14 s_waitcnt
        0x7DA8006A,                         // 0x18 v_cmpx_gt_u32 s106, v0
        0xBF88001D,                         // 0x1C s_cbranch_execz end
        0xF4200304, 0xFA000004,             // 0x20 s_buffer_load_dword s12, s[8:11], 4
        0xBF8CC07F,                         // 0x28 s_waitcnt
        0x7E020C0C,                         // 0x2C v_cvt_f32_u32 v1, s12
        0x81EA0C80,                         // 0x30 s_sub_i32 s106, 0, s12
        0x7E025701,                         // 0x34 v_rcp_iflag_f32 v1, v1
        0x100202FF, 0x4F7FFFFE,             // 0x38 v_mul_f32 v1, 0x4f7ffffe, v1
        0x7E020F01,                         // 0x40 v_cvt_u32_f32 v1, v1
        0x7ED60501,                         // 0x44 v_readfirstlane_b32 s107, v1
        0x936A6B6A,                         // 0x48 s_mul_i32 s106, s106, s107
        0x9AEA6B6A,                         // 0x4C s_mul_hi_u32 s106, s106, s107
        0x4A02026A,                         // 0x50 v_add_nc_u32 v1, s106, v1
        0xD56A0001, 0x00020101,             // 0x54 v_mul_hi_u32 v1, v1, v0
        0xD5690001, 0x0002020C,             // 0x5C v_mul_lo_u32 v1, s12, v1
        0x4C020300,                         // 0x64 v_sub_nc_u32 v1, v0, v1
        0x7D86020C,                         // 0x68 v_cmp_le_u32 vcc, s12, v1
        0x4E04020C,                         // 0x6C v_subrev_nc_u32 v2, s12, v1
        0x02020501,                         // 0x70 v_cndmask_b32 v1, v1, v2, vcc
        0x7D86020C,                         // 0x74 v_cmp_le_u32 vcc, s12, v1
        0x4E04020C,                         // 0x78 v_subrev_nc_u32 v2, s12, v1
        0x02020501,                         // 0x7C v_cndmask_b32 v1, v1, v2, vcc
        0xE0002000, 0x80000101,             // 0x80 buffer_load_format_x v1, v1, s[0:3], idxen
        0xBF8C3F70,                         // 0x88 s_waitcnt
        0xE0102000, 0x80010100,             // 0x8C buffer_store_format_x v1, v0, s[4:7], idxen
        0xBF810000,                         // 0x94 s_endpgm
    ];

    // The instruction lines of compute-0x81BB2B1B9C751ECA.gen5 (Gen5MslDump.Listing), as the
    // shader dump of a Demon's Souls v01.005 run wrote them.
    private const string ReciprocalRemainderCopyListing = """
        0x0000  SInstPrefetch
        0x0004  VLshlAddU32              v0 <- s12, src[134], v0  Gen5Vop3Control { AbsoluteMask = 0, NegateMask = 0, OutputModifier = 0, Clamp = False, OperandSelect = 0, ScalarDestination =  }
        0x000C  SBufferLoadDword         s106 <- s8, src[125]  Gen5ScalarMemoryControl { DestinationCount = 1, ImmediateOffsetBytes = 0, DynamicOffsetRegister = , Glc = False, Dlc = False }
        0x0014  SWaitcnt
        0x0018  VCmpxGtU32               s106, v0
        0x001C  SCbranchExecz
        0x0020  SBufferLoadDword         s12 <- s8, src[125]  Gen5ScalarMemoryControl { DestinationCount = 1, ImmediateOffsetBytes = 4, DynamicOffsetRegister = , Glc = False, Dlc = False }
        0x0028  SWaitcnt
        0x002C  VCvtF32U32               v1 <- s12
        0x0030  SSubI32                  s106 <- src[128], s12
        0x0034  VRcpIflagF32             v1 <- v1
        0x0038  VMulF32                  v1 <- 0x4F7FFFFE, v1
        0x0040  VCvtU32F32               v1 <- v1
        0x0044  VReadfirstlaneB32        s107 <- v1
        0x0048  SMulI32                  s106 <- s106, s107
        0x004C  SMulHiU32                s106 <- s106, s107
        0x0050  VAddI32                  v1 <- s106, v1
        0x0054  VMulHiU32                v1 <- v1, v0, s0  Gen5Vop3Control { AbsoluteMask = 0, NegateMask = 0, OutputModifier = 0, Clamp = False, OperandSelect = 0, ScalarDestination =  }
        0x005C  VMulLoU32                v1 <- s12, v1, s0  Gen5Vop3Control { AbsoluteMask = 0, NegateMask = 0, OutputModifier = 0, Clamp = False, OperandSelect = 0, ScalarDestination =  }
        0x0064  VSubI32                  v1 <- v0, v1
        0x0068  VCmpLeU32                s12, v1
        0x006C  VSubrevI32               v2 <- s12, v1
        0x0070  VCndmaskB32              v1 <- v1, v2
        0x0074  VCmpLeU32                s12, v1
        0x0078  VSubrevI32               v2 <- s12, v1
        0x007C  VCndmaskB32              v1 <- v1, v2
        0x0080  BufferLoadFormatX        v1 <- v1, s0, src[128]  Gen5BufferMemoryControl { DwordCount = 1, VectorAddress = 1, VectorData = 1, ScalarResource = 0, OffsetBytes = 0, IndexEnabled = True, OffsetEnabled = False, Glc = False, Slc = False, Typed = False, TypedFormat = 0, Dlc = False, Tfe = False, Lds = False, SplitDescriptorFormat = False }
        0x0088  SWaitcnt
        0x008C  BufferStoreFormatX       v1 <- v0, s4, src[128]  Gen5BufferMemoryControl { DwordCount = 1, VectorAddress = 0, VectorData = 1, ScalarResource = 4, OffsetBytes = 0, IndexEnabled = True, OffsetEnabled = False, Glc = False, Slc = False, Typed = False, TypedFormat = 0, Dlc = False, Tfe = False, Lds = False, SplitDescriptorFormat = False }
        0x0094  SEndpgm
        """;

    [Fact]
    public void TheReciprocalRemainderCopyDecodesAsTheGameListing()
    {
        var program = Decode(ReciprocalRemainderCopy);
        var lines = program.Instructions.Select(instruction =>
        {
            var text = new System.Text.StringBuilder($"0x{instruction.Pc:X4}  {instruction.Opcode,-24}");
            for (var index = 0; index < instruction.Destinations.Count; index++)
            {
                text.Append(index == 0 ? " " : ", ").Append(instruction.Destinations[index]);
            }

            if (instruction.Destinations.Count != 0 && instruction.Sources.Count != 0)
            {
                text.Append(" <-");
            }

            for (var index = 0; index < instruction.Sources.Count; index++)
            {
                text.Append(index == 0 ? " " : ", ").Append(instruction.Sources[index]);
            }

            if (instruction.Control is { } control)
            {
                text.Append("  ").Append(control);
            }

            return text.ToString().TrimEnd();
        });

        Assert.Equal(ReciprocalRemainderCopyListing.Split('\n').Select(line => line.TrimEnd()), lines);
    }

    [Fact]
    public void TheReciprocalRemainderCopyIsRecognizedAsTheModuloCopy()
    {
        var program = Decode(ReciprocalRemainderCopy);
        var copy = BoundedFillDetector.DetectCopy(program, 0, reciprocalRemainder: true);
        var reference = BoundedFillDetector.DetectCopy(Decode(DemonsSoulsModuloCopy));

        Assert.NotNull(copy);
        Assert.NotNull(reference);
        static FillWord User(uint register) => new(FillWordSource.UserData, register, 0, 0);
        Assert.False(copy.MaskIndex);
        Assert.Equal(12u, copy.GroupScalarRegister);
        Assert.Equal(new FillWord(FillWordSource.BufferResource, 8, 0, 0), copy.Count);
        Assert.Equal(new FillWord(FillWordSource.BufferResource, 8, 0, 4), copy.Modulus);
        Assert.Equal([User(0), User(1), User(2), User(3)], copy.Source);
        Assert.Equal([User(4), User(5), User(6), User(7)], copy.Destination);

        // The same copy as the 33-instruction form, so the executor and the host treat it alike.
        Assert.Equal(reference.GroupScalarRegister, copy.GroupScalarRegister);
        Assert.Equal(reference.Count, copy.Count);
        Assert.Equal(reference.Modulus, copy.Modulus);
        Assert.Equal(reference.Source, copy.Source);
        Assert.Equal(reference.Destination, copy.Destination);
        Assert.Equal(reference.MaskIndex, copy.MaskIndex);
        Assert.Null(BoundedFillDetector.Detect(program));
    }

    [Fact]
    public void TheReciprocalRemainderFormHasItsOwnOffSwitch()
    {
        Assert.Null(BoundedFillDetector.DetectCopy(Decode(ReciprocalRemainderCopy), 0, reciprocalRemainder: false));
        // On by default (SHARPEMU_BOUNDED_COPY_RECIPROCAL_REMAINDER=0 turns it off).
        Assert.NotNull(BoundedFillDetector.DetectCopy(Decode(ReciprocalRemainderCopy)));
        Assert.NotNull(BoundedFillDetector.DetectCopy(Decode(DemonsSoulsModuloCopy), 0, reciprocalRemainder: false));
        Assert.NotNull(BoundedFillDetector.DetectCopy(Decode(DemonsSoulsMaskedCopy), 0, reciprocalRemainder: false));
    }

    [Theory]
    [InlineData(0x4F7FFFFEu, 0x4F800000u)] // scales the reciprocal by 2^32: the estimate can exceed 2^32 / n
    [InlineData(0x4F7FFFFEu, 0x4F7FFFFDu)] // another scale
    [InlineData(0x7E020C0Cu, 0x7E020A0Cu)] // v_cvt_f32_i32: a signed divisor
    [InlineData(0x7E020C0Cu, 0x7E020C0Du)] // the reciprocal of s13, the remainder by s12
    [InlineData(0x0002020Cu, 0x0002020Du)] // q * s13: another divisor in the remainder than in the reciprocal
    [InlineData(0x81EA0C80u, 0x81EA0D80u)] // 0 - s13 in the Newton-Raphson step
    [InlineData(0x81EA0C80u, 0x816A0C80u)] // s_add_i32 0 + n: not the negated divisor
    [InlineData(0x9AEA6B6Au, 0x9B6A6B6Au)] // s_mul_hi_i32: a signed high product
    [InlineData(0x4C020300u, 0x4E020300u)] // q * n - i: the remainder the wrong way round
    [InlineData(0x00020101u, 0x00020301u)] // mulhi(z, z): not of the thread index
    [InlineData(0x7ED60501u, 0x7ED60500u)] // reads back the index, not the estimate
    [InlineData(0xD56A0001u, 0xD56A8001u)] // v_mul_hi_u32 with clamp
    public void AReciprocalRemainderThatIsNotUnsignedIModNIsRejected(uint original, uint replacement)
    {
        var words = ReciprocalRemainderCopy.ToArray();
        words[Array.IndexOf(words, original)] = replacement;
        Assert.Null(BoundedFillDetector.DetectCopy(Decode(words), 0, reciprocalRemainder: true));
    }

    [Theory]
    [InlineData(0x7D86020Cu, 0x7D06020Cu)] // v_cmp_le_i32: a signed correction
    [InlineData(0x7D86020Cu, 0x7D86020Du)] // corrects by s13
    [InlineData(0x4E04020Cu, 0x4E04020Du)] // subtracts s13
    [InlineData(0x02020501u, 0x02020302u)] // selects the other way round
    [InlineData(0x4E04020Cu, 0x4E02020Cu)] // r - n written over r before the select
    public void EitherCorrectionThatIsNotRMinusNWhenNotBelowNIsRejected(uint original, uint replacement)
    {
        for (var occurrence = 0; occurrence < 2; occurrence++)
        {
            var words = ReciprocalRemainderCopy.ToArray();
            var at = Array.IndexOf(words, original);
            if (occurrence == 1)
            {
                at = Array.IndexOf(words, original, at + 1);
            }

            words[at] = replacement;
            Assert.Null(BoundedFillDetector.DetectCopy(Decode(words), 0, reciprocalRemainder: true));
        }
    }

    [Fact]
    public void AReciprocalRemainderCopyWithOneCorrectionIsRejected()
    {
        // r = i - q * n is below 3n, so one correction can leave r >= n.
        var words = ReciprocalRemainderCopy.ToList();
        words.RemoveRange(words.IndexOf(0x7D86020Cu), 3);
        words[words.IndexOf(0xBF88001Du)] = 0xBF88001Au;
        Assert.Null(BoundedFillDetector.DetectCopy(Decode([.. words]), 0, reciprocalRemainder: true));
    }

    [Fact]
    public void AReciprocalRemainderWhoseDivisorIsOverwrittenMidSequenceIsRejected()
    {
        // s_sub_i32 s12, 0, s12 negates the divisor in place and the refinement multiplies by it from s12: each
        // step still has the shape of the expansion, but every later read of s12 (the quotient product and both
        // corrections) sees -n, so the result is not i % n. Only the "still needed" guard refuses this.
        var words = ReciprocalRemainderCopy.ToArray();
        words[Array.IndexOf(words, 0x81EA0C80u)] = 0x818C0C80u; // s_sub_i32 s12, 0, s12
        words[Array.IndexOf(words, 0x936A6B6Au)] = 0x936A6B0Cu; // s_mul_i32 s106, s12, s107
        Assert.Null(BoundedFillDetector.DetectCopy(Decode(words), 0, reciprocalRemainder: true));
    }

    [Fact]
    public void AReciprocalRemainderCopyWithAnotherStoreIsRejected()
    {
        // A second store of the loaded value at the thread index into s[0:3].
        var words = ReciprocalRemainderCopy.ToList();
        words.InsertRange(words.Count - 1, [0xE0102000u, 0x80000100u]);
        words[words.IndexOf(0xBF88001Du)] = 0xBF88001Fu;
        Assert.Null(BoundedFillDetector.DetectCopy(Decode([.. words]), 0, reciprocalRemainder: true));
    }

    [Fact]
    public void AReciprocalRemainderCopyStoringAtTheRemainderIsRejected()
    {
        var words = ReciprocalRemainderCopy.ToArray();
        words[Array.IndexOf(words, 0x80010100u)] = 0x80010101u;
        Assert.Null(BoundedFillDetector.DetectCopy(Decode(words), 0, reciprocalRemainder: true));
    }

    [Fact]
    public void ACopyBoundedByTheWorkgroupIdIsRejected()
    {
        // v_cmpx_gt_u32 s12, v0: s12 still holds the workgroup id the hardware wrote, not a
        // user-data word, so the bound is not a word the executor can read.
        var words = ReciprocalRemainderCopy.ToArray();
        words[Array.IndexOf(words, 0x7DA8006Au)] = 0x7DA8000Cu;
        Assert.Null(BoundedFillDetector.DetectCopy(Decode(words), 0, reciprocalRemainder: true));

        var masked = DemonsSoulsMaskedCopy.ToArray();
        masked[Array.IndexOf(masked, 0x7DA8006Au)] = 0x7DA8000Cu;
        Assert.Null(BoundedFillDetector.DetectCopy(Decode(masked), 0, reciprocalRemainder: true));
    }

    // The expansion MatchReciprocalRemainder accepts, evaluated with a correctly rounded
    // reciprocal (v_rcp_iflag_f32 is within 1 ulp), equals i % n.
    [Fact]
    public void TheReciprocalRemainderExpansionIsUnsignedIModN()
    {
        static uint Remainder(uint i, uint n)
        {
            var scaled = 1f / n * BitConverter.UInt32BitsToSingle(0x4F7FFFFE);
            var z = scaled >= 4294967296f ? uint.MaxValue : (uint)scaled;
            var negated = 0u - n;
            z += (uint)(((ulong)z * (negated * z)) >> 32);
            var q = (uint)(((ulong)i * z) >> 32);
            var r = i - q * n;
            if (r >= n)
            {
                r -= n;
            }

            if (r >= n)
            {
                r -= n;
            }

            return r;
        }

        var random = new System.Random(0x81BB);
        var divisors = Enumerable.Range(1, 4096).Select(n => (uint)n)
            .Concat(Enumerable.Range(0, 32).SelectMany(bit => new[] { (1u << bit) - 1, 1u << bit, (1u << bit) + 1 }))
            .Concat([uint.MaxValue, uint.MaxValue - 1, 0x80000001u, 0xFFFF0001u])
            .Concat(Enumerable.Range(0, 4096).Select(_ => (uint)random.NextInt64(1, 1L << 32)))
            .Where(n => n != 0);
        foreach (var n in divisors)
        {
            foreach (var i in new[] { 0u, 1u, n - 1, n, n + 1, 2 * n - 1, 2 * n, uint.MaxValue, uint.MaxValue - 1, uint.MaxValue - n }
                         .Concat(Enumerable.Range(0, 64).Select(_ => (uint)random.NextInt64(0, 1L << 32))))
            {
                Assert.Equal(i % n, Remainder(i, n));
            }
        }
    }

    [Fact]
    public void AModuloCopyStoringAtTheRemainderIsRejected()
    {
        var words = DemonsSoulsModuloCopy.ToArray();
        words[Array.IndexOf(words, 0x80010002u)] = 0x80010000u;
        Assert.Null(BoundedFillDetector.DetectCopy(Decode(words)));
    }

    [Fact]
    public void FillsAreNotCopies()
    {
        Assert.Null(BoundedFillDetector.DetectCopy(Decode(PatternFromUserData)));
        Assert.Null(BoundedFillDetector.DetectCopy(Decode(ZeroRangeFromConstantBuffer)));
    }

    [Fact]
    public void APatternFillWithAnotherBranchTargetIsRejected()
    {
        var words = PatternFromUserData.ToArray();
        words[Array.IndexOf(words, 0xBF880015u)] = 0xBF880014u;
        Assert.Null(BoundedFillDetector.Detect(Decode(words)));
    }

    private static Gen5ShaderProgram Decode(uint[] words)
    {
        var memory = new FakeCpuMemory(ShaderAddress, 0x2000);
        Gen5ShaderAtomicDecodeTests.WriteProgram(memory, ShaderAddress, words);
        Assert.True(Gen5ShaderTranslator.TryDecodeProgram(new CpuContext(memory, Generation.Gen5), ShaderAddress, out var program, out var error), error);
        return program;
    }

    [Fact]
    public void AZeroFillBoundedByAConstantBufferIsRecognized()
    {
        var fill = BoundedFillDetector.Detect(Decode(ZeroRangeFromConstantBuffer));

        Assert.NotNull(fill);
        Assert.Equal(8u, fill.GroupScalarRegister);
        Assert.Equal(new FillWord(FillWordSource.BufferResource, 4, 0, 4), fill.Count);
        Assert.Equal(new FillWord(FillWordSource.BufferResource, 4, 0, 0), fill.Start);
        Assert.Equal(0u, fill.ConstantValue);
        Assert.Null(fill.Value);
        Assert.Equal(
            [0u, 1, 2, 3],
            fill.Destination.Select(word => word.Source == FillWordSource.UserData ? word.Register : uint.MaxValue));
        Assert.True(fill.Formatted);
    }

    [Fact]
    public void AValueFillDescribedThroughAPointerIsRecognized()
    {
        var fill = BoundedFillDetector.Detect(Decode(ValueRangeFromPointer));

        Assert.NotNull(fill);
        Assert.Equal(2u, fill.GroupScalarRegister);
        Assert.Equal(new FillWord(FillWordSource.IndirectPointer, 0, 0, 4), fill.Count);
        Assert.Equal(new FillWord(FillWordSource.IndirectPointer, 0, 0, 0), fill.Start);
        Assert.Null(fill.ConstantValue);
        Assert.Equal(new FillWord(FillWordSource.IndirectPointer, 0, 0, 8), fill.Value);
        Assert.Equal(
            [16, 20, 24, 28],
            fill.Destination.Select(word => word.Source == FillWordSource.IndirectPointer && word.Register == 0 ? word.Offset : -1));
        Assert.False(fill.Formatted);
    }

    [Fact]
    public void AnyOtherInstructionRejectsTheFill()
    {
        var words = ZeroRangeFromConstantBuffer.ToArray();
        words[Array.IndexOf(words, 0x7E020280u)] = 0x7E026E80u;
        Assert.Null(BoundedFillDetector.Detect(Decode(words)));
    }

    [Fact]
    public void ABranchThatSkipsPastTheEndRejectsTheFill()
    {
        var words = ZeroRangeFromConstantBuffer.ToArray();
        words[Array.IndexOf(words, 0xBF880007u)] = 0xBF880006u;
        Assert.Null(BoundedFillDetector.Detect(Decode(words)));
    }
}
