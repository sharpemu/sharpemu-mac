// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

// GLC reads the device-coherent value on every load path, not only raw loads from a bound
// buffer, and a dword pair a guest X2 atomic writes is read whole by a GLC LOAD_DWORDX2
// (Templates/pair_atomic_prelude.msl). Without GLC nothing changes, which is what keeps
// the goldens as they were.
public sealed class Gen5MslPairAtomicTests(ITestOutputHelper output)
{
    private const uint Published = 0x13572468;
    private const uint Sentinel = 0xBADCAFE;
    private const uint Glc = 1u << 14;

    private static bool DeviceRequired => Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1";

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void OnlyAGlcDwordx2LoadFromABoundBufferReadsThePairUnderItsLock(bool glc)
    {
        var source = CompileBound(BoundLoad(0x0D, glc, dataRegister: 4, storeCount: 2));
        Assert.Equal(glc, source.Contains("sharpemu_load_pair_coherent(b0,", StringComparison.Ordinal));
        // The lock table is declared only by a program that takes a pair lock.
        Assert.Equal(glc, source.Contains(Gen5MslArgumentLayout.PairLocksName, StringComparison.Ordinal));
    }

    [Fact]
    public void ASwapX2RunsBothDwordsUnderThePairLock()
    {
        var source = CompileBound(new Gen5ComputeFixture("buffer-swap-x2",
        [
            0x7E0202FF, 32,                                  // v_mov_b32 v1, 32
            0x7E080281,                                      // v_mov_b32 v4, 1
            0x7E0A0282,                                      // v_mov_b32 v5, 2
            0xE0000000u | 0x50u << 18 | 1u << 12, 0x80020401, // buffer_atomic_swap_x2 v[4:5], v1, s[8:11] offen
            0xBF810000,                                      // s_endpgm
        ], 8, 64));
        Assert.Contains("sharpemu_pair_try_lock(", source, StringComparison.Ordinal);
        Assert.Contains("sharpemu_pair_unlock(", source, StringComparison.Ordinal);
        Assert.Contains($"device atomic_uint* {Gen5MslArgumentLayout.PairLocksName}", source, StringComparison.Ordinal);
    }

    // The hardware writes a GLC STORE_DWORDX2 as one access, so it publishes a pair as SWAP_X2 does: it takes the lock the
    // GLC LOAD_DWORDX2 of another workgroup reads under. A store without GLC promises nothing to a concurrent reader.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void OnlyAGlcDwordx2StoreToABoundBufferWritesThePairUnderItsLock(bool glc)
    {
        var source = CompileBound(new Gen5ComputeFixture("buffer-store-x2",
        [
            0x7E0202FF, 32,                                                     // v_mov_b32 v1, 32
            0x7E080281,                                                         // v_mov_b32 v4, 1
            0x7E0A0282,                                                         // v_mov_b32 v5, 2
            0xE0000000u | 0x1Du << 18 | (glc ? Glc : 0u) | 1u << 12, 0x80020401, // buffer_store_dwordx2 v[4:5], v1, s[8:11] offen [glc]
            0xBF810000,                                                         // s_endpgm
        ], 8, 64));
        Assert.Equal(glc, TakesPairLock(source));
    }

    [Theory]
    [InlineData(0x1Du, true)]  // buffer_store_dwordx2
    [InlineData(0x1Du, false)]
    [InlineData(0x1Cu, true)]  // buffer_store_dword: one word cannot tear
    public void AGlcDwordx2StoreThroughADescriptorReadFromMemoryTakesThePairLock(uint opcode, bool glc)
    {
        var source = Compile(new Gen5ComputeFixture("device-descriptor-store",
        [
            0x7E080500,                                                 // v_readfirstlane_b32 s4, v0
            0xBE850380,                                                 // s_mov_b32 s5, 0
            0xF4080202, 0xFA000000,                                     // s_load_dwordx4 s[8:11], s[4:5], 0
            0xBF8CC07F,                                                 // s_waitcnt lgkmcnt(0)
            0xE0000000u | opcode << 18 | (glc ? Glc : 0u), 0x80020400,  // buffer_store_* v4, off, s[8:11], 0 [glc]
            0xBF810000,                                                 // s_endpgm
        ], 8, 64), runtimeInputs: null);
        Assert.Contains("sharpemu_ranges", source, StringComparison.Ordinal);
        Assert.Equal(glc && opcode == 0x1Du, TakesPairLock(source));
    }

    // The store runs in a lane that is on and has either word in range. "exec && a || b" would let a lane that is off
    // store as well: a running sum that stores its subtotal from lane 0 alone then loses it to the other lanes' leftovers.
    [Theory]
    [InlineData(1u)]
    [InlineData(5u)]
    [InlineData(32u)]
    public void AGlcDwordx2StoreThroughADescriptorReadFromMemoryLeavesTheLanesThatAreOffAlone(uint lanesOn)
    {
        const int lanes = 32, boundBytes = 64, records = 256;
        const ulong guestBase = 0x4000_0000;
        var shader = CompileShader(new Gen5ComputeFixture("device-descriptor-store-lanes",
        [
            0xE0300000 | (boundBytes - 4), 0x80020300,                          // buffer_load_dword v3, off, s[8:11], 0 offset:60
            0xBF8C3F70,                                                         // s_waitcnt vmcnt(0)
            0x7E080503,                                                         // v_readfirstlane_b32 s4, v3
            0xBE850380,                                                         // s_mov_b32 s5, 0
            0xF4080302, 0xFA000000,                                             // s_load_dwordx4 s[12:15], s[4:5], 0
            0xBF8CC07F,                                                         // s_waitcnt lgkmcnt(0)
            0x34020083,                                                         // v_lshlrev_b32 v1, 3, v0
            0x7E080300,                                                         // v_mov_b32 v4, v0
            0x7E0A0301,                                                         // v_mov_b32 v5, v1
            0x7DA80080 | lanesOn,                                               // v_cmpx_gt_u32 exec, lanesOn, v0
            0xE0000000u | 0x1Du << 18 | 1u << 12 | Glc, 0x80030401,             // buffer_store_dwordx2 v[4:5], v1, s[12:15], 0 offen glc
            0xBF810000,                                                         // s_endpgm
        ], 8, boundBytes), BoundInputs(boundBytes), lanes);
        Assert.Matches(@"if \(exec && \(\w+ \|\| \w+\)\)", shader.Source);
        if (!DeviceRequired)
        {
            return;
        }

        var bound = new byte[boundBytes];
        BinaryPrimitives.WriteUInt32LittleEndian(bound.AsSpan(boundBytes - 4), (uint)guestBase);
        var guest = SentinelBuffer(1 << DeviceAddressPaging.PageBits);
        // FORMAT 32_UINT with the identity destination select, OOB_SELECT 3 (raw).
        uint[] descriptor = [(uint)guestBase + records, 0, lanes * 8, DescriptorConstants.IdentityDestinationSelect | (20u << 12) | (3u << 28)];
        for (var word = 0; word < descriptor.Length; word++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(guest.AsSpan(word * 4), descriptor[word]);
        }

        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), error);
        try
        {
            var (tables, _) = MetalNative.CreateGuestMapping(guestBase, guest, 0x1000);
            Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, bound, new byte[PushData.ByteSize],
                shader.ArgumentLayout!, lanes, out _, out var stepCapHits, out error, tables: tables), error);
            Assert.Equal(0u, stepCapHits);
            var memory = MetalNative.ReadWords(tables[0].Residents[0], guest.Length / 4);
            for (var lane = 0u; lane < lanes; lane++)
            {
                (uint, uint) expected = lane < lanesOn ? (lane, lane * 8) : (Sentinel, Sentinel);
                Assert.Equal((lane, expected), (lane, (memory[(records / 4) + (lane * 2)], memory[(records / 4) + (lane * 2) + 1])));
            }
        }
        finally
        {
            MetalNative.ReleaseCollisionLibrary(library);
        }
    }

    [Theory]
    [InlineData(0xDC00_8000u, 29u, true)]  // global_store_dwordx2
    [InlineData(0xDC00_8000u, 29u, false)]
    [InlineData(0xDC00_8000u, 28u, true)]  // global_store_dword
    [InlineData(0xDC00_0000u, 29u, true)]  // flat_store_dwordx2
    [InlineData(0xDC00_0000u, 29u, false)]
    public void AGlcDwordx2StoreToAnAddressTakesThePairLock(uint segment, uint opcode, bool glc)
    {
        // *_store_* v[9:10], v[3:4] [glc]; GLC is bit 16 of a FLAT/GLOBAL word.
        var source = Compile(new Gen5ComputeFixture("address-store",
            [segment | opcode << 18 | (glc ? 1u << 16 : 0u), 0x007D_0309, 0xBF81_0000], 16, 64), runtimeInputs: null);
        Assert.Contains("sharpemu_ranges", source, StringComparison.Ordinal);
        Assert.Equal(glc && opcode == 29u, TakesPairLock(source));
    }

    // Metal does not define what a helper lane's exchange returns, so a helper must not wait for one. A store alone leaves
    // the helpers in the entry EXEC, so the lock itself keeps them out.
    [Theory]
    [InlineData(ShaderStage.Pixel, true)]
    [InlineData(ShaderStage.Pixel, false)]
    [InlineData(ShaderStage.Compute, true)]
    public void APixelHelperLaneNeverWaitsForThePairLock(ShaderStage stage, bool bound)
    {
        uint[] words = bound
            ? [0xE0000000u | 0x1Du << 18 | Glc, 0x80020400, 0xBF810000]      // buffer_store_dwordx2 v[4:5], off, s[8:11], 0 glc
            : [0xDC00_8000u | 29u << 18 | 1u << 16, 0x007D_0309, 0xBF810000]; // global_store_dwordx2 v[9:10], v[3:4] glc
        var source = CompileShader(new Gen5ComputeFixture("helper-pair-store", words, 16, 64),
            bound ? BoundInputs(64) : null, 32, stage).Source;
        Assert.True(TakesPairLock(source));
        Assert.Equal(stage == ShaderStage.Pixel,
            System.Text.RegularExpressions.Regex.IsMatch(source, @"bool (\w+) = simd_is_helper_thread\(\);\s*while \(!\1\)"));
    }

    [Theory]
    [InlineData(0x08u, true)]  // buffer_load_ubyte
    [InlineData(0x08u, false)]
    [InlineData(0x0Au, true)]  // buffer_load_ushort
    [InlineData(0x00u, true)]  // buffer_load_format_x
    [InlineData(0x00u, false)]
    public void SubwordAndFormatLoadsReadCoherentlyOnlyWithGlc(uint opcode, bool glc)
    {
        var source = CompileBound(BoundLoad(opcode, glc, dataRegister: 4, storeCount: 1));
        Assert.Equal(glc, CoherentCall(source));
        Assert.DoesNotContain(Gen5MslArgumentLayout.PairLocksName, source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(0x0Cu, true, "sharpemu_load_device_dword_coherent(sharpemu_ranges")]
    [InlineData(0x0Cu, false, null)]
    [InlineData(0x0Du, true, "sharpemu_load_device_pair_coherent(sharpemu_ranges")]
    [InlineData(0x0Du, false, null)]
    [InlineData(0x08u, true, "sharpemu_load_device_unaligned_coherent(sharpemu_ranges")]
    public void ALoadThroughADescriptorReadFromMemoryReadsCoherentlyOnlyWithGlc(uint opcode, bool glc, string? call)
    {
        // The V# comes from an s_load at a runtime address, so the load has no host binding
        // and goes through the device page table.
        var source = Compile(new Gen5ComputeFixture("device-descriptor-load",
        [
            0x7E080500,                                                 // v_readfirstlane_b32 s4, v0
            0xBE850380,                                                 // s_mov_b32 s5, 0
            0xF4080202, 0xFA000000,                                     // s_load_dwordx4 s[8:11], s[4:5], 0
            0xBF8CC07F,                                                 // s_waitcnt lgkmcnt(0)
            0xE0000000u | opcode << 18 | (glc ? Glc : 0u), 0x80020400,  // buffer_load_* v4, off, s[8:11], 0 [glc]
            0xBF810000,                                                 // s_endpgm
        ], 8, 64), runtimeInputs: null);
        Assert.Equal(glc, CoherentCall(source));
        if (call is not null) Assert.Contains(call, source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(12u, true, "sharpemu_load_device_dword_coherent(sharpemu_ranges")]
    [InlineData(12u, false, null)]
    [InlineData(13u, true, "sharpemu_load_device_pair_coherent(sharpemu_ranges")]
    [InlineData(13u, false, null)]
    [InlineData(8u, true, "sharpemu_load_device_unaligned_coherent(sharpemu_ranges")]
    public void AGlobalLoadReadsCoherentlyOnlyWithGlc(uint opcode, bool glc, string? call)
    {
        // global_load_* v[8:], v[9:10], off [glc]; GLC is bit 16 of a FLAT/GLOBAL word.
        var source = Compile(new Gen5ComputeFixture("global-load",
            [0xDC00_8000u | opcode << 18 | (glc ? 1u << 16 : 0u), 0x0810_0309, 0xBF81_0000], 16, 64), runtimeInputs: null);
        Assert.Equal(glc, CoherentCall(source));
        if (call is not null) Assert.Contains(call, source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheScalarMemoryGlcBitIsDecoded(bool glc)
    {
        var program = Gen5ComputeFixtures.DecodeOrThrow(ScalarBufferLoad(glc));
        var control = Assert.IsType<Gen5ScalarMemoryControl>(program.Instructions[0].Control);
        Assert.Equal(glc, control.Glc);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AGlcScalarBufferLoadReadsTheDeviceCoherentWord(bool glc)
    {
        var source = CompileBound(ScalarBufferLoad(glc));
        Assert.Equal(glc, source.Contains("sharpemu_load_dword_coherent(b0,", StringComparison.Ordinal));
        if (!DeviceRequired)
        {
            output.WriteLine("Buffer readback requires the exclusive Metal device gate.");
            return;
        }

        var initial = SentinelBuffer(64);
        BinaryPrimitives.WriteUInt32LittleEndian(initial.AsSpan(32), Published);
        var expected = initial.ToArray();
        BinaryPrimitives.WriteUInt32LittleEndian(expected.AsSpan(48), Published);
        Assert.Equal(expected, Execute(CompileBoundShader(ScalarBufferLoad(glc), 64), initial, 1, out _));
    }

    [Fact]
    public void AGlcDwordx2LoadReturnsBothWordsOfThePair()
    {
        var shader = CompileBoundShader(BoundLoad(0x0D, glc: true, dataRegister: 4, storeCount: 2), 64);
        if (!DeviceRequired)
        {
            output.WriteLine("Buffer readback requires the exclusive Metal device gate.");
            return;
        }

        var initial = SentinelBuffer(64);
        BinaryPrimitives.WriteUInt32LittleEndian(initial.AsSpan(32), Published);
        BinaryPrimitives.WriteUInt32LittleEndian(initial.AsSpan(36), ~Published);
        var expected = initial.ToArray();
        BinaryPrimitives.WriteUInt32LittleEndian(expected.AsSpan(48), Published);
        BinaryPrimitives.WriteUInt32LittleEndian(expected.AsSpan(52), ~Published);
        Assert.Equal(expected, Execute(shader, initial, 1, out _));
    }

    // GTA V's decoupled look-back scan in miniature, across many workgroups at once. Each
    // workgroup takes a ticket t, publishes the pair at slot t twice with SWAP_X2 -
    // (2t+1, 2t+1) and then (2t+2, 2t+2) - and polls its predecessor's slot with a GLC
    // LOAD_DWORDX2 until that slot reaches its final value 2t. Every pair ever published
    // has equal halves, so a poll that sees two different halves saw a torn pair; each
    // workgroup ORs low ^ high over every poll and stores it. A GLC STORE_DWORDX2 publishes
    // a pair whole just as the exchange does.
    [Theory]
    [InlineData(BufferAtomicSwapX2)]
    [InlineData(BufferStoreDwordx2Glc)]
    public void PollersAcrossWorkgroupsNeverSeeATornPublishedPair(uint publish)
    {
        const uint groups = 64;
        const int bufferBytes = 4096;
        var shader = CompileBoundShader(LookBackFixture(publish), bufferBytes, localSizeX: 32);
        Assert.Contains("sharpemu_load_pair_coherent(b0,", shader.Source, StringComparison.Ordinal);
        Assert.Contains("sharpemu_pair_try_lock(", shader.Source, StringComparison.Ordinal);
        if (!DeviceRequired)
        {
            output.WriteLine("Multi-workgroup execution requires the exclusive Metal device gate.");
            return;
        }

        var initial = new byte[bufferBytes];
        var result = Execute(shader, initial, groups, out var stepCapHits);
        Assert.Equal(0u, stepCapHits);
        Assert.Equal(groups, BinaryPrimitives.ReadUInt32LittleEndian(result));
        for (var ticket = 0u; ticket < groups; ticket++)
        {
            var slot = (int)(64 + ticket * 8);
            Assert.Equal(2 * ticket + 2, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(slot)));
            Assert.Equal(2 * ticket + 2, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(slot + 4)));
            Assert.Equal(0u, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan((int)(1024 + ticket * 4))));
            Assert.Equal(2 * ticket, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan((int)(2048 + ticket * 4))));
        }
    }

    // The shader's slot count and hash are written out in the template, the table's size in the layout the host allocates by.
    [Fact]
    public void TheShaderPicksASlotOfTheTableTheHostMakes()
    {
        var source = CompileBound(StorePair);
        var slots = System.Text.RegularExpressions.Regex.Match(source, @"constant uint sharpemu_pair_lock_slots = (\d+)u;");
        Assert.Equal(Gen5MslArgumentLayout.PairLockSlots, int.Parse(slots.Groups[1].Value));
        var shift = System.Text.RegularExpressions.Regex.Match(source, @"return \(key \* 0x9E3779B1u\) >> (\d+)u;");
        Assert.Equal(Gen5MslArgumentLayout.PairLockSlots, 1 << (32 - int.Parse(shift.Groups[1].Value)));
    }

    // Lanes that wait for a lock and the one that holds it share the GPU, and Metal promises the holder no progress. With as many
    // groups on a core as fit, holders of locks scattered over a buffer stood still until the lanes that wanted them ran out of
    // tries, most of a second later; a few groups a core never did (Gen5MslTranslator.GroupWaits.cs).
    [Fact]
    public void ManyLanesStoringScatteredPairsDoNotRunOutOfTries()
    {
        const uint groups = 1024;
        const uint lanes = groups * 32;
        const uint stores = 16;
        const int bufferBytes = (int)(lanes + 1) * 64;
        var shader = CompileBoundShader(new Gen5ComputeFixture("scattered-pairs",
        [
            0x8F108510,                         // s_lshl_b32 s16, s16, 5
            0x4A080010,                         // v_add_nc_u32 v4, s16, v0                    (this lane's number)
            0xBE840380,                         // s_mov_b32 s4, 0
            0xBE850380,                         // s_mov_b32 s5, 0
            0xBE8603FF, 0x9E3779B1,             // s_mov_b32 s6, 0x9e3779b1
            0x4A040805,                         // loop: v_add_nc_u32 v2, s5, v4
            0xD5690002, 0x00000D02,             // v_mul_lo_u32 v2, v2, s6
            0x360404FF, lanes - 1,              // v_and_b32 v2, lanes - 1, v2                 (another pair for every lane)
            0x34040486,                         // v_lshlrev_b32 v2, 6, v2
            0x7E0C0204,                         // v_mov_b32 v6, s4
            0x7E0E0204,                         // v_mov_b32 v7, s4
            BufferStoreDwordx2Glc, 0x80020602,  // the pair v[6:7] to v2 + 64
            0x80048104,                         // s_add_u32 s4, s4, 1
            0x8005FF05, 7919,                   // s_add_u32 s5, s5, 7919
            0xBF0A0004 | (0x80 + stores) << 8,  // s_cmp_lt_u32 s4, stores
            0xBF85FFF1,                         // s_cbranch_scc1 loop
            0xBF810000,                         // s_endpgm
        ], 8, bufferBytes), bufferBytes, groupIdRegister: 16);
        if (!DeviceRequired)
        {
            output.WriteLine("Multi-workgroup execution requires the exclusive Metal device gate.");
            return;
        }

        var initial = new byte[bufferBytes];
        initial.AsSpan().Fill(0xFF);
        for (var dispatch = 0; dispatch < 8; dispatch++)
        {
            var result = Execute(shader, initial, groups, out var stepCapHits);
            Assert.Equal((dispatch, 0u), (dispatch, stepCapHits));
            for (var pair = 0; pair < lanes; pair++)
            {
                // Every trip of the loop wrote each pair once, whole.
                var low = BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(64 + pair * 64));
                var high = BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(68 + pair * 64));
                Assert.True(low < stores && low == high, $"dispatch {dispatch}, pair {pair}: 0x{low:X} 0x{high:X}");
            }
        }
    }

    // A command buffer the system kills leaves the locks its lanes held taken. The first program to meet one frees it, says so
    // in its step report and still does its whole access.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ALockWhoseHolderIsGoneIsFreed(bool store)
    {
        var shader = CompileBoundShader(store ? StorePair : BoundLoad(0x0D, glc: true, dataRegister: 4, storeCount: 2), 64);
        if (!DeviceRequired)
        {
            output.WriteLine("Lock readback requires the exclusive Metal device gate.");
            return;
        }

        var initial = SentinelBuffer(64);
        BinaryPrimitives.WriteUInt64LittleEndian(initial.AsSpan(32), store ? 0 : 2ul << 32 | 1ul);
        // Which slot the pair takes depends on where Metal puts the buffer, so every one is held.
        var locks = new uint[Gen5MslArgumentLayout.PairLockSlots];
        locks.AsSpan().Fill(1);
        var result = Execute(shader, initial, 1, out var stepCapHits, locks);
        output.WriteLine($"{Gen5MslStepReport.Count(stepCapHits)} lanes ran out of tries");
        Assert.InRange(Gen5MslStepReport.Count(stepCapHits), 1u, 32u);
        Assert.Equal(" waits=lock", Gen5MslStepReport.DescribeWaits(stepCapHits));
        Assert.Equal(2ul << 32 | 1ul, BinaryPrimitives.ReadUInt64LittleEndian(result.AsSpan(store ? 32 : 48)));
        Assert.Equal(0u, Assert.Single(locks, static word => word != 1) & 1);
    }

    // A holder another lane took for gone releases only what is still its own.
    [Fact]
    public void AHolderThatIsLateLeavesALockThatIsNoLongerItsOwn()
    {
        var shader = CompileBoundShader(StorePair, 64);
        if (!DeviceRequired)
        {
            output.WriteLine("Lock readback requires the exclusive Metal device gate.");
            return;
        }

        const string entry = "sharpemu_test_late_unlock";
        var source = shader.Source + $$"""

            kernel void {{entry}}(constant {{Gen5MslArgumentLayout.StructName}}& resources [[buffer({{Gen5MslArgumentLayout.ResourcesBufferIndex}})]],
                uint lane [[thread_index_in_threadgroup]])
            {
                if (lane < 4u) sharpemu_pair_unlock(resources.{{Gen5MslArgumentLayout.PairLocksName}} + lane, lane == 3u ? 1u : 0u);
            }
            """;
        // Every lane took its lock at 0: still its own, freed by another lane, taken again by a third. The last never got it.
        var locks = new uint[] { 1, 2, 3, 7 };
        _ = Execute(shader with { Source = source, EntryPoint = entry }, new byte[64], 1, out var stepCapHits, locks);
        Assert.Equal(0u, stepCapHits);
        Assert.Equal<uint[]>([2, 2, 3, 7], locks);
    }

    private static readonly Gen5ComputeFixture StorePair = new("store-pair",
    [
        0x7E0202FF, 32,                      // v_mov_b32 v1, 32
        0x7E080281,                          // v_mov_b32 v4, 1
        0x7E0A0282,                          // v_mov_b32 v5, 2
        0xE0745000, 0x80020401,              // buffer_store_dwordx2 v[4:5], v1, s[8:11], 0 offen glc
        0xBF810000,                          // s_endpgm
    ], 8, 64);

    // Both v[6:7], v2, s[8:11], 0 offen offset:64.
    private const uint BufferAtomicSwapX2 = 0xE1401040;
    private const uint BufferStoreDwordx2Glc = 0xE0745040;

    private static Gen5ComputeFixture LookBackFixture(uint publish) =>
        new("look-back-pairs",
        [
            0xBEFE0381,                         // s_mov_b32 exec_lo, 1
            0x7E080281,                         // v_mov_b32 v4, 1
            0xE0C84000, 0x80020400,             // buffer_atomic_add v4, off, s[8:11], 0 glc   (v4 = ticket t)
            0xBF8C3F70,                         // s_waitcnt vmcnt(0)
            0x34040883,                         // v_lshlrev_b32 v2, 3, v4     (8t)
            0x341A0882,                         // v_lshlrev_b32 v13, 2, v4    (4t)
            0x34180881,                         // v_lshlrev_b32 v12, 1, v4    (2t, the predecessor's final value)
            0x4A0C1881,                         // v_add_nc_u32 v6, 1, v12
            0x7E0E0306,                         // v_mov_b32 v7, v6
            publish, 0x80020602,                // the pair v[6:7] to v2 + 64
            0x4A0C1882,                         // v_add_nc_u32 v6, 2, v12
            0x7E0E0306,                         // v_mov_b32 v7, v6
            publish, 0x80020602,                // the pair v[6:7] to v2 + 64
            0x7E160280,                         // v_mov_b32 v11, 0
            0xE0345038, 0x80020802,             // poll: buffer_load_dwordx2 v[8:9], v2, s[8:11], 0 offen offset:56 glc
            0xBF8C3F70,                         // s_waitcnt vmcnt(0)
            0x3A141308,                         // v_xor_b32 v10, v8, v9
            0x3816150B,                         // v_or_b32 v11, v11, v10
            0x7D821908,                         // v_cmp_lt_u32 vcc, v8, v12
            0xBF87FFF9,                         // s_cbranch_vccnz poll
            0xE0701400, 0x80020B0D,             // buffer_store_dword v11, v13, s[8:11], 0 offen offset:1024
            0xE0701800, 0x8002080D,             // buffer_store_dword v8, v13, s[8:11], 0 offen offset:2048
            0xBF810000,                         // s_endpgm
        ], 8, 4096);

    // buffer_load_* v[dataRegister:], v1(=32), s[8:11] offen [glc], stored back at 48.
    private static Gen5ComputeFixture BoundLoad(uint opcode, bool glc, uint dataRegister, int storeCount)
    {
        var words = new List<uint>
        {
            0x7E0202FF, 32,                                                // v_mov_b32 v1, 32
            0xE0000000u | opcode << 18 | (glc ? Glc : 0u) | 1u << 12,       // buffer_load_* v[4:], v1, s[8:11], 0 offen [glc]
            0x80020001 | dataRegister << 8,
            0xBF8C3F70,                                                    // s_waitcnt vmcnt(0)
        };
        for (var index = 0u; index < storeCount; index++)
        {
            words.Add(0xE0700030 + index * 4);                             // buffer_store_dword v[4 + index], off, offset:48 + 4 * index
            words.Add(0x80020000 | (dataRegister + index) << 8);
        }

        words.Add(0xBF810000);                                             // s_endpgm
        return new("bound-load", words.ToArray(), 8, 64);
    }

    private static Gen5ComputeFixture ScalarBufferLoad(bool glc) =>
        new("scalar-buffer-load",
        [
            0xF4200404u | (glc ? 1u << 16 : 0u), 0xFA000020, // s_buffer_load_dword s16, s[8:11], 0x20 [glc]
            0xBF8CC07F,                                      // s_waitcnt lgkmcnt(0)
            0x7E080210,                                      // v_mov_b32 v4, s16
            0xE0700030, 0x80020400,                          // buffer_store_dword v4, off, s[8:11], 0 offset:48
            0xBF810000,                                      // s_endpgm
        ], 8, 64);

    private static bool CoherentCall(string source) =>
        System.Text.RegularExpressions.Regex.IsMatch(source, @"=[^;\r\n]*sharpemu_load_\w*coherent\(");

    private static bool TakesPairLock(string source) =>
        System.Text.RegularExpressions.Regex.IsMatch(source, @"if \(sharpemu_pair_try_lock\(");

    private static string CompileBound(Gen5ComputeFixture fixture) => CompileBoundShader(fixture, 64).Source;

    private static Gen5MslShader CompileBoundShader(Gen5ComputeFixture fixture, uint bytes, uint localSizeX = 32, uint? groupIdRegister = null)
    {
        return CompileShader(fixture, BoundInputs(bytes), localSizeX, groupIdRegister: groupIdRegister);
    }

    private static ResourceRuntimeInputs BoundInputs(uint bytes)
    {
        var userData = new uint[16];
        userData[8] = 0x200000;
        userData[10] = bytes;
        userData[11] = DescriptorConstants.IdentityDestinationSelect;
        return new ResourceRuntimeInputs { UserData = userData };
    }

    private static string Compile(Gen5ComputeFixture fixture, ResourceRuntimeInputs? runtimeInputs) =>
        CompileShader(fixture, runtimeInputs, 1).Source;

    private static Gen5MslShader CompileShader(Gen5ComputeFixture fixture, ResourceRuntimeInputs? runtimeInputs, uint localSizeX,
        ShaderStage stage = ShaderStage.Compute, uint? groupIdRegister = null)
    {
        var request = Gen5ComputeFixtures.RequestOrThrow(Gen5ComputeFixtures.DecodeOrThrow(fixture), stage,
            localSizeX: localSizeX, runtimeInputs: runtimeInputs, groupIdRegister: groupIdRegister);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        if (DeviceRequired)
        {
            // The emitted source must be valid Metal on every path.
            Assert.True(MetalNative.TryCompileLibrary(shader!.Source, out var library, out var compileError), compileError + "\n" + shader.Source);
            if (library != 0) MetalNative.ReleaseCollisionLibrary(library);
        }

        return shader!;
    }

    private static byte[] SentinelBuffer(int bytes)
    {
        var buffer = new byte[bytes];
        for (var offset = 0; offset < bytes; offset += 4)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(offset), Sentinel);
        }

        return buffer;
    }

    private static byte[] Execute(Gen5MslShader shader, byte[] initial, uint groups, out uint stepCapHits, uint[]? pairLockWords = null)
    {
        Assert.True(MetalNative.IsAvailable);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), compileError);
        try
        {
            Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, initial,
                new byte[PushData.ByteSize], shader.ArgumentLayout!, 32, out var result, out stepCapHits, out var runError,
                threadgroupCount: groups, pairLockWords: pairLockWords), runError);
            return result;
        }
        finally
        {
            MetalNative.ReleaseCollisionLibrary(library);
        }
    }
}
