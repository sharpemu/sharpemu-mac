// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The scene kit's own-memory rig (SceneRig with ownMemory): a block at an address range no other rig uses, registered in the guest
/// GPU memory registry as the emulator's memory manager would, whose sub-ranges a scene unmaps and maps. And what a mapping added
/// mid-run must give the next draw or dispatch: Metal's device-address table is rebuilt from the registry's mapped spans
/// (MetalRenderHost.Descriptors.cs UploadDeviceAddressTable, rebuilt whenever GuestGpuMemory.SpanVersion moves), so a pointer into
/// the new mapping is dereferenced by the next dispatch and a buffer or texture bound there is read by it.
/// </summary>
public sealed class OwnMemorySceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Rgba8 = 56;
    private const ulong Mebibyte = 0x10_0000;

    // image_sample_l of the T# in s[0:7] with the S# in s[8:11] at the interpolated (u, v), lod s12 (TextureSceneTests).
    private static readonly uint[] SampleL =
    [
        0xBEFC0310,                // s_mov_b32 m0, s16
        0xC8080000,                // v_interp_p1_f32_e32 v2, v0, attr0.x
        0xC8090001,                // v_interp_p2_f32_e32 v2, v1, attr0.x
        0xC80C0100,                // v_interp_p1_f32_e32 v3, v0, attr0.y
        0xC80D0101,                // v_interp_p2_f32_e32 v3, v1, attr0.y
        0x7E08020C,                // v_mov_b32_e32 v4, s12
        0xF0900F08, 0x00400802,    // image_sample_l v[8:11], v[2:4], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF800180F, 0x0B0A0908,    // exp mrt0 v8, v9, v10, v11 done vm
        0xBF810000,                // s_endpgm
    ];

    private static SceneVertex[] Quad()
    {
        static SceneVertex V(float x, float y, float u, float v) => SceneVertex.At(x, y, 0.5f, u, v, 0, 1);
        return [V(-1, -1, 0, 1), V(1, -1, 1, 1), V(-1, 1, 0, 0), V(-1, 1, 0, 0), V(1, -1, 1, 1), V(1, 1, 1, 0)];
    }

    private static float[] Draw(SceneRig rig, uint[] texture, float lod = 0)
    {
        var target = rig.ColorTarget(8, 8, 16, 0xFF);
        var state = new SceneState(8, 8).ColorTarget(0, target, 8, 8, format: 14, numberType: 7);
        uint[] userData = [.. texture, .. Descriptors.Sampler(), SceneState.F(lod), 0, 0, 0];
        rig.Submit(rig.DrawMesh(new ScenePm4(), state, Quad(), SampleL, userData));
        return MemoryMarshal.Cast<byte, float>(rig.ReadImage(target, 8, 8, 16)).ToArray();
    }

    private static uint[] Vsharp(ulong address, uint records) => Descriptors.Buffer(address, 4, records, 20);

    [Fact]
    public void AnOwnMemoryRigMapsAndUnmapsSubRangesAndLeavesTheSharedBlockAlone()
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        var hole = rig.Memory.Origin + (4 * Mebibyte);
        rig.Memory.Write32(hole, 0x1234);
        Assert.Equal(0x2000UL, rig.Host.ClampMappedSize(hole, 0x2000));
        rig.UnmapRange(hole, Mebibyte);
        // The part of a range before the hole is all a binding may take.
        Assert.Equal(0x100UL, rig.Host.ClampMappedSize(hole - 0x100, 0x2000));
        Assert.False(rig.Memory.CanRead(hole, 4));
        Assert.False(rig.Memory.CanRead(hole + Mebibyte - 4, 8));
        Assert.True(rig.Memory.CanRead(hole - 4, 4));
        Assert.True(rig.Memory.CanRead(hole + Mebibyte, 4));
        Assert.Throws<InvalidOperationException>(() => rig.Memory.Write32(hole, 1));
        rig.MapRange(hole, Mebibyte);
        Assert.True(rig.Memory.CanRead(hole, 4));
        // The bytes it held are back.
        Assert.Equal(0x1234u, BitConverter.ToUInt32(rig.Memory.ReadRaw(hole, 4)));
        Assert.Empty(rig.Memory.UnmappedRanges);

        // A rig without its own memory keeps the shared block at its fixed base, whole, whatever this rig unmapped.
        using var other = CreateRig();
        Assert.NotNull(other);
        Assert.False(other.OwnsMemory);
        Assert.Equal(SceneMemory.Base, other.Memory.Origin);
        Assert.NotEqual(other.Memory.Origin, rig.Memory.Origin);
        Assert.True(other.Memory.CanRead(SceneMemory.Base, SceneMemory.Size));
    }

    // global_load_dword / global_store_dword through the guest pointer in user data s[0:1]; results to the V# in s[4:7].
    private static void RunGlobalLoadStore(SceneRig rig, ulong data, ulong returned, uint threads)
    {
        var pm4 = new ScenePm4();
        var state = new SceneState(1, 1);
        state.Context.Clear();
        state.Uconfig.Clear();
        state.ComputeShader(rig.Program(ComputeScenePrograms.GlobalLoadStore), 64, 1, 1,
            [Descriptors.Lo(data), Descriptors.Hi(data), 0, 0, .. Vsharp(returned, threads)], true, false, false, 0, 0);
        state.Emit(pm4);
        pm4.DispatchDirect(threads / 64, 1, 1);
        rig.Submit(pm4);
    }

    /// <summary>
    /// A pointer into a range that was unmapped when the table was built reads zero; mapped mid-run, the next dispatch reads
    /// the bytes and its stores land. The mapping lies in a granule nothing else the scene binds lies in, and the rig's reach
    /// profile starts empty, so the granule is reached only through the dispatch's own evaluated range
    /// (MetalRenderHost.NameDeviceAddressRangeReach): a window the command buffer did not name would read zero and drop
    /// the stores. No lookup may report a miss.
    /// </summary>
    [Fact]
    public void AGuestPointerIntoAMappingAddedMidRunIsReadByTheNextDispatch()
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        const uint threads = 128;
        // Past the first two 32 MiB granules of the rig's block; the returned words are allocated at its start.
        var region = rig.Memory.Origin + (64 * Mebibyte);
        var returned = rig.Memory.Allocate(threads * 4, 256);
        var data = region + 0x10000;
        // The words sit in the block before it is unmapped: a table that covered the range would read them.
        rig.Memory.Write<uint>(data, Enumerable.Range(0, 512).Select(i => (uint)i * 3 + 7).ToArray());
        rig.UnmapRange(region, Mebibyte);

        rig.Memory.Write<uint>(returned, Enumerable.Repeat(0xFFFFFFFFu, (int)threads).ToArray());
        RunGlobalLoadStore(rig, data, returned, threads);
        Assert.Empty(rig.Fatals);
        // The load of an unmapped page reads zero (+1000 added by the program).
        Assert.All(rig.Read<uint>(returned, (int)threads), value => Assert.Equal(1000u, value));

        rig.MapRange(region, Mebibyte);
        Assert.Equal(7u, rig.Read<uint>(data, 1)[0]);
        rig.Memory.Write<uint>(returned, Enumerable.Repeat(0xFFFFFFFFu, (int)threads).ToArray());
        RunGlobalLoadStore(rig, data, returned, threads);
        Assert.Empty(rig.Fatals);
        var loaded = rig.Read<uint>(returned, (int)threads);
        var stored = rig.Read<uint>(data + 1024, (int)threads);
        for (var index = 0; index < threads; index++)
        {
            Assert.Equal((uint)(index * 3 + 7) + 1000, loaded[index]);
            Assert.Equal((uint)(index * 3 + 7) + 1000, stored[index]);
        }

        var perf = rig.Host.DescribeDeviceAddressReachCounters();
        Output.WriteLine(perf);
        Assert.Contains(" da_misses=0 ", perf);
        Assert.DoesNotContain(" da_range_learned=0 ", perf);
    }

    /// <summary>
    /// SHARPEMU_METAL_V2_DA_SKIP_UNTOUCHED: a granule in the title's reach profile that not one page of exists yet is not
    /// named for a device-address program whose evaluated ranges do not reach it, so naming makes no zero pages there (with
    /// the switch off the same dispatch wires the granule and faults every page of it in). A dispatch whose range then
    /// reaches the still-untouched granule names it and reads its zeros, and its stores land.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AnUntouchedReachGranuleIsNamedOnlyWhenARangeReachesIt(bool skip)
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        const uint threads = 128;
        const ulong granule = 32 * Mebibyte;
        // Granule 1 of the rig's block (32-64 MiB) is in the reach profile; nothing has touched it.
        Directory.CreateDirectory(rig.Host.ReachProfileDirectory!);
        File.WriteAllText(Path.Combine(rig.Host.ReachProfileDirectory!, "device-address-reach-v3.txt"), "granule_bits=25\n1\n");
        rig.Host.SkipUntouchedReach = skip;
        var (aliasBase, _) = rig.Memory.BackingAliasRange;
        Assert.Equal(granule, AbsentBytes(aliasBase + granule, granule));

        // A dispatch over granule 0 only.
        var returned = rig.Memory.Allocate(threads * 4, 256);
        var data = rig.Memory.Origin + (4 * Mebibyte);
        rig.Memory.Write<uint>(data, Enumerable.Range(0, 512).Select(i => (uint)i * 3 + 7).ToArray());
        RunGlobalLoadStore(rig, data, returned, threads);
        Assert.Empty(rig.Fatals);
        Assert.Equal(Enumerable.Range(0, (int)threads).Select(i => (uint)i * 3 + 7 + 1000).ToArray(), rig.Read<uint>(returned, (int)threads));
        var perf = rig.Host.DescribeDeviceAddressReachCounters();
        Output.WriteLine(perf);
        if (skip)
        {
            Assert.Contains(" da_untouched_skipped_mb=32 ", perf);
            Assert.Equal(granule, AbsentBytes(aliasBase + granule, granule));
        }
        else
        {
            Assert.Contains(" da_untouched_skipped_mb=0 ", perf);
            // Naming the granule wired it: every page was made.
            Assert.Equal(0UL, AbsentBytes(aliasBase + granule, granule));
        }

        // A dispatch whose range lies in granule 1: named, its zeros read, its stores land.
        var inside = rig.Memory.Origin + granule + Mebibyte;
        rig.Memory.Write<uint>(returned, Enumerable.Repeat(0xFFFFFFFFu, (int)threads).ToArray());
        RunGlobalLoadStore(rig, inside, returned, threads);
        Assert.Empty(rig.Fatals);
        Assert.All(rig.Read<uint>(returned, (int)threads), value => Assert.Equal(1000u, value));
        Assert.All(rig.Read<uint>(inside + 1024, (int)threads), value => Assert.Equal(1000u, value));
        perf = rig.Host.DescribeDeviceAddressReachCounters();
        Output.WriteLine(perf);
        Assert.Contains(" da_misses=0 ", perf);
    }

    /// <summary>
    /// SHARPEMU_METAL_V2_DA_SKIP_UNTOUCHED: a program that may store where no evaluated range says could land a store in
    /// any reach granule, so its submission names the whole reach, untouched granules included.
    /// </summary>
    [Fact]
    public void AProgramThatMayStoreOutsideItsRangesNamesTheWholeReach()
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        const uint threads = 128;
        const ulong granule = 32 * Mebibyte;
        Directory.CreateDirectory(rig.Host.ReachProfileDirectory!);
        File.WriteAllText(Path.Combine(rig.Host.ReachProfileDirectory!, "device-address-reach-v3.txt"), "granule_bits=25\n1\n");
        rig.Host.SkipUntouchedReach = true;
        rig.Host.TreatDeviceAddressStoresAsUnboundedForTests = true;
        var (aliasBase, _) = rig.Memory.BackingAliasRange;

        var returned = rig.Memory.Allocate(threads * 4, 256);
        var data = rig.Memory.Origin + (4 * Mebibyte);
        rig.Memory.Write<uint>(data, Enumerable.Range(0, 512).Select(i => (uint)i * 3 + 7).ToArray());
        RunGlobalLoadStore(rig, data, returned, threads);
        Assert.Empty(rig.Fatals);
        Assert.Equal(Enumerable.Range(0, (int)threads).Select(i => (uint)i * 3 + 7 + 1000).ToArray(), rig.Read<uint>(returned, (int)threads));
        var perf = rig.Host.DescribeDeviceAddressReachCounters();
        Output.WriteLine(perf);
        Assert.Contains(" da_whole_reach=1 ", perf);
        // Settled once without the granule, then again with it: the untouched granule was named after all.
        Assert.Equal(0UL, AbsentBytes(aliasBase + granule, granule));
    }

    [System.Runtime.InteropServices.DllImport("libc", EntryPoint = "mincore")]
    private static extern unsafe int MinCore(nint address, nuint length, byte* vector);

    // Bytes of [address, address + size) with no page anywhere (neither resident nor compressed).
    private static unsafe ulong AbsentBytes(ulong address, ulong size)
    {
        var page = (ulong)Environment.SystemPageSize;
        var vector = new byte[size / page];
        fixed (byte* bytes = vector)
        {
            Assert.Equal(0, MinCore((nint)address, (nuint)size, bytes));
        }

        return (ulong)vector.Count(disposition => (disposition & 0x21) == 0) * page;
    }

    /// <summary>A V# and a T# naming addresses inside a mapping added after the rig's first work are bound and read by the next dispatch and draw.</summary>
    [Fact]
    public void ABufferAndATextureInAMappingAddedMidRunAreUsedByTheNextDispatchAndDraw()
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        var region = rig.Memory.Origin + (8 * Mebibyte);
        rig.UnmapRange(region, 2 * Mebibyte);

        // Work before the mapping exists: the draw and the dispatch builds everything the later ones must rebuild.
        var early = rig.Memory.Allocate(0x10000, 0x10000);
        rig.Memory.Write<uint>(early, Enumerable.Repeat(0xFF2040C0u, 0x10000 / 4).ToArray());
        Assert.Equal(0xC0 / 255f, Draw(rig, Descriptors.Texture(early, Rgba8, 64, 64))[0], 0.01f);

        rig.MapRange(region, 2 * Mebibyte);
        var texture = region + 0x20000;
        rig.Memory.Write<uint>(texture, Enumerable.Repeat(0xFF10E030u, 0x10000 / 4).ToArray());
        var pixels = Draw(rig, Descriptors.Texture(texture, Rgba8, 64, 64));
        float[] expected = [0x30 / 255f, 0xE0 / 255f, 0x10 / 255f, 1f];
        for (var channel = 0; channel < 4; channel++)
        {
            Assert.True(MathF.Abs(pixels[channel] - expected[channel]) <= 0.5f / 255f, $"texture channel {channel} = {pixels[channel]}");
        }

        // A buffer in the new mapping, written by a dispatch through its V#.
        var output = region + 0x100000;
        rig.Memory.Write<uint>(output, new uint[64]);
        var pm4 = rig.Dispatch(new ScenePm4(), ScenePrograms.StoreGlobalId, Vsharp(output, 64), 1);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal(Enumerable.Range(0, 64).Select(index => (uint)(index ^ 0x5A5A)).ToArray(), rig.Read<uint>(output, 64));
    }
}
