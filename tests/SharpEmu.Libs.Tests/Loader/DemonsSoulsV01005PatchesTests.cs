// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.Core.Loader;
using SharpEmu.Core.Memory;
using SharpEmu.Libs.Kernel;
using Xunit;

namespace SharpEmu.Libs.Tests.Loader;

/// <summary>
/// The Demon's Souls v01.005.000 site tables: the display sizes (both strategies, the scene cap,
/// the image-scale redirect) and the idle job-worker nap, picked by verifying the build's bytes
/// beside v01.004.000. <see cref="EveryV01005SiteVerifiesOnTheRealExecutable"/> checks them
/// against the real executable when <c>SHARPEMU_DS_V01005_ELF</c> names it flattened
/// (<c>tools/re/fself2elf.py</c>); without it that test does nothing.
/// </summary>
[Collection("TitleDisplayPatchEnvironment")]
public sealed class DemonsSoulsV01005PatchesTests
{
    private const string TitleId = "PPSA01342";
    private const ulong Stub = 0x6FFF_FFFF_0000UL;
    private static readonly TitleDisplayPatches.Build Build = TitleDisplayPatches.DemonsSoulsV01005;
    private static readonly TitleDisplayPatches.Build[] Builds = [TitleDisplayPatches.DemonsSoulsV01004, Build];

    [Fact]
    public void TheBuildsAreTriedInOrderAndNoV01005SitesOverlap()
    {
        // v01.005 is applied for the all-sites rewrite; its mode profile is held back (the scene
        // comes out black), so the applied build carries none. See DemonsSoulsBuilds.
        var builds = TitleDisplayPatches.BuildsFor(TitleId)!;
        Assert.Equal(new[] { "v01.004.000", "v01.005.000" }, builds.Select(build => build.Name));
        Assert.Same(TitleDisplayPatches.DemonsSoulsV01004, builds[0]);
        Assert.Same(Build.Sites, builds[1].Sites);
        Assert.Same(Build.ImageScaleSites, builds[1].ImageScaleSites);
        Assert.Null(builds[1].Modes);
        Assert.NotNull(Build.Modes);
        Assert.Equal("v01.005.000", Build.Name);
        Assert.Null(TitleDisplayPatches.BuildsFor("PPSA00000"));

        // v01.004 keeps its tables: the old accessors still return them.
        Assert.Same(TitleDisplayPatches.DemonsSoulsV01004.Sites, TitleDisplayPatches.SitesFor(TitleId));
        Assert.Contains(TitleDisplayPatches.SitesFor(TitleId)!, site => site.Offset == 0x94535C);

        var spans = Build.Sites.Select(site => (site.Offset, Length: Width(site.Slot)))
            .Concat(Build.ImageScaleSites!.Select(site => (site.Offset, Length: site.Old.Length)))
            .OrderBy(span => span.Offset)
            .ToList();
        for (var index = 1; index < spans.Count; index++)
        {
            Assert.True(spans[index - 1].Offset + (ulong)spans[index - 1].Length <= spans[index].Offset,
                $"0x{spans[index - 1].Offset:X} overlaps 0x{spans[index].Offset:X}");
        }

        // Every 4K output, the three internal sizes of modes 3, 4 and 5, the floats and canvas.
        Assert.Equal(39, Build.Sites.Count);
        Assert.Equal(3, Build.Sites.Count(site => site.Role == TitleDisplayPatches.Role.Internal && site.OldWidth == 2688 &&
            site.Slot is TitleDisplayPatches.Slot.Width or TitleDisplayPatches.Slot.WidthHeight));
    }

    [Fact]
    public void TheDefaultApplyRewritesAV01005ExecutableAndLeavesItUntouchedInDisplayMode()
    {
        using var image = TestImage.For(Build.Sites.Select(site => site.Offset).Max());
        image.WriteOriginal(Build);
        var before = image.Read(0, (int)Build.Sites.Select(site => site.Offset).Max() + 8);

        // The mode profile is held back: nothing of it is written, anywhere in the image.
        WithStrategy("mode", () => Assert.False(TitleDisplayPatches.Apply(image.Memory, image.Headers, image.Base, TitleId, 1920, 1080)));
        Assert.Equal(before, image.Read(0, before.Length));

        WithStrategy(null, () => Assert.True(TitleDisplayPatches.Apply(image.Memory, image.Headers, image.Base, TitleId, 1920, 1080)));
        foreach (var site in Build.Sites)
        {
            Assert.Equal(Encode(site, 1920, 1080), image.Read(site.Offset, Width(site.Slot)));
        }
    }

    [Fact]
    public void AHeldBackV01005ModeProfileIsNamedAndAnAppliedOrUnknownBuildIsNot()
    {
        using var image = TestImage.For(Build.Sites.Select(site => site.Offset).Max());
        image.WriteOriginal(Build);
        var applied = TitleDisplayPatches.BuildsFor(TitleId)!;
        const TitleDisplayPatches.Strategy Mode = TitleDisplayPatches.Strategy.DisplayMode;

        Assert.Same(Build, TitleDisplayPatches.HeldBackMatch(image.Memory, image.Base, TitleId, applied, Mode, 1920, 1080, null));

        // The all-sites rewrite is applied, so nothing is held back for it; with only v01.004
        // applied the same executable is a held-back build under either strategy.
        Assert.Null(TitleDisplayPatches.HeldBackMatch(
            image.Memory, image.Base, TitleId, applied, TitleDisplayPatches.Strategy.AllSites, 1920, 1080, null));
        TitleDisplayPatches.Build[] onlyV01004 = [TitleDisplayPatches.DemonsSoulsV01004];
        Assert.Same(Build, TitleDisplayPatches.HeldBackMatch(
            image.Memory, image.Base, TitleId, onlyV01004, TitleDisplayPatches.Strategy.AllSites, 1920, 1080, null));
        Assert.Null(TitleDisplayPatches.HeldBackMatch(image.Memory, image.Base, TitleId, Builds, Mode, 1920, 1080, null));
        Assert.Null(TitleDisplayPatches.HeldBackMatch(image.Memory, image.Base, "PPSA00000", applied, Mode, 1920, 1080, null));

        var offset = Build.Modes!.DefaultModeSites[0];
        var bytes = image.Read(offset, 1);
        bytes[0] ^= 0xFF;
        image.Write(offset, bytes);
        Assert.Null(TitleDisplayPatches.HeldBackMatch(image.Memory, image.Base, TitleId, applied, Mode, 1920, 1080, null));
    }

    [Fact]
    public void AllSitesAt1080pPicksV01005AndRewritesEverySite()
    {
        using var image = TestImage.For(Build.Sites.Select(site => site.Offset).Max());
        image.WriteOriginal(Build);
        WithStrategy(null, () => Assert.True(TitleDisplayPatches.Apply(image.Memory, image.Headers, image.Base, TitleId, 1920, 1080, Builds)));

        foreach (var site in Build.Sites)
        {
            Assert.Equal(Encode(site, 1920, 1080), image.Read(site.Offset, Width(site.Slot)));
        }

        foreach (var site in Build.ImageScaleSites!)
        {
            Assert.Equal(site.New, image.Read(site.Offset, site.New.Length));
        }

        // Applied once: the second pass finds no build and writes nothing.
        WithStrategy(null, () => Assert.False(TitleDisplayPatches.Apply(image.Memory, image.Headers, image.Base, TitleId, 1920, 1080, Builds)));
    }

    [Fact]
    public void OneDifferentByteRefusesTheWholeBuild()
    {
        using var image = TestImage.For(Build.Sites.Select(site => site.Offset).Max());
        image.WriteOriginal(Build);
        var odd = Build.Sites.Single(site => site.Offset == 0x258D2F4);
        image.Write(odd.Offset, Encode(odd, 3840, 2161));

        WithStrategy(null, () => Assert.False(TitleDisplayPatches.Apply(image.Memory, image.Headers, image.Base, TitleId, 1920, 1080, Builds)));
        WithStrategy("mode", () => Assert.True(TitleDisplayPatches.Apply(image.Memory, image.Headers, image.Base, TitleId, 1920, 1080, Builds)));

        // The all-sites refusal wrote nothing; the mode strategy never reads the canvas tables.
        foreach (var site in Build.Sites.Where(site => site.Offset != odd.Offset && !ModeOffsets().Contains(site.Offset)))
        {
            Assert.Equal(Encode(site, site.OldWidth, site.OldHeight), image.Read(site.Offset, Width(site.Slot)));
        }
    }

    [Fact]
    public void ASceneCapShrinksOnlyTheInternalSites()
    {
        var patches = TitleDisplayPatches.BuildPatchesFor(Build, TitleDisplayPatches.Strategy.AllSites, 1920, 1080, (1600, 900))!;
        foreach (var site in Build.Sites)
        {
            var patch = Assert.Single(patches, patch => patch.Offset == site.Offset);
            Assert.Equal(site.Role == TitleDisplayPatches.Role.Internal ? Encode(site, 1600, 900) : Encode(site, 1920, 1080), patch.New);
        }

        // A 1440p display keeps the 2560x1440 internal sizes and the 4K ones shrink to it.
        var at1440 = TitleDisplayPatches.BuildPatchesFor(Build, TitleDisplayPatches.Strategy.AllSites, 2560, 1440, null)!;
        Assert.DoesNotContain(at1440, patch => patch.Offset is 0x258D2C8 or 0x2413224 or 0x25A2690);
        Assert.Contains(at1440, patch => patch.Offset == 0x258D268 && patch.New.SequenceEqual(Le64(2560, 1440)));

        // A 4K display needs no patch, and so no image-scale redirect either.
        Assert.Empty(TitleDisplayPatches.BuildPatchesFor(Build, TitleDisplayPatches.Strategy.AllSites, 3840, 2160, null)!);
    }

    [Theory]
    [InlineData(1920u, 1080u, null, 1920u, 1080u)]
    [InlineData(2560u, 1440u, null, 1920u, 1080u)]
    [InlineData(1280u, 720u, null, 1280u, 720u)]
    [InlineData(1920u, 1080u, "900p", 1600u, 900u)]
    public void TheDisplayModeHoldsMode2AndPointsItsSceneAtItsOwnConstant(
        uint width, uint height, string? scene, uint sceneWidth, uint sceneHeight)
    {
        var profile = Build.Modes!;
        Assert.True(TitleDisplayPatches.TryParseSceneResolution(scene ?? "2160p", out var capWidth, out var capHeight));
        var patches = TitleDisplayPatches.BuildDisplayModePatches(profile, width, height, scene is null ? null : (capWidth, capHeight));

        foreach (var offset in profile.DefaultModeSites)
        {
            var patch = Assert.Single(patches, patch => patch.Offset == offset);
            Assert.Equal(Le32(3), patch.Old);
            Assert.Equal(Le32(2), patch.New);
        }

        Assert.Equal(6, profile.OverrideSites.Count);
        foreach (var site in profile.OverrideSites)
        {
            var patch = Assert.Single(patches, patch => patch.Offset == site.Offset);
            Assert.Equal(site.New.Length, patch.Old!.Length);
            Assert.Equal(0x45, patch.Old[^2]);
            Assert.Equal(0x0F, patch.New[0]);
            Assert.Equal(0x1F, patch.New[1]);
        }

        foreach (var site in profile.HdBufferSites)
        {
            Assert.Equal(Encode(site, 1920, 1080), Assert.Single(patches, patch => patch.Offset == site.Offset).New);
        }

        // Mode 2's case loads the 1920x1080 output and joins mode 1's case for the internal size.
        Assert.Equal(2, profile.HdSceneCodeSites!.Count);
        foreach (var (site, mode1) in profile.HdSceneCodeSites.Zip([0x8EEA63UL, 0x8EF5CDUL]))
        {
            var patch = Assert.Single(patches, patch => patch.Offset == site.Offset);
            Assert.Equal(new byte[] { 0xC5, 0xFB, 0x12, 0x0D }, patch.New[..4]);
            Assert.Equal(0x258D120UL, site.Offset + 8 + (ulong)(long)BinaryPrimitives.ReadInt32LittleEndian(patch.New.AsSpan(4)));
            Assert.Equal(0xEB, patch.New[8]);
            Assert.Equal(mode1, site.Offset + 10 + unchecked((ulong)(sbyte)patch.New[9]));
            Assert.Equal(new byte[] { 0x0F, 0x1F, 0x40, 0x00 }, patch.New[10..]);
            Assert.Equal(new byte[] { 0xC5, 0xFB, 0x12, 0x05 }, patch.Old![..4]);
            Assert.Equal(0x258D120UL, site.Offset + 8 + (ulong)(long)BinaryPrimitives.ReadInt32LittleEndian(patch.Old.AsSpan(4)));
        }

        // The constant mode 2 now reads takes the scene size in every run; the getter's mode-2
        // entries shrink only below the HD size.
        // (It holds mode 1's 1600x900, so a 900p scene leaves it as it is.)
        var sceneConstant = patches.Where(patch => patch.Offset == 0x258D178).Select(patch => patch.New).SingleOrDefault() ?? Le64(1600, 900);
        Assert.Equal(Le64(sceneWidth, sceneHeight), sceneConstant);
        var shrinks = sceneWidth != 1920 || sceneHeight != 1080;
        Assert.Equal(shrinks, patches.Any(patch => patch.Offset == 0x25A268C && patch.New.SequenceEqual(Le32(sceneWidth))));
        Assert.Equal(shrinks, patches.Any(patch => patch.Offset == 0x25A26A0 && patch.New.SequenceEqual(Le32(sceneHeight))));

        // The UI's canvas, the 4K literals, the getters and the 4K mode tables keep the title's values.
        var touched = Build.Sites.Select(site => site.Offset).Except(profile.HdBufferSites.Select(site => site.Offset));
        Assert.DoesNotContain(patches, patch => touched.Contains(patch.Offset));
        Assert.Empty(TitleDisplayPatches.BuildDisplayModePatches(profile, 3840, 2160));
    }

    [Fact]
    public void ApplyInDisplayModeWritesTheV01005Profile()
    {
        var profile = Build.Modes!;
        using var image = TestImage.For(Build.Sites.Select(site => site.Offset).Max());
        image.WriteOriginal(Build);
        WithStrategy("mode", () => Assert.True(TitleDisplayPatches.Apply(image.Memory, image.Headers, image.Base, TitleId, 1280, 720, Builds)));

        foreach (var offset in profile.DefaultModeSites)
        {
            Assert.Equal(Le32(2), image.Read(offset, 4));
        }

        foreach (var site in profile.OverrideSites.Concat(profile.HdSceneCodeSites!))
        {
            Assert.Equal(site.New, image.Read(site.Offset, site.New.Length));
        }

        Assert.Equal(Le64(1280, 720), image.Read(0x258D178, 8));
        Assert.Equal(Le32(1280), image.Read(0x25A268C, 4));
        Assert.Equal(Le32(720), image.Read(0x25A26A0, 4));
        Assert.Equal(Le64(1920, 1080), image.Read(0x258D120, 8));
        Assert.Equal(F32(3840), image.Read(0x258D36C, 4));
    }

    [Fact]
    public void TheImageScaleStandInJoinsTheV01005Ratio()
    {
        var sites = Build.ImageScaleSites!;
        var standIn = sites[0];
        Assert.Equal(0xDBA211UL, standIn.Offset);
        Assert.All(standIn.Old, value => Assert.Equal(0xCC, value));
        Assert.Equal(2160f, BinaryPrimitives.ReadSingleLittleEndian(standIn.New.AsSpan(1)));
        Assert.Equal(0xDBA205UL, standIn.Offset + (ulong)standIn.New.Length + unchecked((ulong)(sbyte)standIn.New[^1]));
        Assert.Equal(new[] { 0xE3F7F0UL, 0xE4355EUL, 0x1539208UL }, sites.Skip(1).Select(site => site.Offset));
        foreach (var call in sites.Skip(1))
        {
            Assert.Equal(0xDBA200UL, CallTarget(call.Offset, call.Old));
            Assert.Equal(standIn.Offset, CallTarget(call.Offset, call.New));
        }

        // v01.004's stand-in is byte for byte what it was.
        var old = TitleDisplayPatches.DemonsSoulsV01004.ImageScaleSites![0];
        Assert.Equal(Convert.FromHexString("B800000745C5F96EC0EBE9"), old.New);
    }

    [Fact]
    public void TheV01005NapFitsTheReportWithR15AndTheE10Slots()
    {
        var build = DemonsSoulsIdleNapPatch.V01005;
        var patches = DemonsSoulsIdleNapPatch.BuildPatches(build, 500_000, 250, Stub);

        // No report tail: the branch, the block and the three calls.
        Assert.Equal(5, patches.Count);
        Assert.All(patches, patch => Assert.Equal(patch.Old!.Length, patch.New.Length));
        var block = Find(patches, build.ReportBlock).New;
        Assert.True(block.Length <= 0x78);
        Assert.Equal(0x8211EEUL - 0x821176UL, (ulong)build.OriginalReportBlock.Length);

        var t3 = build.ReportBlock;
        Assert.Equal(t3, CallTarget(build.WaitTscCall, Find(patches, build.WaitTscCall).New));
        Assert.Equal(t3 + 36, CallTarget(build.ChooseJobCall, Find(patches, build.ChooseJobCall).New));
        Assert.Equal(t3 + 77, CallTarget(build.RunJobCall, Find(patches, build.RunJobCall).New));
        Assert.Equal(0x816D10UL, CallTarget(build.WaitTscCall, Find(patches, build.WaitTscCall).Old!));
        Assert.Equal(0x821220UL, CallTarget(build.ChooseJobCall, Find(patches, build.ChooseJobCall).Old!));
        Assert.Equal(0x821B90UL, CallTarget(build.RunJobCall, Find(patches, build.RunJobCall).Old!));

        // T3 measures from r15 (WaitForJobs' slot register), T1 loads it from [S+0xE10+8w].
        Assert.Equal(new byte[] { 0x4C, 0x29, 0xF8 }, block[6..9]);
        Assert.Equal(500_000, BinaryPrimitives.ReadInt32LittleEndian(block.AsSpan(11)));
        Assert.Equal(250, BinaryPrimitives.ReadInt32LittleEndian(block.AsSpan(18)));
        Assert.Equal(Stub, BinaryPrimitives.ReadUInt64LittleEndian(block.AsSpan(24)));
        Assert.Equal(new byte[] { 0x53, 0x41, 0x57 }, block[36..39]);
        Assert.Equal(Convert.FromHexString("4C8BBCC3100E0000"), block[57..65]);
        Assert.Equal(new byte[] { 0x59, 0x41, 0x5F, 0x5B, 0xC3 }, block[72..77]);

        // T2 stamps the slot at job end in the block itself.
        Assert.Equal(Convert.FromHexString("488983100E00005BC3"), block[^9..]);
        var branch = Find(patches, build.DeadlockBranch).New;
        Assert.Equal(0xE9, branch[0]);
        Assert.Equal(0x821202UL, build.DeadlockBranch + 5 + (ulong)BinaryPrimitives.ReadInt32LittleEndian(branch.AsSpan(1)));
        Assert.Equal(0x90, branch[5]);

        // A wake layout has no sites in this build.
        var layout = new DemonsSoulsIdleNapPatch.WakeLayout(0x800000000, 0x700000000, 1, 2, 3);
        Assert.Throws<ArgumentException>(() => DemonsSoulsIdleNapPatch.BuildPatches(build, 1, 1, 0, layout));
    }

    [Fact]
    public void TheV01004NapIsUnchanged()
    {
        Assert.Equal(
            DemonsSoulsIdleNapPatch.BuildPatches(500_000, 250, Stub).Select(patch => (patch.Offset, Convert.ToHexString(patch.New))),
            DemonsSoulsIdleNapPatch.BuildPatches(DemonsSoulsIdleNapPatch.V01004, 500_000, 250, Stub)
                .Select(patch => (patch.Offset, Convert.ToHexString(patch.New))));
        Assert.Equal(0x86EB49UL, DemonsSoulsIdleNapPatch.V01004.WaitTscCall);
    }

    [Fact]
    public void TheNapInstallsOnV01005AndNapsWhenWakeIsAsked()
    {
        var build = DemonsSoulsIdleNapPatch.V01005;
        using var image = TestImage.For(0x822000);
        var requested = new List<string>();
        ulong AddStub(string nid)
        {
            requested.Add(nid);
            return Stub;
        }

        Assert.False(DemonsSoulsIdleNapPatch.Apply(image.Memory, image.Headers, image.Base, TitleId, AddStub));
        foreach (var patch in DemonsSoulsIdleNapPatch.BuildPatches(build, 1, 1, 0))
        {
            image.Write(patch.Offset, patch.Old!);
        }

        // One differing byte in the report refuses the build.
        image.Write(build.ReportBlock + 0x40, [(byte)(build.OriginalReportBlock[0x40] ^ 0xFF)]);
        Assert.False(DemonsSoulsIdleNapPatch.Apply(image.Memory, image.Headers, image.Base, TitleId, AddStub));
        image.Write(build.ReportBlock + 0x40, [build.OriginalReportBlock[0x40]]);
        Assert.Empty(requested);

        var allocated = false;
        Assert.True(DemonsSoulsIdleNapPatch.Apply(image.Memory, image.Headers, image.Base, TitleId, AddStub, _ =>
        {
            allocated = true;
            return 0;
        }));
        Assert.False(allocated);
        Assert.Equal([IdleNapExports.Nid], requested);
        Assert.Equal(build.ReportBlock, CallTarget(build.WaitTscCall, image.Read(build.WaitTscCall, 5)));
        Assert.Equal(build.ReportBlock + 36, CallTarget(build.ChooseJobCall, image.Read(build.ChooseJobCall, 5)));
        Assert.False(DemonsSoulsIdleNapPatch.Apply(image.Memory, image.Headers, image.Base, TitleId, AddStub));
    }

    [Fact]
    public void EveryV01005SiteVerifiesOnTheRealExecutable()
    {
        var path = Environment.GetEnvironmentVariable("SHARPEMU_DS_V01005_ELF");
        if (string.IsNullOrEmpty(path))
        {
            return;
        }

        var elf = File.ReadAllBytes(path);
        foreach (var (strategy, width, height) in new[] { ((string?)null, 1920u, 1080u), ("mode", 1920u, 1080u), ("mode", 1280u, 720u) })
        {
            using var image = TestImage.FromElf(elf);
            var (memory, headers) = (image.Memory, image.Headers);
            var patches = TitleDisplayPatches.BuildPatchesFor(
                Build,
                strategy is null ? TitleDisplayPatches.Strategy.AllSites : TitleDisplayPatches.Strategy.DisplayMode,
                width,
                height,
                null)!;
            foreach (var patch in patches)
            {
                var current = new byte[patch.Old!.Length];
                Assert.True(memory.TryRead(image.Base + patch.Offset, current));
                Assert.True(current.AsSpan().SequenceEqual(patch.Old), $"0x{patch.Offset:X}: {Convert.ToHexString(current)}");
            }

            WithStrategy(strategy, () => Assert.True(
                TitleDisplayPatches.Apply(memory, headers, image.Base, TitleId, width, height, Builds)));
        }

        using var napImage = TestImage.FromElf(elf);
        Assert.True(DemonsSoulsIdleNapPatch.Apply(napImage.Memory, napImage.Headers, napImage.Base, TitleId, _ => Stub));
        var block = napImage.Read(DemonsSoulsIdleNapPatch.V01005.ReportBlock, 3);
        Assert.Equal(new byte[] { 0xE8, 0x95, 0x5B }, block);
    }

    private static HashSet<ulong> ModeOffsets()
    {
        var profile = Build.Modes!;
        return profile.HdBufferSites.Select(site => site.Offset).ToHashSet();
    }

    private static void WithStrategy(string? value, Action action)
    {
        var previous = Environment.GetEnvironmentVariable(TitleDisplayPatches.EnvironmentVariable);
        var previousScene = Environment.GetEnvironmentVariable(TitleDisplayPatches.SceneEnvironmentVariable);
        try
        {
            Environment.SetEnvironmentVariable(TitleDisplayPatches.EnvironmentVariable, value);
            Environment.SetEnvironmentVariable(TitleDisplayPatches.SceneEnvironmentVariable, null);
            action();
        }
        finally
        {
            Environment.SetEnvironmentVariable(TitleDisplayPatches.EnvironmentVariable, previous);
            Environment.SetEnvironmentVariable(TitleDisplayPatches.SceneEnvironmentVariable, previousScene);
        }
    }

    private static GuestBytePatcher.Patch Find(List<GuestBytePatcher.Patch> patches, ulong offset) =>
        Assert.Single(patches, patch => patch.Offset == offset);

    private static ulong CallTarget(ulong offset, byte[] call)
    {
        Assert.Equal(0xE8, call[0]);
        return offset + 5 + (ulong)(long)BinaryPrimitives.ReadInt32LittleEndian(call.AsSpan(1));
    }

    private static int Width(TitleDisplayPatches.Slot slot) => slot == TitleDisplayPatches.Slot.WidthHeight ? 8 : 4;

    private static byte[] Encode(TitleDisplayPatches.Site site, uint width, uint height) =>
        site.Slot switch
        {
            TitleDisplayPatches.Slot.Width => Le32(width),
            TitleDisplayPatches.Slot.Height => Le32(height),
            TitleDisplayPatches.Slot.WidthHeight => Le64(width, height),
            TitleDisplayPatches.Slot.WidthF32 => F32(width),
            _ => F32(height),
        };

    private static byte[] Le32(uint value)
    {
        var bytes = new byte[4];
        BinaryPrimitives.WriteUInt32LittleEndian(bytes, value);
        return bytes;
    }

    private static byte[] Le64(uint width, uint height)
    {
        var bytes = new byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(bytes, width | ((ulong)height << 32));
        return bytes;
    }

    private static byte[] F32(float value)
    {
        var bytes = new byte[4];
        BinaryPrimitives.WriteSingleLittleEndian(bytes, value);
        return bytes;
    }

    /// <summary>A zeroed image from offset 0 past <c>last</c>, with the build's original bytes written on request.</summary>
    private sealed class TestImage : IDisposable
    {
        private TestImage(PhysicalVirtualMemory memory, ulong imageBase, ProgramHeader[] headers)
        {
            Memory = memory;
            Base = imageBase;
            Headers = headers;
        }

        public PhysicalVirtualMemory Memory { get; }

        public ulong Base { get; }

        public ProgramHeader[] Headers { get; }

        public static TestImage For(ulong last)
        {
            var size = (last + 0x10000) & ~0xFFFFUL;
            var memory = new PhysicalVirtualMemory();
            Assert.True(memory.TryAllocateAtOrAbove(0x200000000UL, size, executable: false, 0x4000, out var imageBase));
            return new TestImage(memory, imageBase, [GuestBytePatcherTests.CreateLoad(0, size)]);
        }

        // The ELF's load segments copied into one writable region at their virtual addresses.
        public static TestImage FromElf(byte[] elf)
        {
            var (_, headers) = LoaderScanHarnessTests.Load(elf);
            var loads = headers.Where(header => header.HeaderType == ProgramHeaderType.Load && header.MemorySize != 0).ToArray();
            var size = (loads.Max(header => header.VirtualAddress + header.MemorySize) + 0xFFFF) & ~0xFFFFUL;
            var memory = new PhysicalVirtualMemory();
            Assert.True(memory.TryAllocateAtOrAbove(0x200000000UL, size, executable: false, 0x4000, out var imageBase));
            foreach (var header in loads)
            {
                var length = (int)Math.Min(header.FileSize, (ulong)Math.Max(0, elf.Length - (long)header.Offset));
                Assert.True(memory.TryWrite(imageBase + header.VirtualAddress, elf.AsSpan(checked((int)header.Offset), length)));
            }

            return new TestImage(memory, imageBase, [GuestBytePatcherTests.CreateLoad(0, size)]);
        }

        public void WriteOriginal(TitleDisplayPatches.Build build)
        {
            foreach (var site in build.Sites.Concat(build.Modes!.HdInternalSites).Concat(build.Modes.HdBufferSites))
            {
                Write(site.Offset, Encode(site, site.OldWidth, site.OldHeight));
            }

            foreach (var site in build.ImageScaleSites!.Concat(build.Modes.OverrideSites).Concat(build.Modes.HdSceneCodeSites!))
            {
                Write(site.Offset, site.Old);
            }

            foreach (var offset in build.Modes.DefaultModeSites)
            {
                Write(offset, Le32(build.Modes.OldDefaultMode));
            }

            // The constant mode 2 reads for its output, which no strategy writes.
            Write(0x258D120, Le64(1920, 1080));
        }

        public void Write(ulong offset, byte[] bytes) => Assert.True(Memory.TryWrite(Base + offset, bytes));

        public byte[] Read(ulong offset, int length)
        {
            var bytes = new byte[length];
            Assert.True(Memory.TryRead(Base + offset, bytes));
            return bytes;
        }

        public void Dispose() => Memory.Dispose();
    }
}
