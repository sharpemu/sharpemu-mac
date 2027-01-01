// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests.Resources;

// An indirect image table's candidates after the root's slot are laid out by their descriptors' specialized properties,
// not by the order keys named them (ResourceMaterializer.CanonicalizeCandidateOrder), so the same textures named in
// another order lay out (and specialize) the same, and every key still reads its own texture.
public sealed class IndirectCandidateOrderTests
{
    private static DescriptorWords Image(uint type, uint format, uint address)
    {
        var words = new uint[8];
        words[0] = address;
        words[1] = format << 20;
        words[3] = (type << 28) | 0xFAC;
        return new DescriptorWords(words);
    }

    private static readonly DescriptorWords Root = Image(9, 4, 0x100);
    private static readonly DescriptorWords Colour = Image(9, 10, 0x200);
    private static readonly DescriptorWords Depth = Image(13, 4, 0x300);
    private static readonly DescriptorWords Volume = Image(10, 10, 0x400);

    private static ResourceMaterializer.IndirectImageTable Table(DescriptorWords[] candidates, uint[] keys, uint[] map)
    {
        var table = new ResourceMaterializer.IndirectImageTable { Descriptors = [Root, .. candidates] };
        table.Keys.AddRange(keys);
        table.Candidates.AddRange(map);
        return table;
    }

    private static DescriptorWords[] ReadByKey(ResourceMaterializer.IndirectImageTable table) =>
        [.. table.Candidates.Select(candidate => table.Descriptors[(int)candidate])];

    [Fact]
    public void TheSameCandidatesNamedInAnotherOrderLayOutTheSameAndEveryKeyKeepsItsTexture()
    {
        // Keys 1..4 name the root, colour, depth and volume textures; the second table met them in another order.
        var first = Table([Colour, Depth, Volume], [1, 2, 3, 4], [0, 1, 2, 3]);
        var second = Table([Volume, Depth, Colour], [1, 2, 3, 4], [0, 3, 2, 1]);
        var before = ReadByKey(first);
        Assert.Equal(before, ReadByKey(second));

        ResourceMaterializer.CanonicalizeCandidateOrder(first);
        ResourceMaterializer.CanonicalizeCandidateOrder(second);

        Assert.Equal(first.Descriptors, second.Descriptors);
        Assert.Equal(Root, first.Descriptors[0]);
        Assert.Equal(before, ReadByKey(first));
        Assert.Equal(before, ReadByKey(second));
        // Laid out again, nothing moves.
        var laidOut = first.Descriptors.ToArray();
        ResourceMaterializer.CanonicalizeCandidateOrder(first);
        Assert.Equal(laidOut, first.Descriptors);
    }

    // A null T# keeps the type and format bits it carries, but specializes as no texture: it sorts after every real
    // candidate, so a table naming fewer textures differs from a fuller one only in trailing null slots.
    [Fact]
    public void NullCandidatesGoLastWhateverTypeTheyCarry()
    {
        var nullDepth = Image(13, 4, 0);
        var first = Table([nullDepth, Depth, Colour], [1, 2, 3, 4], [0, 1, 2, 3]);
        var second = Table([Depth, Colour, nullDepth], [1, 2, 3, 4], [0, 1, 2, 3]);
        ResourceMaterializer.CanonicalizeCandidateOrder(first);
        ResourceMaterializer.CanonicalizeCandidateOrder(second);
        Assert.Equal([Root, Colour, Depth, nullDepth], first.Descriptors);
        Assert.Equal(first.Descriptors, second.Descriptors);
    }

    // A texture a compare access tests natively (a depth-equivalent format, one level, 2D or 2D array) goes before one it
    // would test in the shader, whatever order the keys named them in.
    [Fact]
    public void NativeCompareCandidatesGoBeforeShaderCompareOnes()
    {
        var depth = Image(GuestImageFormat.ImageType2DArray, GuestImageFormat.Format32Float, 0x500);
        var colour = Image(GuestImageFormat.ImageType2D, 10, 0x600);
        var first = Table([colour, depth], [1, 2, 3], [0, 1, 2]);
        var second = Table([depth, colour], [1, 2, 3], [0, 2, 1]);
        ResourceMaterializer.CanonicalizeCandidateOrder(first);
        ResourceMaterializer.CanonicalizeCandidateOrder(second);
        Assert.Equal([Root, depth, colour], first.Descriptors);
        Assert.Equal(first.Descriptors, second.Descriptors);
    }

    // A loop-selected table, fitted already (FitSharedImageTables), is laid out the same way: its size stays, its
    // candidates are sorted and every key keeps its texture.
    [Fact]
    public void ASharedTableIsSortedToo()
    {
        var table = Table([Volume, Colour], [1, 2, 3], [0, 1, 2]);
        table.Shared = true;
        var before = ReadByKey(table);
        ResourceMaterializer.CanonicalizeCandidateOrder(table);
        Assert.Equal([Root, Colour, Volume], table.Descriptors);
        Assert.Equal(before, ReadByKey(table));
    }

    // A plan the host pads (ShaderResourcePlan.PadsIndirectTables) binds its table at a power of two of candidates, the
    // rest null T#s after the named ones, and never shrinks it: a dispatch naming fewer textures lays out the same.
    [Fact]
    public void APaddedTableKeepsItsSizeAndPutsItsNullsLast()
    {
        var plan = ShaderResourcePlan.Extract(ResourceTrackerTests.IndirectImageProgram(false), ShaderStage.Compute, Hash, 0, 64);
        plan.PadsIndirectTables = true;
        uint[] userData = [0x1000, 224 << 16, 2, 0, 0x2000, 16 << 16, 4, 0, 7];
        var memory = ResourceTrackerTests.LinearMemory();
        var descriptor = ResourceTrackerTests.ImageDescriptor();
        ResourceTrackerTests.WriteImage(memory, 0x2000, descriptor);
        ResourceTrackerTests.WriteImage(memory, 0x2020, descriptor);
        memory.At(0x2020) ^= 1;
        // The selector's second key names the second texture.
        memory.At(0x1000 + 36) = 1;
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        Assert.True(ResourceMaterializer.Materialize(plan, Inputs(userData, readCleanMemory: memory.Read), ref snapshot, ref specialization));
        Assert.Equal(ResourceMaterializer.MinIndirectTableCandidates, snapshot.Images.Length);
        Assert.Equal(descriptor[0], snapshot.Images[0][0]);
        Assert.Equal(descriptor[0] ^ 1, snapshot.Images[1][0]);
        Assert.All(snapshot.Images[2..], words => Assert.All(words, word => Assert.Equal(0u, word)));
        var padded = specialization;

        // One texture named: the same layout, its other slots null.
        ResourceTrackerTests.WriteImage(memory, 0x2020, descriptor);
        var fewer = new ResourceSnapshot();
        var fewerSpecialization = new ResourceSpecialization();
        Assert.True(ResourceMaterializer.Materialize(plan, Inputs(userData, readCleanMemory: memory.Read), ref fewer, ref fewerSpecialization));
        Assert.Equal(snapshot.Images.Length, fewer.Images.Length);
        Assert.Equal(padded.Images.Count, fewerSpecialization.Images.Count);
    }

    // A kept table none of whose records holds a texture any more: every slot is null, each read of it zero, in the program
    // the table had. Ghost of Tsushima's decal passes walk the decals in view, and for a moment none of the four there had
    // its texture; the table stayed a table, but no candidate gave it a class, and the failed dispatch ended the game. A
    // record can be zeros or words that are no T#.
    [Theory]
    [InlineData(0u)]
    [InlineData(0x1234_5678u)]
    public void AKeptTableWithoutATextureLeftReadsNull(uint word)
    {
        var plan = ShaderResourcePlan.Extract(ResourceTrackerTests.IndirectImageProgram(false), ShaderStage.Compute, Hash, 0, 64);
        plan.PadsIndirectTables = true;
        uint[] userData = [0x1000, 224 << 16, 2, 0, 0x2000, 16 << 16, 4, 0, 7];
        var memory = ResourceTrackerTests.LinearMemory();
        var descriptor = ResourceTrackerTests.ImageDescriptor();
        ResourceTrackerTests.WriteImage(memory, 0x2000, descriptor);
        ResourceTrackerTests.WriteImage(memory, 0x2020, descriptor);
        memory.At(0x2020) ^= 1;
        memory.At(0x1000 + 36) = 1;
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        Assert.True(ResourceMaterializer.Materialize(plan, Inputs(userData, readCleanMemory: memory.Read), ref snapshot, ref specialization));

        // Type 0 in word 3 (its top four bits) is no texture, whatever the other words hold.
        uint[] none = [word, word, word, word & 0x0FFF_FFFF, 0, 0, 0, 0];
        ResourceTrackerTests.WriteImage(memory, 0x2000, none);
        ResourceTrackerTests.WriteImage(memory, 0x2020, none);
        var gone = new ResourceSnapshot();
        var goneSpecialization = new ResourceSpecialization();
        Assert.True(ResourceMaterializer.Materialize(plan, Inputs(userData, readCleanMemory: memory.Read), ref gone, ref goneSpecialization,
            out var failure), $"materialize {failure}");
        Assert.Equal(snapshot.Images.Length, gone.Images.Length);
        Assert.All(gone.Images, words => Assert.All(words, value => Assert.Equal(0u, value)));
        Assert.Equal(specialization.Images, goneSpecialization.Images);
    }

    // A table that names IndexedTableCandidates or more goes straight to LargeTableCandidates (within the candidate limit).
    [Fact]
    public void ALargeTableStartsAtTheLargeSize()
    {
        var plan = ShaderResourcePlan.Extract(ResourceTrackerTests.IndirectImageProgram(false), ShaderStage.Compute, Hash, 0, 64);
        plan.PadsIndirectTables = true;
        var table = new ResourceMaterializer.IndirectImageTable { Resource = 0 };
        for (var index = 0; index < ResourceMaterializer.IndexedTableCandidates; index++)
        {
            table.Descriptors.Add(Image(9, 10, 0x1000 + (uint)index * 0x100));
        }

        ResourceMaterializer.PadIndirectTable(plan, table);
        Assert.Equal(Math.Min(ResourceMaterializer.LargeTableCandidates, ShaderResourceInfo.IndirectImageCandidateLimit(plan.BindlessHeap)),
            table.Descriptors.Count);
    }

    // A depth-compare table emulates the compare for all its candidates, null ones included, when any of them needs it.
    [Fact]
    public void ACompareTableEmulatesForEveryCandidateWhenOneNeedsIt()
    {
        var info = new ShaderResourceInfo();
        info.Images.Add(new ImageResource { DepthCompare = true });
        info.Images.Add(new ImageResource());
        var root = new ImageSpecialization { IndirectRoot = 0, MipCount = 1, EmulatedCompareFunction = -1 };
        List<ImageSpecialization> images =
        [
            root,
            new ImageSpecialization { MipCount = 1, IndirectRoot = DescriptorConstants.NoIndex, EmulatedCompareFunction = -1 },
            root with { EmulatedCompareFunction = 3 },
            root,
        ];
        ResourceMaterializer.UniformTableCompareEmulation(info, images);
        Assert.Equal(3, images[0].EmulatedCompareFunction);
        Assert.Equal(-1, images[1].EmulatedCompareFunction);
        Assert.Equal(3, images[2].EmulatedCompareFunction);
        Assert.Equal(3, images[3].EmulatedCompareFunction);

        // A table none of whose candidates needs it keeps native compares.
        List<ImageSpecialization> native = [root, root];
        ResourceMaterializer.UniformTableCompareEmulation(info, native);
        Assert.All(native, image => Assert.Equal(-1, image.EmulatedCompareFunction));
    }
}
