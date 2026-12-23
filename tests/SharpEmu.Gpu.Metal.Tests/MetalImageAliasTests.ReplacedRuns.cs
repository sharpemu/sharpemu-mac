// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

// A writer that replaces every byte of its range takes the range from a GPU-written image without the image being
// written back, and a writeback of an image stale over some of its bytes writes around them
// (MetalImageCache.ReplacedRuns.cs). What reads the bytes afterwards sees what the PS5's memory would hold.
public sealed unsafe partial class MetalImageAliasTests
{
    // A GPU fill of a range, as MetalRenderHost.FillGuestMemory records one: the images are told before and after it.
    // The harness has finished everything recorded before the bytes are stored, so the store has the fill's order.
    private static void Fill(Rig rig, ulong offset, ulong size, byte value)
    {
        rig.Cache.PublishUnderGpuWrite(ImageAddress + offset, size);
        rig.Harness.Submit();
        rig.Harness.Begin();
        var bytes = new byte[size];
        Array.Fill(bytes, value);
        rig.WriteGuest(ImageAddress + offset, bytes);
        rig.Cache.InvalidateMemoryFromGpu(ImageAddress + offset, size);
    }

    private static byte[] FlushAndRead(Rig rig, ulong offset, ulong size)
    {
        rig.Cache.FlushGpuWrites(ImageAddress + offset, size, MetalWritebackCause.HostRead);
        rig.Harness.Submit();
        rig.Harness.Begin();
        return rig.ReadGuest(ImageAddress + offset, size);
    }

    // The large image is 64 linear rows of 256 bytes. A fill of whole rows leaves nothing to write back; one that cuts
    // rows writes back those rows alone. Either way the image keeps the rest in its texture and reads the fill back.
    [Theory]
    [InlineData(0x1000UL, 0x800UL)]
    [InlineData(0x1080UL, 0x800UL, 0x1000UL, 0x1800UL)]
    [InlineData(0x0UL, 0x400UL)]
    [InlineData(0x3C80UL, 0x380UL, 0x3C00UL)]
    public void AFillInsideAGpuWrittenImagePublishesOnlyTheRowsItCuts(ulong offset, ulong size, params ulong[] cutRows)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Cache.ReplacedRunsEnabled = true;
        var (image, written, stale) = GpuWrittenLarge(rig);
        var writebacks = rig.Cache.Counters.Writebacks;

        rig.Cache.PublishUnderGpuWrite(ImageAddress + offset, size);
        rig.Harness.Submit();
        rig.Harness.Begin();
        var published = (byte[])stale.Clone();
        foreach (var row in cutRows)
        {
            written.AsSpan((int)row, 0x100).CopyTo(published.AsSpan((int)row));
        }

        Assert.Equal(published, rig.ReadGuest(ImageAddress, LargeSize));
        // Whole rows need nothing published, so nothing had to be given up to avoid it.
        Assert.Equal(cutRows.Length == 0 ? 0 : 1, rig.Cache.ReplacedRuns.Runs);
        Assert.Equal(writebacks + cutRows.Length, rig.Cache.Counters.Writebacks);

        Fill(rig, offset, size, 0xEE);
        Assert.Equal(writebacks + cutRows.Length, rig.Cache.Counters.Writebacks);
        Assert.True(image.IsGpuModified);
        Assert.True(image.IsCpuDirty);

        var expected = (byte[])written.Clone();
        Array.Fill(expected, (byte)0xEE, (int)offset, (int)size);
        rig.Acquire(ImageAddress, LargeSide, ImageRole.Texture);
        Assert.Equal(expected, ReadTexture(rig, image));
        Assert.Equal(expected, FlushAndRead(rig, 0, LargeSize));
    }

    // Two fills apart from each other, and the image is read by the CPU before any draw samples it: the writeback goes
    // around both.
    [Fact]
    public void AWritebackAfterTwoFillsWritesAroundThem()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Cache.ReplacedRunsEnabled = true;
        rig.Cache.AliasRunSetsEnabled = true;
        var (image, written, _) = GpuWrittenLarge(rig);
        Fill(rig, 0x800, 0x200, 0xE1);
        Fill(rig, 0x2F40, 0x500, 0xE2);
        Assert.True(image.IsGpuModified);
        var uploads = rig.Cache.Counters.Uploads;

        var expected = (byte[])written.Clone();
        Array.Fill(expected, (byte)0xE1, 0x800, 0x200);
        Array.Fill(expected, (byte)0xE2, 0x2F40, 0x500);
        Assert.Equal(expected, FlushAndRead(rig, 0, LargeSize));
        Assert.Equal(uploads, rig.Cache.Counters.Uploads);
        Assert.True(rig.Cache.WritebacksAroundStale >= 1);
        Assert.False(image.IsGpuModified);
        rig.Acquire(ImageAddress, LargeSide, ImageRole.Texture);
        Assert.Equal(expected, ReadTexture(rig, image));
    }

    // A buffer binding a shader may write names a few bytes of an image that is stale elsewhere: the rows of the binding
    // go out, since the shader need not write all of it, and nothing else does.
    [Fact]
    public void AWrittenBindingOverAnImageStaleElsewherePublishesItsRowsAlone()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Cache.ReplacedRunsEnabled = true;
        rig.Cache.AliasRunSetsEnabled = true;
        var (image, written, _) = GpuWrittenLarge(rig);
        Fill(rig, 0x3000, 0x400, 0xE1);
        _ = rig.Cache.TakePartialTransfers();
        var counters = rig.Cache.Counters;

        rig.Cache.FlushGpuWrites(ImageAddress + 0x1010, 4, MetalWritebackCause.StorageDescriptor, written: true);
        rig.Harness.Submit();
        rig.Harness.Begin();
        Assert.Equal(written.AsSpan(0x1000, 0x100).ToArray(), rig.ReadGuest(ImageAddress + 0x1000, 0x100));
        rig.WriteGuest(ImageAddress + 0x1010, [1, 2, 3, 4]);
        rig.Cache.InvalidateMemoryFromGpu(ImageAddress + 0x1010, 4);

        Assert.True(image.IsGpuModified);
        Assert.Equal(counters.Uploads, rig.Cache.Counters.Uploads);
        Assert.Equal(1, rig.Cache.TakePartialTransfers().Writebacks);
        Assert.Equal(counters.Writebacks + 1, rig.Cache.Counters.Writebacks);
        var expected = (byte[])written.Clone();
        Array.Fill(expected, (byte)0xE1, 0x3000, 0x400);
        new byte[] { 1, 2, 3, 4 }.CopyTo(expected, 0x1010);
        rig.Acquire(ImageAddress, LargeSide, ImageRole.Texture);
        Assert.Equal(expected, ReadTexture(rig, image));
        Assert.Equal(expected, FlushAndRead(rig, 0, LargeSize));
    }

    private readonly record struct Surface(ulong Offset, uint Width, uint Height, bool Tiled = false)
    {
        // The fewest bytes a draw of part of it covers in both layouts: a row, or a row of 64 KiB tiles.
        public ulong Row => Tiled ? Width / 128 * 0x10000UL : Width * 4UL;

        public ulong Size => Tiled ? Row * (Height / 128) : Row * Height;

        public ImageRequest Request(ImageRole role)
        {
            if (!Tiled)
            {
                return Rig.Request(ImageAddress + Offset, Width, Height, role);
            }

            var description = Rig.TiledRequest(ImageAddress + Offset, Width).Description;
            description.Data = new GuestSpan(description.Data.Address, Size);
            description.Extent = new GpuExtent3D(Width, Height, 1);
            description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = Size, Pitch = description.Pitch, Height = Height };
            return new ImageRequest(description, Rig.Request(ImageAddress, Width, role).View, role);
        }
    }

    private const ulong TiledOffset = 0x20000;
    private const ulong SpaceSize = 0x80000;

    // Surfaces that share bytes, whole rows of one another, some past another's end; 64 KiB tiles likewise. All of a
    // kind have one row length: the cache keeps images of different ones apart on purpose (SameTexelLayout).
    private static readonly Surface[] LinearSurfaces =
    [
        new(0, 64, 64), new(0, 64, 16), new(0x1000, 64, 16), new(0x3000, 64, 16), new(0x1800, 64, 24),
        new(0x2000, 64, 64), new(0x3F00, 64, 8), new(0x2100, 64, 5),
    ];

    private static readonly Surface[] TiledSurfaces =
    [
        new(TiledOffset, 256, 256, Tiled: true), new(TiledOffset, 256, 128, Tiled: true),
        new(TiledOffset + 0x20000, 256, 128, Tiled: true), new(TiledOffset + 0x20000, 256, 256, Tiled: true),
    ];

    private enum Action { Draw, Sample, Fill, Write, BufferRead, CpuRead }

    // One step over a surface (its rows [First, First + Count)) or over bytes of the space.
    private readonly record struct Step(Action Action, Surface Surface, ulong First, ulong Count, ulong Offset, ulong Size, byte Seed)
    {
        public override string ToString() => Action switch
        {
            Action.Draw => $"draw 0x{Surface.Offset:X} {Surface.Width}x{Surface.Height} rows {First}+{Count} seed {Seed}",
            Action.Sample => $"sample 0x{Surface.Offset:X} {Surface.Width}x{Surface.Height}",
            _ => $"{Action} 0x{Offset:X}+0x{Size:X} seed {Seed}",
        };
    }

    private static List<Step> RandomSteps(int seed, int count, bool tiled)
    {
        var random = new Random(seed);
        var surfaces = tiled ? TiledSurfaces : LinearSurfaces;
        var (low, high) = tiled ? (TiledOffset, TiledOffset + 0x60000) : (0UL, 0x6000UL);
        var steps = new List<Step>();
        for (var index = 0; index < count; index++)
        {
            var surface = surfaces[random.Next(surfaces.Length)];
            var rows = surface.Size / surface.Row;
            // A draw of all of the surface, or of some of its rows: the others have to have been loaded.
            var whole = random.Next(2) == 0;
            var first = whole ? 0UL : (ulong)random.NextInt64((long)rows);
            var drawn = whole ? rows : (ulong)random.NextInt64((long)(rows - first)) + 1;
            // A range of its own: any words, or whole rows.
            var unit = random.Next(3) switch { 0 => 4UL, 1 => 0x100UL, _ => tiled ? 0x10000UL : 0x400UL };
            var offset = low + ((ulong)random.NextInt64((long)((high - low) / unit)) * unit);
            var size = Math.Min(high - offset, ((ulong)random.NextInt64((long)Math.Max(1, (high - low) / unit / 3)) + 1) * unit);
            var action = random.Next(10) switch
            {
                < 3 => Action.Draw,
                < 5 => Action.Sample,
                < 7 => Action.Fill,
                7 => Action.Write,
                8 => Action.BufferRead,
                _ => Action.CpuRead,
            };
            steps.Add(new Step(action, surface, first, drawn, offset, size, (byte)(index + 1)));
        }

        return steps;
    }

    // Draws, fills, written and read buffer bindings and CPU reads over surfaces that share bytes. `memory` is what one
    // memory holds when each of them stores into it in order; every read of the cache has to agree with it. Null when
    // they all did, else the first that did not.
    private static string? RunSteps(IReadOnlyList<Step> steps, bool replacedRuns, ref long replaced, ref long around)
    {
        using var rig = new Rig(Device.Value);
        rig.Cache.ReplacedRunsEnabled = replacedRuns;
        var memory = MetalTileOracle.Pattern((int)SpaceSize, 0x35);
        rig.WriteGuest(ImageAddress, memory);
        foreach (var step in steps)
        {
            var (offset, size) = (step.Offset, step.Size);
            string? wrong = null;
            switch (step.Action)
            {
                case Action.Draw:
                {
                    var surface = step.Surface;
                    var image = rig.Cache.GetImage(rig.Acquire(surface.Request(ImageRole.ColorTarget)));
                    var bytes = MetalTileOracle.Pattern((int)(step.Count * surface.Row), step.Seed);
                    Assert.True(rig.Harness.Transfer.EncodeGuestToTexture(
                        rig.Harness, image.Description, new SubresourceRange(0, 1, 0, 1),
                        new MetalGuestRange(rig.Harness.Buffer(bytes), 0, (ulong)bytes.Length, 0), default, image.Texture,
                        step.First * surface.Row, (ulong)bytes.Length));
                    rig.Harness.Submit();
                    rig.Harness.Begin();
                    bytes.CopyTo(memory, (int)(surface.Offset + (step.First * surface.Row)));
                    break;
                }
                case Action.Sample:
                {
                    var surface = step.Surface;
                    var image = rig.Cache.GetImage(rig.Acquire(surface.Request(ImageRole.Texture)));
                    wrong = Difference(memory.AsSpan((int)surface.Offset, (int)surface.Size), ReadTexture(rig, image));
                    break;
                }
                case Action.Fill:
                {
                    Fill(rig, offset, size, (byte)(0x80 | step.Seed));
                    Array.Fill(memory, (byte)(0x80 | step.Seed), (int)offset, (int)size);
                    break;
                }
                case Action.Write:
                {
                    // A shader binds the range written, reads it and stores into some of it.
                    rig.Cache.FlushGpuWrites(ImageAddress + offset, size, MetalWritebackCause.StorageDescriptor, written: true);
                    rig.Harness.Submit();
                    rig.Harness.Begin();
                    wrong = Difference(memory.AsSpan((int)offset, (int)size), rig.ReadGuest(ImageAddress + offset, size));
                    var stored = MetalTileOracle.Pattern((int)((size + 3) / 4), step.Seed);
                    rig.WriteGuest(ImageAddress + offset, stored);
                    stored.CopyTo(memory, (int)offset);
                    rig.Cache.InvalidateMemoryFromGpu(ImageAddress + offset, size, held: false);
                    break;
                }
                default:
                {
                    rig.Cache.FlushGpuWrites(
                        ImageAddress + offset, size,
                        step.Action == Action.BufferRead ? MetalWritebackCause.StorageDescriptor : MetalWritebackCause.HostRead);
                    rig.Harness.Submit();
                    rig.Harness.Begin();
                    wrong = Difference(memory.AsSpan((int)offset, (int)size), rig.ReadGuest(ImageAddress + offset, size));
                    break;
                }
            }

            if (wrong is not null)
            {
                return $"{step}: {wrong}";
            }
        }

        replaced += rig.Cache.ReplacedRuns.Runs;
        around += rig.Cache.WritebacksAroundStale;
        return Difference(memory, FlushAndRead(rig, 0, SpaceSize)) is { } last ? $"at the end: {last}" : null;
    }

    private static string? Difference(ReadOnlySpan<byte> expected, ReadOnlySpan<byte> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        var at = expected.CommonPrefixLength(actual);
        return at == expected.Length
            ? null
            : $"byte 0x{at:X} of 0x{actual.Length:X} is {Convert.ToHexString(actual.Slice(at, Math.Min(8, actual.Length - at)))}, " +
              $"not {Convert.ToHexString(expected.Slice(at, Math.Min(8, actual.Length - at)))}";
    }

    [Theory]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    [InlineData(true, false)]
    public void ReadsAfterRandomTransitionsSeeWhatOneMemoryWouldHold(bool tiled, bool replacedRuns)
    {
        if (!RequireDevice()) return;
        var seeds = int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_TEST_ALIAS_SEEDS"), out var asked) ? asked : 40;
        long replaced = 0, around = 0;
        for (var seed = 0; seed < seeds; seed++)
        {
            var steps = RandomSteps(seed, 40, tiled);
            if (RunSteps(steps, replacedRuns, ref replaced, ref around) is not { } wrong)
            {
                continue;
            }

            // The fewest of the steps that still go wrong say more than all of them.
            for (var index = steps.Count - 1; index >= 0; index--)
            {
                var step = steps[index];
                steps.RemoveAt(index);
                if (RunSteps(steps, replacedRuns, ref replaced, ref around) is { } still)
                {
                    wrong = still;
                }
                else
                {
                    steps.Insert(index, step);
                }
            }

            Assert.Fail($"seed {seed}: {wrong}\nafter\n  {string.Join("\n  ", steps)}");
        }

        output.WriteLine($"replaced={replaced} around={around}");
        Assert.Equal(replacedRuns, replaced > 0);
        Assert.Equal(replacedRuns, around > 0);
    }
}
