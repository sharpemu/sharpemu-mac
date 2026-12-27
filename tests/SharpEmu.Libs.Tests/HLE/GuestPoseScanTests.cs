// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Tests.Memory.GuestMemory;
using Xunit;
using static SharpEmu.Libs.Tests.Memory.HostViews.HostViewTestSupport;

namespace SharpEmu.Libs.Tests.HLE;

/// <summary>The search for what a person drawn upside down is drawn from (SHARPEMU_POSE_SCAN).</summary>
public sealed unsafe class GuestPoseScanTests
{
    private const ulong Size = 0x300000;

    private static readonly ViewRecord[] Views =
    [
        new(0x7000_0000, 0x200000, 0x0, HostPageProtection.ReadWrite),
        new(0x9000_0000, 0x10000, 0x10000, HostPageProtection.ReadWrite), // the same bytes again
    ];

    [Fact]
    public void AnUpsideDownPaletteIsToldFromUprightRestingAndIdentityOnes()
    {
        var backing = new byte[Size];
        for (var bone = 0; bone < 40; bone++)
        {
            Put(backing, 0x1000 + bone * 48, Turn(0.01f * bone, down: false), 0.5f); // upright, moving
            Put(backing, 0x4000 + bone * 48, Turn(0.01f * bone, down: true), 0.5f); // the same person upside down
            Put(backing, 0x8000 + bone * 48, Turn(0.7f, down: false), 0.5f); // every bone as in the rest pose
            Put(backing, 0xC000 + bone * 64, Turn(0f, down: false), 0f); // cleared matrices
        }

        var result = Scan(backing);

        Assert.Equal(3, result.Palettes.Count);
        var down = Assert.Single(result.Palettes, GuestPoseScan.IsUpsideDown);
        Assert.Equal((0x4000UL, 40, 48, 40), (down.Offset, down.Bones, down.Stride, down.Down));
        Assert.Equal(40, Assert.Single(result.Palettes, palette => palette.Offset == 0x8000).Same);
        Assert.Equal(1, Assert.Single(result.Palettes, palette => palette.Offset == 0x1000).Same);
        Assert.Equal(1, result.IdentityRuns);
        Assert.Empty(result.Matrices); // a palette's bones are not listed one by one
    }

    [Fact]
    public void AMatrixIsListedOnceWithEveryPlaceAndWhetherItIsAnExactHalfTurn()
    {
        var backing = new byte[Size];
        Put(backing, 0x12340, Turn(0.6f, down: true), 1234.5f); // mapped twice
        Put(backing, 0x40000, Turn(0.6f, down: true), 1234.5f);
        Put(backing, 0x50000, Tilted(), 1234.5f);
        Put(backing, 0x60000, Turn(0.6f, down: false), 1234.5f);
        Put(backing, 0x250000, Turn(0.6f, down: true), 1234.5f); // no view maps it

        var result = Scan(backing);
        var text = Written(result, backing, GuestPoseScan.MaxFileBytes, out var cut);

        Assert.False(cut);
        Assert.Equal(2, result.Matrices.Count);
        var exact = Assert.Single(result.Matrices, entry => entry.Key.Exact);
        Assert.Equal(2, exact.Value.Copies);
        Assert.Equal([0x12340UL, 0x40000UL], exact.Value.Offsets);
        // Turned over about the axis at half the heading.
        Assert.Equal(0.3 * 180.0 / Math.PI, exact.Key.AxisDegrees, 3);
        Assert.Contains("matrices_upside_down=2 exact=1", text);
        Assert.Contains("backing=0x12340 guest=0x70012340 guest=0x90002340 backing=0x40000 guest=0x70040000", text);
        Assert.Contains("  around 0x12340 from -0x100: ", text);
        Assert.Contains("  around 0x40000 from -0x100: ", text);
    }

    [Fact]
    public void OnlyResidentPagesAreRead()
    {
        var backing = new byte[Size];
        Put(backing, 0x20000, Turn(0.6f, down: true), 1f);
        Put(backing, 0x30000, Turn(0.9f, down: true), 1f);

        fixed (byte* alias = backing)
        {
            var aliasAddress = (nint)alias;
            var result = GuestPoseScan.Scan(Views, alias, Size, (start, length, pageSize, vector) =>
            {
                for (ulong page = 0; page * pageSize < length; page++)
                {
                    vector[page] = (ulong)((nint)start - aliasAddress) + page * pageSize == 0x30000 ? (byte)1 : (byte)0;
                }

                return true;
            });

            Assert.Equal([0x30000UL], Assert.Single(result.Matrices).Value.Offsets);
            Assert.Equal(0x200000UL, result.Scanned + result.Skipped);
        }
    }

    [Fact]
    public void NothingIsReadWhenItIsNotKnownWhatIsResident()
    {
        var backing = new byte[Size];
        Put(backing, 0x20000, Turn(0.6f, down: true), 1f);

        fixed (byte* alias = backing)
        {
            var result = GuestPoseScan.Scan(Views, alias, Size, (_, _, _, _) => false);

            Assert.Equal("residency_unknown", result.Error);
            Assert.Empty(result.Matrices);
            Assert.Equal(0UL, result.Scanned);
        }
    }

    [Fact]
    public void ARunAcrossTwoChunksIsOnePaletteAndEveryAccessIsGivenBack()
    {
        var backing = new byte[Size];
        for (var bone = 0; bone < 40; bone++)
        {
            Put(backing, 0x100000 - 20 * 48 + bone * 48, Turn(0.01f * bone, down: true), 0.5f);
        }

        int entered = 0, left = 0;
        fixed (byte* alias = backing)
        {
            var result = GuestPoseScan.Scan(Views, alias, Size, residency: null, () => ++entered > 0, () => left++);

            Assert.Equal(40, Assert.Single(result.Palettes).Bones);
            Assert.Empty(result.Matrices);
            Assert.Null(result.Error);
            Assert.True(entered > 1);
            Assert.Equal(entered, left);
            Assert.Equal("backing_gone", GuestPoseScan.Scan(Views, alias, Size, null, () => false, () => left++).Error);
        }
    }

    [Fact]
    public void TheFileNeverGrowsPastItsLimitAndSaysSo()
    {
        var backing = new byte[Size];
        for (var index = 0; index < 100; index++)
        {
            Put(backing, 0x20000 + index * 0x100, Turn(0.01f * index, down: true), index);
        }

        var text = Written(Scan(backing), backing, 5000, out var cut);

        Assert.True(cut);
        Assert.True(text.Length <= 5000, text.Length.ToString(CultureInfo.InvariantCulture));
        Assert.EndsWith("cut: the file is full\n", text);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("0")]
    public void NothingIsScannedAtStart(string? value) => Assert.Equal(0, LiveSwitches.ParsePoseScanEnvironment(value));

    [Fact]
    public void AScanAtStartIsRefusedAndTheLiveSwitchTakesNumbers()
    {
        Assert.Throws<InvalidOperationException>(() => LiveSwitches.ParsePoseScanEnvironment("1"));
        Assert.Same(LiveSwitches.PoseScan, LiveSwitches.Find("SHARPEMU_POSE_SCAN"));
        Assert.Equal(LiveOwner.Immediate, LiveSwitches.PoseScan.Owner);
        Assert.Equal(2, LiveSwitches.PoseScan.Parse("2"));
        Assert.Null(LiveSwitches.PoseScan.Parse("100"));
    }

    private static GuestPoseScan.Result Scan(byte[] backing)
    {
        fixed (byte* alias = backing)
        {
            return GuestPoseScan.Scan(Views, alias, Size, residency: null);
        }
    }

    private static string Written(GuestPoseScan.Result result, byte[] backing, long limit, out bool cut)
    {
        using var output = new StringWriter(CultureInfo.InvariantCulture);
        fixed (byte* alias = backing)
        {
            cut = GuestPoseScan.Write(result, Views, alias, output, limit);
        }

        return output.ToString();
    }

    // A heading about the up axis, and after it a half turn about the level axis (1, 0, 0) for someone upside down.
    private static float[] Turn(float heading, bool down)
    {
        var (sin, cos) = MathF.SinCos(heading);
        var side = down ? -1f : 1f;
        return [cos, sin, 0f, -sin * side, cos * side, 0f, 0f, 0f, side];
    }

    private static float[] Tilted()
    {
        var (sin, cos) = MathF.SinCos(0.05f);
        return [1f, 0f, 0f, 0f, -cos, -sin, 0f, sin, -cos];
    }

    private static void Put(byte[] backing, int offset, float[] rotation, float translation)
    {
        var floats = MemoryMarshal.Cast<byte, float>(backing.AsSpan(offset, 48));
        for (var row = 0; row < 3; row++)
        {
            rotation.AsSpan(row * 3, 3).CopyTo(floats[(row * 4)..]);
            floats[row * 4 + 3] = translation;
        }
    }
}

/// <summary>The same search over a real backing, with its own page and access checks.</summary>
[Collection(GuestMemoryStateCollection.Name)]
public sealed class GuestPoseScanBackingTests
{
    [Fact]
    public void ACopyInFlightNeitherRefusesTheScanNorWaitsForIt()
    {
        if (!Supported || OperatingSystem.IsWindows())
        {
            return;
        }

        const ulong Size = 0x20_0000;
        var host = HostViewMemory.Create();
        var hole = AlignUp(Size, host.Granularity);
        var address = ReserveFreeHole(host, hole);
        using (var store = new SharedBackingViews(host, Size))
        {
            Assert.True(store.TryMapReservedRange(address, Size, 0, HostPageProtection.ReadWrite, out _));
            float[] upsideDown = [1f, 0f, 0f, 10f, 0f, -1f, 0f, 20f, 0f, 0f, -1f, 30f];
            Assert.True(store.TryWriteBacking(address + 0x12340, MemoryMarshal.AsBytes<float>(upsideDown)));
            Assert.True(store.TrySnapshotViews(out var records));

            // Held open for the whole scan. It refuses the access that guest reads and writes take.
            Assert.True(store.TryReserveCopy(address + 0x10_0000, address + 0x8_0000, 0x1000, out var copy));
            try
            {
                Assert.False(store.TryEnterAliasAccess());
                var result = GuestPoseScan.Scan(store, records);
                Assert.Null(result.Error);
                Assert.Equal([0x12340UL], Assert.Single(result.Matrices).Value.Offsets);
                // One 64 KiB chunk of the backing was touched. Reading the rest would make it resident.
                Assert.True(result.Skipped > Size / 2, $"only {result.Skipped} of {Size} bytes were skipped");
            }
            finally
            {
                copy.Dispose();
            }

            // Every access was given back, or this would wait and then throw.
            Assert.True(store.TryEnterAliasAccess());
            store.ExitAliasAccess();
        }

        Assert.True(host.FreeHole(address, hole));
    }
}
