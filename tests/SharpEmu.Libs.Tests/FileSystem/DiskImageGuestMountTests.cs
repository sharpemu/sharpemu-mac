// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.Core;
using SharpEmu.HLE;
using SharpEmu.HLE.FileSystem;
using SharpEmu.HLE.FileSystem.Images;
using SharpEmu.HLE.FileSystem.Pkg;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.Tests.Kernel;
using Xunit;
using static SharpEmu.Libs.Tests.FileSystem.DiskImageBuilders;

namespace SharpEmu.Libs.Tests.FileSystem;

/// <summary>
/// A raw exFAT image and a PS4 fake package run in place (upstream #1218): the guest opens and reads files
/// from inside the image through /app0, as the runtime mounts it (App0SourceFactory + App0Archive + the
/// read-only /app0 guest mount), with nothing extracted. The app mount stays read-only, as this fork keeps
/// it: a write open and utimes report EROFS, as FreeBSD does on an MNT_RDONLY mount. Both images are
/// synthetic, built in code (DiskImageBuilders, PkgTests); the PS4 package is an unencrypted fake package,
/// so encrypted entries (trophies) are not covered here.
/// </summary>
[Collection(KernelMemoryCompatStateCollection.Name)]
public sealed class DiskImageGuestMountTests : IDisposable
{
    private const ulong MemoryBase = 0x1_0000_0000;
    private const ulong PathAddress = MemoryBase + 0x100;
    private const ulong TimesAddress = MemoryBase + 0x400;
    private const ulong BufferAddress = MemoryBase + 0x1000;
    private const int BufferSize = 0x10000;

    private readonly string _directory = Directory.CreateTempSubdirectory("sharpemu-image-mount-").FullName;
    private readonly string? _previous = Environment.GetEnvironmentVariable("SHARPEMU_APP0_DIR");
    private readonly FakeCpuMemory _memory = new(MemoryBase, 0x1000 + BufferSize);
    private readonly CpuContext _context;
    private IApp0Source? _source;

    private string Root => Path.Combine(_directory, "app0");

    public DiskImageGuestMountTests()
    {
        _context = new CpuContext(_memory, Generation.Gen5);
        Directory.CreateDirectory(Root);
        Environment.SetEnvironmentVariable("SHARPEMU_APP0_DIR", Root);
        GameFileOverlayFastPathTests.ForgetCachedApp0Root();
        KernelMemoryCompatExports.RegisterGuestPathMount("/app0", Root, readOnly: true);
    }

    public void Dispose()
    {
        App0Archive.Unmount();
        _source?.Dispose();
        KernelMemoryCompatExports.UnregisterGuestPathMount("/app0");
        Environment.SetEnvironmentVariable("SHARPEMU_APP0_DIR", _previous);
        GameFileOverlayFastPathTests.ForgetCachedApp0Root();
        Directory.Delete(_directory, recursive: true);
    }

    [Fact]
    public void ARawExfatImageIsReadInPlaceThroughApp0AndStaysReadOnly()
    {
        var eboot = Pattern(40_000, 11);
        var level = Pattern(9_000, 12);
        var image = BuildExfat(
            FileItem("eboot.bin", eboot),
            DirItem("data", FileItem("level.bin", level, fragmented: true)),
            DirItem("sce_sys", FileItem("param.json", Utf8("{}"))));
        Mount(image, "game.exfat");
        Assert.IsType<ExfatImageSource>(_source);

        Assert.Equal(eboot, GuestRead("/app0/eboot.bin", eboot.Length));
        Assert.Equal(level, GuestRead("/app0/data/level.bin", level.Length));
        AssertReadOnly("/app0/data/level.bin");
        Assert.Empty(Directory.EnumerateFileSystemEntries(Root));
    }

    [Fact]
    public void APs4FakePackageIsReadInPlaceThroughApp0AndStaysReadOnly()
    {
        var eboot = Pattern(200_000, 40);
        var sfo = PkgTests.BuildSfo(("CATEGORY", "gd"), ("TITLE", "Synthetic"));
        var pkg = PkgTests.BuildSyntheticPkg(PkgTests.BuildSyntheticImage(eboot), (0x1000, sfo));
        Mount(pkg, "game.pkg");
        Assert.IsType<Ps4PackageSource>(_source);

        Assert.Equal(eboot, GuestRead("/app0/eboot.bin", eboot.Length));
        Assert.Equal(sfo, GuestRead("/app0/sce_sys/param.sfo", sfo.Length));
        AssertReadOnly("/app0/eboot.bin");
        Assert.Empty(Directory.EnumerateFileSystemEntries(Root));
    }

    private void Mount(byte[] image, string name)
    {
        var path = Path.Combine(_directory, name);
        File.WriteAllBytes(path, image);
        Assert.True(App0SourceFactory.IsMountableImage(path));
        _source = App0SourceFactory.Open(path);
        App0Archive.Mount(_source, Root);
    }

    // sceKernelOpen(O_RDONLY), then sceKernelRead until end of file, then sceKernelClose.
    private byte[] GuestRead(string guestPath, int expectedLength)
    {
        _memory.WriteCString(PathAddress, guestPath);
        _context[CpuRegister.Rdi] = PathAddress;
        _context[CpuRegister.Rsi] = 0;
        _context[CpuRegister.Rdx] = 0;
        Assert.Equal(0, KernelExports.KernelOpen(_context));
        var fd = _context[CpuRegister.Rax];
        var result = new List<byte>(expectedLength);
        try
        {
            while (true)
            {
                _context[CpuRegister.Rdi] = fd;
                _context[CpuRegister.Rsi] = BufferAddress;
                _context[CpuRegister.Rdx] = BufferSize;
                Assert.Equal(0, KernelMemoryCompatExports.KernelRead(_context));
                var read = (int)_context[CpuRegister.Rax];
                if (read == 0)
                {
                    break;
                }

                var chunk = new byte[read];
                Assert.True(_memory.TryRead(BufferAddress, chunk));
                result.AddRange(chunk);
                Assert.True(result.Count <= expectedLength);
            }
        }
        finally
        {
            _context[CpuRegister.Rdi] = fd;
            KernelMemoryCompatExports.KernelClose(_context);
        }

        return [.. result];
    }

    private void AssertReadOnly(string guestPath)
    {
        // O_RDWR and O_WRONLY|O_CREAT|O_TRUNC on the read-only app mount (FreeBSD vn_open on MNT_RDONLY).
        foreach (var flags in new ulong[] { 0x2, 0x1 | 0x200 | 0x400 })
        {
            _memory.WriteCString(PathAddress, guestPath);
            _context[CpuRegister.Rdi] = PathAddress;
            _context[CpuRegister.Rsi] = flags;
            _context[CpuRegister.Rdx] = 0x1B6;
            Assert.Equal((int)OrbisGen2Result.ORBIS_GEN2_ERROR_EROFS, KernelExports.KernelOpen(_context));
        }

        // utimes reports EROFS (FreeBSD ufs_setattr on MNT_RDONLY).
        var times = new byte[32];
        BinaryPrimitives.WriteInt64LittleEndian(times, 1_600_000_000);
        BinaryPrimitives.WriteInt64LittleEndian(times.AsSpan(16), 1_600_000_000);
        Assert.True(_memory.TryWrite(TimesAddress, times));
        _memory.WriteCString(PathAddress, guestPath);
        _context[CpuRegister.Rdi] = PathAddress;
        _context[CpuRegister.Rsi] = TimesAddress;
        Assert.Equal((int)OrbisGen2Result.ORBIS_GEN2_ERROR_EROFS, KernelMemoryCompatExports.KernelUtimes(_context));
    }
}
