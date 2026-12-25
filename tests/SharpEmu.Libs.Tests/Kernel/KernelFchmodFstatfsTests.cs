// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.HLE;
using SharpEmu.HLE.FileSystem;
using SharpEmu.Libs.Kernel;
using Xunit;

namespace SharpEmu.Libs.Tests.Kernel;

// fchmod must never lock the emulator out of the host file it backs a guest descriptor with, and the mode the guest
// set is what its fstat reports; _fstatfs reports the guest mount's read-only flag and the host volume of the file.
[Collection(KernelMemoryCompatStateCollection.Name)]
public sealed class KernelFchmodFstatfsTests : IDisposable
{
    private const ulong MemoryBase = 0x1_0000_0000;
    private const ulong PathAddress = MemoryBase + 0x100;
    private const ulong StatAddress = MemoryBase + 0x200;
    private const ulong StatfsAddress = MemoryBase + 0x800;
    private const ulong FsBase = MemoryBase + 0x2000;
    private const int Erofs = 30;
    private const int StatModeOffset = 8;
    private const int DefaultRegularMode = 0x1A4;
    private const ulong StatfsFlagsOffset = 8;

    private readonly string _identity = Guid.NewGuid().ToString("N");
    private readonly string _hostRoot;
    private readonly string _mountPoint;
    private readonly FakeCpuMemory _memory = new(MemoryBase, 0x4000);
    private readonly CpuContext _context;

    public KernelFchmodFstatfsTests()
    {
        _mountPoint = $"/fchmod-{_identity}";
        _hostRoot = Path.Combine(Path.GetTempPath(), $"sharpemu-fchmod-{_identity}");
        Directory.CreateDirectory(_hostRoot);
        _context = new CpuContext(_memory, Generation.Gen5) { FsBase = FsBase };
    }

    public void Dispose()
    {
        _ = KernelMemoryCompatExports.UnregisterGuestPathMount(_mountPoint);
        Directory.Delete(_hostRoot, recursive: true);
    }

    [Theory]
    [InlineData(0x000)]
    [InlineData(0x124)]
    public void FchmodKeepsTheHostOwnerReadWriteAndTheGuestSeesItsMode(int mode)
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        var hostPath = CreateFile("SAVE.DAT");
        KernelMemoryCompatExports.RegisterGuestPathMount(_mountPoint, _hostRoot);
        var fd = Open("SAVE.DAT", 0x2);
        var adjusted = KernelPosixCompatExports.HostModeAdjustments;

        Assert.Equal(0, Fchmod(fd, mode));

        var host = (int)File.GetUnixFileMode(hostPath);
        Assert.Equal(0x180, host & 0x180);
        Assert.Equal(0, host & 0xE00);
        Assert.Equal(adjusted + 1, KernelPosixCompatExports.HostModeAdjustments);
        // The emulator can still open the file, directly and through the guest.
        File.WriteAllBytes(hostPath, [2]);
        var second = Open("SAVE.DAT", 0x2);
        Assert.True(second >= 3);
        Assert.Equal(0, Close(second));
        Assert.Equal(mode, StatMode(fd) & 0xFFF);
        Assert.Equal(0x8000, StatMode(fd) & 0xF000);
        Assert.Equal(0, Close(fd));
    }

    [Fact]
    public void FchmodNeverGivesTheHostSetuidSetgidOrStickyButTheGuestReadsThemBack()
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        var hostPath = CreateFile("SAVE.DAT");
        File.SetUnixFileMode(hostPath, (UnixFileMode)0x1A4);
        KernelMemoryCompatExports.RegisterGuestPathMount(_mountPoint, _hostRoot);
        var fd = Open("SAVE.DAT", 0x2);

        Assert.Equal(0, Fchmod(fd, 0xFFF));

        var host = File.GetUnixFileMode(hostPath);
        Assert.False(host.HasFlag(UnixFileMode.SetUser) || host.HasFlag(UnixFileMode.SetGroup) || host.HasFlag(UnixFileMode.StickyBit));
        // Group and other keep the host's r--; the guest's write and execute bits never reach them.
        Assert.Equal(0x1E4, (int)host);
        Assert.Equal(0xFFF, StatMode(fd) & 0xFFF);
        Assert.Equal(0, Close(fd));
    }

    [Fact]
    public void FchmodOnAReadOnlyMountIsErofsAndLeavesTheFileAlone()
    {
        var hostPath = CreateFile("DATA.BIN");
        KernelMemoryCompatExports.RegisterGuestPathMount(_mountPoint, _hostRoot, readOnly: true);
        var fd = Open("DATA.BIN", 0x0);
        Assert.True(fd >= 3);
        var before = OperatingSystem.IsWindows() ? default : File.GetUnixFileMode(hostPath);

        Assert.Equal(-1, Fchmod(fd, 0));
        Assert.True(KernelRuntimeCompatExports.TryGetErrno(_context, out var errno));
        Assert.Equal(Erofs, errno);
        if (!OperatingSystem.IsWindows())
        {
            Assert.Equal(before, File.GetUnixFileMode(hostPath));
        }

        Assert.Equal(0x1A4, StatMode(fd) & 0xFFF);
        Assert.Equal(0, Close(fd));
    }

    [Fact]
    public void SceKernelFchmodChangesTheModeAndReportsFailuresAsKernelErrors()
    {
        CreateFile("DATA.BIN");
        KernelMemoryCompatExports.RegisterGuestPathMount(_mountPoint, _hostRoot, readOnly: false);
        var fd = Open("DATA.BIN", 0x2);
        Assert.True(fd >= 3);

        Assert.Equal(0, KernelFchmod(fd, 0x180));
        Assert.Equal(0x180, StatMode(fd) & 0xFFF);
        Assert.Equal(0, Close(fd));

        // sceKernel* functions return the error instead of -1 and errno.
        Assert.Equal(unchecked((int)0x80020009), KernelFchmod(fd, 0x180));
    }

    [Fact]
    public void FstatfsReportsTheGuestMountsReadOnlyFlagAndTheHostVolume()
    {
        CreateFile("DATA.BIN");
        KernelMemoryCompatExports.RegisterGuestPathMount(_mountPoint, _hostRoot, readOnly: true);
        var readOnlyFd = Open("DATA.BIN", 0x0);
        var writableMount = _mountPoint + "-rw";
        var writableRoot = _hostRoot + "-rw";
        KernelMemoryCompatExports.RegisterGuestPathMount(writableMount, writableRoot);
        File.WriteAllBytes(Path.Combine(writableRoot, "SAVE.DAT"), [1]);
        _memory.WriteCString(PathAddress, $"{writableMount}/SAVE.DAT");
        _context[CpuRegister.Rdi] = PathAddress;
        _context[CpuRegister.Rsi] = 0x2;
        Assert.Equal(0, KernelExports.KernelOpen(_context));
        var writableFd = unchecked((int)_context[CpuRegister.Rax]);
        try
        {
            Assert.Equal(1UL, StatfsFlags(readOnlyFd) & 1);
            Assert.Equal(0UL, StatfsFlags(writableFd) & 1);

            // Sizes come from the volume the file is on, not from whichever mount root prefixes its path.
            var expected = new DriveInfo(Path.Combine(_hostRoot, "DATA.BIN"));
            var record = ReadStatfs(readOnlyFd);
            var blockSize = BinaryPrimitives.ReadUInt64LittleEndian(record.AsSpan(16));
            Assert.True(blockSize > 0);
            Assert.Equal((ulong)expected.TotalSize / blockSize, BinaryPrimitives.ReadUInt64LittleEndian(record.AsSpan(32)));
            Assert.True(BinaryPrimitives.ReadUInt64LittleEndian(record.AsSpan(32)) > 0);
        }
        finally
        {
            Close(readOnlyFd);
            Close(writableFd);
            _ = KernelMemoryCompatExports.UnregisterGuestPathMount(writableMount);
            Directory.Delete(writableRoot, recursive: true);
        }
    }

    // Mounts nest: the deepest mount holding the file decides, as it does for the guest path the file was opened by.
    [Theory]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void AMountInsideAnotherMountsFolderFollowsItsOwnReadOnlyFlag(bool outerReadOnly, bool innerReadOnly)
    {
        var innerMount = _mountPoint + "-inner";
        var innerRoot = Path.Combine(_hostRoot, "inner");
        Directory.CreateDirectory(innerRoot);
        var innerFile = Path.Combine(innerRoot, "SAVE.DAT");
        File.WriteAllBytes(innerFile, [1]);
        var outerFile = CreateFile("DATA.BIN");
        KernelMemoryCompatExports.RegisterGuestPathMount(_mountPoint, _hostRoot, outerReadOnly);
        KernelMemoryCompatExports.RegisterGuestPathMount(innerMount, innerRoot, innerReadOnly);
        try
        {
            Assert.Equal(innerReadOnly, KernelMemoryCompatExports.IsHostPathOnReadOnlyMount(innerFile));
            Assert.Equal(innerReadOnly, KernelMemoryCompatExports.IsHostPathOnReadOnlyMount(innerRoot));
            Assert.Equal(outerReadOnly, KernelMemoryCompatExports.IsHostPathOnReadOnlyMount(outerFile));
            Assert.Equal(innerReadOnly, KernelMemoryCompatExports.IsReadOnlyGuestMutationPath($"{innerMount}/SAVE.DAT"));

            _memory.WriteCString(PathAddress, $"{innerMount}/SAVE.DAT");
            _context[CpuRegister.Rdi] = PathAddress;
            _context[CpuRegister.Rsi] = innerReadOnly ? 0x0UL : 0x2UL;
            Assert.Equal(0, KernelExports.KernelOpen(_context));
            var fd = unchecked((int)_context[CpuRegister.Rax]);
            Assert.Equal(innerReadOnly ? 1UL : 0UL, StatfsFlags(fd) & 1);
            Assert.Equal(innerReadOnly ? -1 : 0, Fchmod(fd, 0x1A4));
            Assert.Equal(0, Close(fd));
        }
        finally
        {
            _ = KernelMemoryCompatExports.UnregisterGuestPathMount(innerMount);
        }
    }

    [Fact]
    public void AReadOnlyMountIsFoundThroughAnotherSpellingOfItsFolderWhereTheVolumeFoldsCase()
    {
        var file = CreateFile("DATA.BIN");
        KernelMemoryCompatExports.RegisterGuestPathMount(_mountPoint, _hostRoot, readOnly: true);
        var respelled = Path.Combine(
            Path.GetDirectoryName(_hostRoot)!, Path.GetFileName(_hostRoot).ToUpperInvariant(), "DATA.BIN");

        Assert.True(KernelMemoryCompatExports.IsHostPathOnReadOnlyMount(file));
        Assert.Equal(File.Exists(respelled), KernelMemoryCompatExports.IsHostPathOnReadOnlyMount(respelled));
    }

    [Fact]
    public void AGuestModeBelongsToItsFileThroughRenamesAndANewFileAtTheOldNameStartsWithTheDefault()
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        Directory.CreateDirectory(Path.Combine(_hostRoot, "DIR"));
        CreateFile(Path.Combine("DIR", "SAVE.DAT"));
        KernelMemoryCompatExports.RegisterGuestPathMount(_mountPoint, _hostRoot);
        var fd = Open("DIR/SAVE.DAT", 0x2);
        Assert.Equal(0, Fchmod(fd, 0x124));
        Assert.Equal(0, Close(fd));

        // The mode moves with the file, and a new file under the old name is a different file.
        Assert.Equal(0, KernelMemoryCompatExports.RenameHostPath(
            Path.Combine(_hostRoot, "DIR", "SAVE.DAT"), Path.Combine(_hostRoot, "DIR", "MOVED.DAT")));
        CreateFile(Path.Combine("DIR", "SAVE.DAT"));
        Assert.Equal(0x124, StatModeOf("DIR/MOVED.DAT"));
        Assert.Equal(DefaultRegularMode, StatModeOf("DIR/SAVE.DAT"));

        // Renaming a folder on the way keeps it too, and so does moving it back.
        Assert.Equal(0, KernelMemoryCompatExports.RenameHostPath(
            Path.Combine(_hostRoot, "DIR"), Path.Combine(_hostRoot, "DIR2")));
        Assert.Equal(0x124, StatModeOf("DIR2/MOVED.DAT"));
        File.Delete(Path.Combine(_hostRoot, "DIR2", "SAVE.DAT"));
        Assert.Equal(0, KernelMemoryCompatExports.RenameHostPath(
            Path.Combine(_hostRoot, "DIR2", "MOVED.DAT"), Path.Combine(_hostRoot, "DIR2", "SAVE.DAT")));
        Assert.Equal(0x124, StatModeOf("DIR2/SAVE.DAT"));
    }

    [Fact]
    public void AGuestModeIsFoundThroughAnotherSpellingOfTheNameWhereTheVolumeFoldsCase()
    {
        if (OperatingSystem.IsWindows() || !HostVolumeCase.FoldsAt(_hostRoot))
        {
            return;
        }

        CreateFile("save.dat");
        KernelMemoryCompatExports.RegisterGuestPathMount(_mountPoint, _hostRoot);
        var fd = Open("save.dat", 0x2);
        Assert.Equal(0, Fchmod(fd, 0x100));
        Assert.Equal(0, Close(fd));

        Assert.Equal(0x100, StatModeOf("SAVE.DAT"));

        // Renaming it to another case of its own name replaces nothing: the mode stays.
        var count = GuestFileModes.Count;
        Assert.Equal(0, KernelMemoryCompatExports.RenameHostPath(
            Path.Combine(_hostRoot, "save.dat"), Path.Combine(_hostRoot, "SAVE.DAT")));
        Assert.Equal(count, GuestFileModes.Count);
        Assert.Equal(0x100, StatModeOf("save.dat"));
    }

    [Fact]
    public void AGuestModeIsForgottenWhenItsFileIsUnlinkedOrReplacedByARename()
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        CreateFile("GONE.DAT");
        CreateFile("TARGET.DAT");
        CreateFile("SOURCE.DAT");
        KernelMemoryCompatExports.RegisterGuestPathMount(_mountPoint, _hostRoot);
        var before = GuestFileModes.Count;
        foreach (var name in new[] { "GONE.DAT", "TARGET.DAT" })
        {
            var fd = Open(name, 0x2);
            Assert.Equal(0, Fchmod(fd, 0x100));
            Assert.Equal(0, Close(fd));
        }

        Assert.Equal(before + 2, GuestFileModes.Count);
        _memory.WriteCString(PathAddress, $"{_mountPoint}/GONE.DAT");
        _context[CpuRegister.Rdi] = PathAddress;
        Assert.Equal(0, KernelMemoryCompatExports.KernelUnlink(_context));
        Assert.Equal(before + 1, GuestFileModes.Count);

        Assert.Equal(0, KernelMemoryCompatExports.RenameHostPath(
            Path.Combine(_hostRoot, "SOURCE.DAT"), Path.Combine(_hostRoot, "TARGET.DAT")));
        Assert.Equal(before, GuestFileModes.Count);
        Assert.Equal(DefaultRegularMode, StatModeOf("TARGET.DAT"));

        Directory.CreateDirectory(Path.Combine(_hostRoot, "EMPTY"));
        var directory = Open("EMPTY", 0x0);
        Assert.Equal(0, Fchmod(directory, 0x1C0));
        Assert.Equal(0, Close(directory));
        Assert.Equal(before + 1, GuestFileModes.Count);
        _memory.WriteCString(PathAddress, $"{_mountPoint}/EMPTY");
        _context[CpuRegister.Rdi] = PathAddress;
        Assert.Equal(0, KernelMemoryCompatExports.KernelRmdir(_context));
        Assert.Equal(before, GuestFileModes.Count);
    }

    [Fact]
    public void UnlinkingASymbolicLinkLeavesTheModeOfTheFileItNames()
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        var target = CreateFile("REAL.DAT");
        File.CreateSymbolicLink(Path.Combine(_hostRoot, "LINK.DAT"), target);
        KernelMemoryCompatExports.RegisterGuestPathMount(_mountPoint, _hostRoot);
        var fd = Open("REAL.DAT", 0x2);
        Assert.Equal(0, Fchmod(fd, 0x100));
        Assert.Equal(0, Close(fd));
        var count = GuestFileModes.Count;

        _memory.WriteCString(PathAddress, $"{_mountPoint}/LINK.DAT");
        _context[CpuRegister.Rdi] = PathAddress;
        Assert.Equal(0, KernelMemoryCompatExports.KernelUnlink(_context));

        Assert.Equal(count, GuestFileModes.Count);
        Assert.Equal(0x100, StatModeOf("REAL.DAT"));
    }

    [Fact]
    public void WithoutAHostFileIdentityAGuestModeIsKeptByPathAsBefore()
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        CreateFile("SAVE.DAT");
        KernelMemoryCompatExports.RegisterGuestPathMount(_mountPoint, _hostRoot);
        // A host whose C library exports no stat call this code knows: no identity can be read.
        var reader = GuestFileModes.ReadIdentity;
        GuestFileModes.ReadIdentity = (string _, out HostFileIdentity identity) =>
        {
            identity = default;
            return false;
        };
        try
        {
            var before = GuestFileModes.Count;
            var fd = Open("SAVE.DAT", 0x2);
            Assert.Equal(0, Fchmod(fd, 0x124));
            Assert.Equal(0x124, StatMode(fd) & 0xFFF);
            Assert.Equal(0, Close(fd));
            Assert.Equal(before + 1, GuestFileModes.Count);
            Assert.Equal(0x124, StatModeOf("SAVE.DAT"));

            // The path key's limit: the guest's unlink drops it, and a new file at the name starts with the default.
            _memory.WriteCString(PathAddress, $"{_mountPoint}/SAVE.DAT");
            _context[CpuRegister.Rdi] = PathAddress;
            Assert.Equal(0, KernelMemoryCompatExports.KernelUnlink(_context));
            Assert.Equal(before, GuestFileModes.Count);
            CreateFile("SAVE.DAT");
            Assert.Equal(DefaultRegularMode, StatModeOf("SAVE.DAT"));
        }
        finally
        {
            GuestFileModes.ReadIdentity = reader;
        }
    }

    [Fact]
    public void ChmodByPathIsWhatStatReportsAndTheHostKeepsWhatTheEmulatorNeeds()
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        var hostPath = CreateFile("SAVE.DAT");
        File.SetUnixFileMode(hostPath, (UnixFileMode)0x1A4);
        Directory.CreateDirectory(Path.Combine(_hostRoot, "DIR"));
        KernelMemoryCompatExports.RegisterGuestPathMount(_mountPoint, _hostRoot);

        Assert.Equal(0, Chmod("SAVE.DAT", 0x124));
        Assert.Equal(0x124, StatModeOf("SAVE.DAT"));
        Assert.Equal(0x180, (int)File.GetUnixFileMode(hostPath) & 0x180);

        // The POSIX export, with the bits the host never takes.
        _memory.WriteCString(PathAddress, $"{_mountPoint}/SAVE.DAT");
        _context[CpuRegister.Rdi] = PathAddress;
        _context[CpuRegister.Rsi] = 0xFFF;
        Assert.Equal(0, KernelMemoryCompatExports.PosixChmod(_context));
        Assert.Equal(0UL, _context[CpuRegister.Rax]);
        var host = File.GetUnixFileMode(hostPath);
        Assert.False(host.HasFlag(UnixFileMode.SetUser) || host.HasFlag(UnixFileMode.SetGroup) || host.HasFlag(UnixFileMode.StickyBit));
        Assert.Equal(0x24, (int)host & 0x3F);
        Assert.Equal(0xFFF, StatModeOf("SAVE.DAT"));

        // A directory keeps the owner's search bit on the host.
        Assert.Equal(0, Chmod("DIR", 0));
        Assert.Equal(0x1C0, (int)File.GetUnixFileMode(Path.Combine(_hostRoot, "DIR")) & 0x1C0);
        Assert.Equal(0, StatModeOf("DIR"));
    }

    [Fact]
    public void AGuestChmodOnlyNarrowsTheHostFilesGroupAndOtherBits()
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        var hostPath = CreateFile("SAVE.DAT");
        File.SetUnixFileMode(hostPath, (UnixFileMode)0x1A4);
        var directory = Path.Combine(_hostRoot, "DIR");
        Directory.CreateDirectory(directory);
        File.SetUnixFileMode(directory, (UnixFileMode)0x1ED);
        KernelMemoryCompatExports.RegisterGuestPathMount(_mountPoint, _hostRoot);

        // 0777 on a 0644 file: group and other stay r--, nothing becomes writable by others.
        Assert.Equal(0, Chmod("SAVE.DAT", 0x1FF));
        Assert.Equal(0x1E4, (int)File.GetUnixFileMode(hostPath));
        Assert.Equal(0x1FF, StatModeOf("SAVE.DAT"));

        // 0600 narrows group and other to nothing.
        Assert.Equal(0, Chmod("SAVE.DAT", 0x180));
        Assert.Equal(0x180, (int)File.GetUnixFileMode(hostPath));
        Assert.Equal(0x180, StatModeOf("SAVE.DAT"));

        // A later 0644 does not widen them back: the ceiling is what the host file grants now.
        Assert.Equal(0, Chmod("SAVE.DAT", 0x1A4));
        Assert.Equal(0x180, (int)File.GetUnixFileMode(hostPath));
        Assert.Equal(0x1A4, StatModeOf("SAVE.DAT"));

        // fchmod goes through the same rule.
        var fd = Open("SAVE.DAT", 0x2);
        Assert.Equal(0, Fchmod(fd, 0x1FF));
        Assert.Equal(0x1C0, (int)File.GetUnixFileMode(hostPath));
        Assert.Equal(0, Close(fd));

        // A 0755 directory given 0777 keeps r-x for group and other.
        Assert.Equal(0, Chmod("DIR", 0x1FF));
        Assert.Equal(0x1ED, (int)File.GetUnixFileMode(directory));
    }

    [Fact]
    public void ChmodOnAReadOnlyMountIsErofsAndLeavesTheFileAlone()
    {
        var hostPath = CreateFile("DATA.BIN");
        KernelMemoryCompatExports.RegisterGuestPathMount(_mountPoint, _hostRoot, readOnly: true);
        var before = OperatingSystem.IsWindows() ? default : File.GetUnixFileMode(hostPath);
        var count = GuestFileModes.Count;

        Assert.Equal(OrbisErrno.ToSceKernelError(Erofs), Chmod("DATA.BIN", 0));
        if (!OperatingSystem.IsWindows())
        {
            Assert.Equal(before, File.GetUnixFileMode(hostPath));
        }

        Assert.Equal(count, GuestFileModes.Count);
        Assert.Equal(DefaultRegularMode, StatModeOf("DATA.BIN"));
    }

    [Fact]
    public void ChmodUnderApp0IsErofsEvenWhenItsRootIsAWritableMount()
    {
        if (KernelMemoryCompatExports.IsApp0Writable)
        {
            return;
        }

        // The same read-only rule unlink, rmdir and mkdir use: /app0 is read-only whatever its host root says.
        var hostPath = CreateFile("EBOOT.BIN");
        var before = OperatingSystem.IsWindows() ? default : File.GetUnixFileMode(hostPath);
        KernelMemoryCompatExports.RegisterGuestPathMount("/app0", _hostRoot);
        try
        {
            _memory.WriteCString(PathAddress, "/app0/EBOOT.BIN");
            _context[CpuRegister.Rdi] = PathAddress;
            _context[CpuRegister.Rsi] = 0;
            Assert.Equal(OrbisErrno.ToSceKernelError(Erofs), KernelMemoryCompatExports.KernelChmod(_context));
        }
        finally
        {
            _ = KernelMemoryCompatExports.UnregisterGuestPathMount("/app0");
        }

        if (!OperatingSystem.IsWindows())
        {
            Assert.Equal(before, File.GetUnixFileMode(hostPath));
        }
    }

    [Fact]
    public void ChmodInAWritableMountInsideAReadOnlyMountsGuestPathIsErofsAsUnlinkIs()
    {
        // A writable mount at a guest path under a read-only mount: the path resolves through the writable one, but the
        // guest path is under the read-only mount, which the other path mutators refuse with EROFS.
        var innerMount = _mountPoint + "/inner";
        var innerRoot = _hostRoot + "-inner";
        Directory.CreateDirectory(innerRoot);
        var hostPath = Path.Combine(innerRoot, "SAVE.DAT");
        File.WriteAllBytes(hostPath, [1]);
        var before = OperatingSystem.IsWindows() ? default : File.GetUnixFileMode(hostPath);
        KernelMemoryCompatExports.RegisterGuestPathMount(_mountPoint, _hostRoot, readOnly: true);
        KernelMemoryCompatExports.RegisterGuestPathMount(innerMount, innerRoot);
        try
        {
            Assert.True(KernelMemoryCompatExports.IsReadOnlyGuestMutationPath($"{innerMount}/SAVE.DAT"));
            Assert.Equal(OrbisErrno.ToSceKernelError(Erofs), Chmod("inner/SAVE.DAT", 0));
            if (!OperatingSystem.IsWindows())
            {
                Assert.Equal(before, File.GetUnixFileMode(hostPath));
            }
        }
        finally
        {
            _ = KernelMemoryCompatExports.UnregisterGuestPathMount(innerMount);
            Directory.Delete(innerRoot, recursive: true);
        }
    }

    [Fact]
    public void ChmodOfADanglingSymlinkIsEnoent()
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        File.CreateSymbolicLink(Path.Combine(_hostRoot, "LINK.DAT"), Path.Combine(_hostRoot, "GONE.DAT"));
        KernelMemoryCompatExports.RegisterGuestPathMount(_mountPoint, _hostRoot);

        Assert.Equal(OrbisErrno.ToSceKernelError(OrbisErrno.ENOENT), Chmod("LINK.DAT", 0x124));
        Assert.False(File.Exists(Path.Combine(_hostRoot, "GONE.DAT")));
    }

    [Fact]
    public void ChmodOfAMissingPathIsEnoent()
    {
        KernelMemoryCompatExports.RegisterGuestPathMount(_mountPoint, _hostRoot);

        Assert.Equal(OrbisErrno.ToSceKernelError(OrbisErrno.ENOENT), Chmod("MISSING.DAT", 0x124));

        _memory.WriteCString(PathAddress, $"{_mountPoint}/MISSING.DAT");
        _context[CpuRegister.Rdi] = PathAddress;
        _context[CpuRegister.Rsi] = 0x124;
        _ = KernelMemoryCompatExports.PosixChmod(_context);
        Assert.Equal(ulong.MaxValue, _context[CpuRegister.Rax]);
        Assert.True(KernelRuntimeCompatExports.TryGetErrno(_context, out var errno));
        Assert.Equal(OrbisErrno.ENOENT, errno);
    }

    private int Chmod(string name, int mode)
    {
        _memory.WriteCString(PathAddress, $"{_mountPoint}/{name}");
        _context[CpuRegister.Rdi] = PathAddress;
        _context[CpuRegister.Rsi] = unchecked((uint)mode);
        return KernelMemoryCompatExports.KernelChmod(_context);
    }

    private int StatModeOf(string name)
    {
        var fd = Open(name, 0x0);
        var mode = StatMode(fd) & 0xFFF;
        Assert.Equal(0, Close(fd));
        return mode;
    }

    private string CreateFile(string name)
    {
        var path = Path.Combine(_hostRoot, name);
        File.WriteAllBytes(path, [1]);
        return path;
    }

    private int Open(string name, ulong flags)
    {
        _memory.WriteCString(PathAddress, $"{_mountPoint}/{name}");
        _context[CpuRegister.Rdi] = PathAddress;
        _context[CpuRegister.Rsi] = flags;
        Assert.Equal(0, KernelExports.KernelOpen(_context));
        return unchecked((int)_context[CpuRegister.Rax]);
    }

    private int Close(int fd)
    {
        _context[CpuRegister.Rdi] = unchecked((uint)fd);
        Assert.Equal(0, KernelMemoryCompatExports.KernelClose(_context));
        return unchecked((int)_context[CpuRegister.Rax]);
    }

    private int Fchmod(int fd, int mode)
    {
        _context[CpuRegister.Rdi] = unchecked((uint)fd);
        _context[CpuRegister.Rsi] = unchecked((uint)mode);
        Assert.Equal(0, KernelPosixCompatExports.Fchmod(_context));
        return unchecked((int)_context[CpuRegister.Rax]);
    }

    private int KernelFchmod(int fd, int mode)
    {
        _context[CpuRegister.Rdi] = unchecked((uint)fd);
        _context[CpuRegister.Rsi] = unchecked((uint)mode);
        return KernelPosixCompatExports.KernelFchmod(_context);
    }

    private int StatMode(int fd)
    {
        _context[CpuRegister.Rdi] = unchecked((uint)fd);
        _context[CpuRegister.Rsi] = StatAddress;
        Assert.Equal(0, KernelMemoryCompatExports.PosixFstat(_context));
        var bytes = new byte[2];
        Assert.True(_memory.TryRead(StatAddress + StatModeOffset, bytes));
        return BinaryPrimitives.ReadUInt16LittleEndian(bytes);
    }

    private byte[] ReadStatfs(int fd)
    {
        _context[CpuRegister.Rdi] = unchecked((uint)fd);
        _context[CpuRegister.Rsi] = StatfsAddress;
        Assert.Equal(0, KernelPosixCompatExports.Fstatfs(_context));
        Assert.Equal(0UL, _context[CpuRegister.Rax]);
        var bytes = new byte[472];
        Assert.True(_memory.TryRead(StatfsAddress, bytes));
        return bytes;
    }

    private ulong StatfsFlags(int fd) => BinaryPrimitives.ReadUInt64LittleEndian(ReadStatfs(fd).AsSpan((int)StatfsFlagsOffset));
}
