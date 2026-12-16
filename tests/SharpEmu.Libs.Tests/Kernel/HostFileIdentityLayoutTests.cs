// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SharpEmu.Libs.Kernel;
using Xunit;

namespace SharpEmu.Libs.Tests.Kernel;

// The structs HostFileIdentity hands to the host's stat calls must match the C headers byte for byte: a field at the
// wrong offset reads another field. These run on every OS, so the Windows and Linux layouts are checked on the Mac CI.
public sealed class HostFileIdentityLayoutTests
{
    [Fact]
    public void ByHandleFileInformationIsTheWindowsHeadersLayout()
    {
        // fileapi.h: DWORD dwFileAttributes; FILETIME ftCreationTime, ftLastAccessTime, ftLastWriteTime (each two
        // DWORDs, 4-byte aligned); DWORD dwVolumeSerialNumber, nFileSizeHigh, nFileSizeLow, nNumberOfLinks,
        // nFileIndexHigh, nFileIndexLow.
        AssertLayout<HostFileIdentity.ByHandleFileInformation>(52,
            ("FileAttributes", 0),
            ("CreationTime", 4),
            ("LastAccessTime", 12),
            ("LastWriteTime", 20),
            ("VolumeSerialNumber", 28),
            ("FileSizeHigh", 32),
            ("FileSizeLow", 36),
            ("NumberOfLinks", 40),
            ("FileIndexHigh", 44),
            ("FileIndexLow", 48));
        AssertLayout<HostFileIdentity.FileTime>(8, ("Low", 0), ("High", 4));
    }

    [Fact]
    public void TheMacStatIsTheDarwinStat64Layout()
    {
        // sys/stat.h __DARWIN_STRUCT_STAT64, the same on arm64 (stat) and x86_64 (stat$INODE64).
        AssertLayout<HostFileIdentity.MacStat>(144,
            ("Device", 0),
            ("Mode", 4),
            ("Links", 6),
            ("Inode", 8),
            ("Uid", 16),
            ("Gid", 20),
            ("RawDevice", 24),
            ("AccessTime", 32),
            ("ModifyTime", 48),
            ("ChangeTime", 64),
            ("BirthTime", 80),
            ("Size", 96),
            ("Blocks", 104),
            ("BlockSize", 112),
            ("Flags", 116),
            ("Generation", 120),
            ("LongSpare", 124),
            ("QuadSpare", 128));
        AssertLayout<HostFileIdentity.Timespec>(16, ("Seconds", 0), ("Nanoseconds", 8));
    }

    [Fact]
    public void TheLinuxStatxIsTheKernelsLayoutOnEveryArchitecture()
    {
        // linux/stat.h struct statx.
        AssertLayout<HostFileIdentity.LinuxStatxBuffer>(256,
            ("Mask", 0),
            ("BlockSize", 4),
            ("Attributes", 8),
            ("Links", 16),
            ("Uid", 20),
            ("Gid", 24),
            ("Mode", 28),
            ("Inode", 32),
            ("Size", 40),
            ("Blocks", 48),
            ("AttributesMask", 56),
            ("AccessTime", 64),
            ("BirthTime", 80),
            ("ChangeTime", 96),
            ("ModifyTime", 112),
            ("RawDeviceMajor", 128),
            ("RawDeviceMinor", 132),
            ("DeviceMajor", 136),
            ("DeviceMinor", 140),
            ("Spare2", 144));
        AssertLayout<HostFileIdentity.StatxTimestamp>(16, ("Seconds", 0), ("Nanoseconds", 8), ("Reserved", 12));
    }

    [Fact]
    public void TheLinuxStatIsTheX64AndTheGenericLayout()
    {
        // x86_64: glibc bits/struct_stat.h (the kernel's arch/x86 struct stat): st_nlink is 64-bit and before st_mode.
        AssertLayout<HostFileIdentity.LinuxStatX64>(144,
            ("Device", 0),
            ("Inode", 8),
            ("Links", 16),
            ("Mode", 24),
            ("Uid", 28),
            ("Gid", 32),
            ("Pad0", 36),
            ("RawDevice", 40),
            ("Size", 48),
            ("BlockSize", 56),
            ("Blocks", 64),
            ("AccessTime", 72),
            ("ModifyTime", 88),
            ("ChangeTime", 104),
            ("Unused", 120));

        // aarch64: asm-generic/stat.h: st_mode then a 32-bit st_nlink.
        AssertLayout<HostFileIdentity.LinuxStatGeneric>(128,
            ("Device", 0),
            ("Inode", 8),
            ("Mode", 16),
            ("Links", 20),
            ("Uid", 24),
            ("Gid", 28),
            ("RawDevice", 32),
            ("Pad1", 40),
            ("Size", 48),
            ("BlockSize", 56),
            ("Pad2", 60),
            ("Blocks", 64),
            ("AccessTime", 72),
            ("ModifyTime", 88),
            ("ChangeTime", 104),
            ("Unused", 120));
    }

    [Theory]
    [InlineData(8u, 1u, 0x801UL)]
    [InlineData(259u, 0x12345u, 0x12310345UL)]
    [InlineData(0x12345u, 0x67u, 0x0001_2000_0003_4567UL)]
    public void AStatxDeviceIsKeyedAsTheStatCallsGiveIt(uint major, uint minor, ulong device)
    {
        // glibc's gnu_dev_makedev, so a volume has one key whichever call read it.
        Assert.Equal(device, HostFileIdentity.MakeLinuxDevice(major, minor));
    }

    [Fact]
    public void TheIdentityOfAFileIsReadOnThisHost()
    {
        if (!OperatingSystem.IsMacOS() && !OperatingSystem.IsLinux() && !OperatingSystem.IsWindows())
        {
            return;
        }

        var path = Path.Combine(Path.GetTempPath(), $"sharpemu-identity-{Guid.NewGuid():N}");
        File.WriteAllBytes(path, [1]);
        try
        {
            Assert.True(HostFileIdentity.TryGet(path, out var first));
            Assert.Equal(1u, first.Links);
            Assert.NotEqual(0UL, first.Inode);
            var moved = path + ".moved";
            File.Move(path, moved);
            Assert.True(HostFileIdentity.TryGet(moved, out var second));
            Assert.Equal(first, second);
            path = moved;
            Assert.False(HostFileIdentity.TryGet(path + ".missing", out _));
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static void AssertLayout<T>(int size, params (string Field, int Offset)[] fields)
        where T : unmanaged
    {
        Assert.Equal(size, Marshal.SizeOf<T>());
        Assert.Equal(size, Unsafe.SizeOf<T>());
        foreach (var (field, offset) in fields)
        {
            Assert.True(offset == (int)Marshal.OffsetOf<T>(field), $"{typeof(T).Name}.{field} is at {Marshal.OffsetOf<T>(field)}, not {offset}");
        }
    }
}
