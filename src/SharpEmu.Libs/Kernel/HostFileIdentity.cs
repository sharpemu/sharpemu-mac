// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace SharpEmu.Libs.Kernel;

/// <summary>
/// Which file a host path names right now: its volume and file number (st_dev/st_ino, or the volume serial and file
/// index on Windows) and how many names it has. Two spellings of one file, before and after a rename, through a
/// renamed folder or under another letter case, give the same identity; a new file at an old name gives another.
/// </summary>
internal readonly record struct HostFileIdentity(ulong Device, ulong Inode, uint Links)
{
    private const int AtFdCwd = -100;
    private const uint StatxNlink = 0x4;
    private const uint StatxIno = 0x100;

    // Which Linux call reads the identity: statx (glibc 2.28+, musl 1.2.5+), else stat (glibc 2.33+, musl), else
    // __xstat (glibc before 2.33 exports only the versioned wrapper). Found on first use, from the entry points.
    private static int _linuxCall;
    private const int LinuxStatx = 1;
    private const int LinuxStat = 2;
    private const int LinuxXstat = 3;

    /// <summary>The identity of the file <paramref name="path"/> names (following symlinks), if it can be read.</summary>
    internal static bool TryGet(string path, out HostFileIdentity identity)
    {
        identity = default;
        try
        {
            if (OperatingSystem.IsWindows())
            {
                return TryGetWindows(path, out identity);
            }

            if (OperatingSystem.IsMacOS())
            {
                return TryGetMac(path, out identity);
            }

            if (OperatingSystem.IsLinux())
            {
                return TryGetLinux(path, out identity);
            }
        }
        catch (Exception exception) when (exception is DllNotFoundException or EntryPointNotFoundException)
        {
        }

        return false;
    }

    // macOS struct stat with 64-bit inodes, the same on arm64 and x86_64. x86_64 exports it as stat$INODE64; plain stat
    // there is the old 32-bit-inode layout.
    private static unsafe bool TryGetMac(string path, out HostFileIdentity identity)
    {
        identity = default;
        MacStat stat;
        var result = RuntimeInformation.ProcessArchitecture == Architecture.X64
            ? MacStatInode64(path, &stat)
            : MacStatArm64(path, &stat);
        if (result != 0)
        {
            return false;
        }

        identity = new HostFileIdentity((uint)stat.Device, stat.Inode, stat.Links);
        return true;
    }

    private static unsafe bool TryGetLinux(string path, out HostFileIdentity identity)
    {
        identity = default;
        if (Volatile.Read(ref _linuxCall) is 0 or LinuxStatx)
        {
            try
            {
                LinuxStatxBuffer statx;
                if (Statx(AtFdCwd, path, 0, StatxIno | StatxNlink, &statx) != 0)
                {
                    // ENOSYS: a kernel before 4.11 under a C library that does not emulate statx; the stat calls work.
                    if (Marshal.GetLastPInvokeError() != ENoSys)
                    {
                        Volatile.Write(ref _linuxCall, LinuxStatx);
                        return false;
                    }
                }
                else
                {
                    Volatile.Write(ref _linuxCall, LinuxStatx);
                    identity = new HostFileIdentity(
                        MakeLinuxDevice(statx.DeviceMajor, statx.DeviceMinor), statx.Inode, statx.Links);
                    return true;
                }
            }
            catch (EntryPointNotFoundException)
            {
            }

            Volatile.Write(ref _linuxCall, LinuxStat);
        }

        if (RuntimeInformation.ProcessArchitecture == Architecture.X64)
        {
            LinuxStatX64 stat;
            if (!LinuxStatCall(path, &stat, XstatVersionX64))
            {
                return false;
            }

            identity = new HostFileIdentity(stat.Device, stat.Inode, (uint)Math.Min(stat.Links, uint.MaxValue));
            return true;
        }

        LinuxStatGeneric generic;
        if (!LinuxStatCall(path, &generic, XstatVersionGeneric))
        {
            return false;
        }

        identity = new HostFileIdentity(generic.Device, generic.Inode, generic.Links);
        return true;
    }

    // stat where it is exported, else glibc's __xstat with the layout version this architecture's struct stat has.
    private static unsafe bool LinuxStatCall(string path, void* buffer, int xstatVersion)
    {
        if (Volatile.Read(ref _linuxCall) != LinuxXstat)
        {
            try
            {
                return LinuxStatPlain(path, buffer) == 0;
            }
            catch (EntryPointNotFoundException)
            {
                Volatile.Write(ref _linuxCall, LinuxXstat);
            }
        }

        return LinuxXstatCall(xstatVersion, path, buffer) == 0;
    }

    // glibc's gnu_dev_makedev: the st_dev the stat calls give for the same device, so every call keys a volume alike.
    internal static ulong MakeLinuxDevice(uint major, uint minor) =>
        ((ulong)(major & 0xFFFFF000) << 32) | ((ulong)(major & 0xFFF) << 8) |
        ((ulong)(minor & 0xFFFFFF00) << 12) | (minor & 0xFF);

    private const int ENoSys = 38;

    // _STAT_VER for __xstat: _STAT_VER_LINUX (1) on x86_64; 0 on aarch64, whose struct stat is the generic one.
    private const int XstatVersionX64 = 1;
    private const int XstatVersionGeneric = 0;

    private static bool TryGetWindows(string path, out HostFileIdentity identity)
    {
        identity = default;
        // No access rights: reading attributes needs none, and the file stays usable by everyone else. Backup
        // semantics lets the call open a directory.
        using var handle = CreateFile(path, 0, FileShareAll, 0, OpenExisting, FileFlagBackupSemantics, 0);
        if (handle.IsInvalid || !GetFileInformationByHandle(handle, out var info))
        {
            return false;
        }

        identity = new HostFileIdentity(
            info.VolumeSerialNumber,
            ((ulong)info.FileIndexHigh << 32) | info.FileIndexLow,
            info.NumberOfLinks);
        return true;
    }

    private const uint FileShareAll = 0x7;
    private const uint OpenExisting = 3;
    private const uint FileFlagBackupSemantics = 0x02000000;

    /// <summary>FILETIME: two 32-bit halves, so the struct holding it is 4-byte aligned as in the Windows headers.</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct FileTime
    {
        public uint Low;
        public uint High;
    }

    /// <summary>BY_HANDLE_FILE_INFORMATION (fileapi.h), 52 bytes.</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct ByHandleFileInformation
    {
        public uint FileAttributes;
        public FileTime CreationTime;
        public FileTime LastAccessTime;
        public FileTime LastWriteTime;
        public uint VolumeSerialNumber;
        public uint FileSizeHigh;
        public uint FileSizeLow;
        public uint NumberOfLinks;
        public uint FileIndexHigh;
        public uint FileIndexLow;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct Timespec
    {
        public long Seconds;
        public long Nanoseconds;
    }

    /// <summary>macOS struct stat with 64-bit inodes (sys/stat.h, __DARWIN_STRUCT_STAT64), 144 bytes.</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal unsafe struct MacStat
    {
        public int Device;
        public ushort Mode;
        public ushort Links;
        public ulong Inode;
        public uint Uid;
        public uint Gid;
        public int RawDevice;
        public Timespec AccessTime;
        public Timespec ModifyTime;
        public Timespec ChangeTime;
        public Timespec BirthTime;
        public long Size;
        public long Blocks;
        public int BlockSize;
        public uint Flags;
        public uint Generation;
        public int LongSpare;
        public fixed long QuadSpare[2];
    }

    /// <summary>Linux struct statx (linux/stat.h), the same on every architecture, 256 bytes.</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal unsafe struct LinuxStatxBuffer
    {
        public uint Mask;
        public uint BlockSize;
        public ulong Attributes;
        public uint Links;
        public uint Uid;
        public uint Gid;
        public ushort Mode;
        public ushort Spare0;
        public ulong Inode;
        public ulong Size;
        public ulong Blocks;
        public ulong AttributesMask;
        public StatxTimestamp AccessTime;
        public StatxTimestamp BirthTime;
        public StatxTimestamp ChangeTime;
        public StatxTimestamp ModifyTime;
        public uint RawDeviceMajor;
        public uint RawDeviceMinor;
        public uint DeviceMajor;
        public uint DeviceMinor;
        public fixed ulong Spare2[14];
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct StatxTimestamp
    {
        public long Seconds;
        public uint Nanoseconds;
        public int Reserved;
    }

    /// <summary>Linux x86_64 struct stat (glibc bits/struct_stat.h, the kernel's struct stat), 144 bytes.</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal unsafe struct LinuxStatX64
    {
        public ulong Device;
        public ulong Inode;
        public ulong Links;
        public uint Mode;
        public uint Uid;
        public uint Gid;
        public int Pad0;
        public ulong RawDevice;
        public long Size;
        public long BlockSize;
        public long Blocks;
        public Timespec AccessTime;
        public Timespec ModifyTime;
        public Timespec ChangeTime;
        public fixed long Unused[3];
    }

    /// <summary>Linux struct stat of the generic layout (asm-generic/stat.h; aarch64), 128 bytes.</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal unsafe struct LinuxStatGeneric
    {
        public ulong Device;
        public ulong Inode;
        public uint Mode;
        public uint Links;
        public uint Uid;
        public uint Gid;
        public ulong RawDevice;
        public ulong Pad1;
        public long Size;
        public int BlockSize;
        public int Pad2;
        public long Blocks;
        public Timespec AccessTime;
        public Timespec ModifyTime;
        public Timespec ChangeTime;
        public fixed uint Unused[2];
    }

    [DllImport("libc", EntryPoint = "stat", CharSet = CharSet.Ansi, SetLastError = true)]
    private static extern unsafe int MacStatArm64([MarshalAs(UnmanagedType.LPUTF8Str)] string path, MacStat* buffer);

    [DllImport("libc", EntryPoint = "stat$INODE64", CharSet = CharSet.Ansi, SetLastError = true)]
    private static extern unsafe int MacStatInode64([MarshalAs(UnmanagedType.LPUTF8Str)] string path, MacStat* buffer);

    [DllImport("libc", EntryPoint = "statx", CharSet = CharSet.Ansi, SetLastError = true)]
    private static extern unsafe int Statx(
        int directoryFd, [MarshalAs(UnmanagedType.LPUTF8Str)] string path, int flags, uint mask, LinuxStatxBuffer* buffer);

    [DllImport("libc", EntryPoint = "stat", CharSet = CharSet.Ansi, SetLastError = true)]
    private static extern unsafe int LinuxStatPlain([MarshalAs(UnmanagedType.LPUTF8Str)] string path, void* buffer);

    [DllImport("libc", EntryPoint = "__xstat", CharSet = CharSet.Ansi, SetLastError = true)]
    private static extern unsafe int LinuxXstatCall(int version, [MarshalAs(UnmanagedType.LPUTF8Str)] string path, void* buffer);

    [DllImport("kernel32.dll", EntryPoint = "CreateFileW", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern SafeFileHandle CreateFile(
        string fileName, uint desiredAccess, uint shareMode, nint securityAttributes, uint creationDisposition,
        uint flagsAndAttributes, nint templateFile);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetFileInformationByHandle(SafeFileHandle file, out ByHandleFileInformation information);
}
