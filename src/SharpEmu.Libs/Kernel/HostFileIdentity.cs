// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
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
    // Large enough for struct stat on every supported OS and architecture (144 bytes at most).
    private const int StatBufferSize = 256;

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

    // macOS struct stat with 64-bit inodes, the same on arm64 and x86_64: st_dev (int32) at 0, st_nlink (uint16) at 6,
    // st_ino (uint64) at 8. x86_64 exports it as stat$INODE64; plain stat there is the old 32-bit-inode layout.
    private static unsafe bool TryGetMac(string path, out HostFileIdentity identity)
    {
        identity = default;
        var buffer = stackalloc byte[StatBufferSize];
        var result = RuntimeInformation.ProcessArchitecture == Architecture.X64
            ? MacStatInode64(path, buffer)
            : Stat(path, buffer);
        if (result != 0)
        {
            return false;
        }

        var stat = new ReadOnlySpan<byte>(buffer, StatBufferSize);
        identity = new HostFileIdentity(
            (uint)BinaryPrimitives.ReadInt32LittleEndian(stat),
            BinaryPrimitives.ReadUInt64LittleEndian(stat[8..]),
            BinaryPrimitives.ReadUInt16LittleEndian(stat[6..]));
        return true;
    }

    // Linux struct stat: st_dev at 0 and st_ino at 8 on both; st_nlink is a uint64 at 16 on x86_64 and a uint32 at 20
    // on arm64 (the generic layout, where st_mode sits at 16).
    private static unsafe bool TryGetLinux(string path, out HostFileIdentity identity)
    {
        identity = default;
        var buffer = stackalloc byte[StatBufferSize];
        if (Stat(path, buffer) != 0)
        {
            return false;
        }

        var stat = new ReadOnlySpan<byte>(buffer, StatBufferSize);
        var links = RuntimeInformation.ProcessArchitecture == Architecture.X64
            ? (uint)Math.Min(BinaryPrimitives.ReadUInt64LittleEndian(stat[16..]), uint.MaxValue)
            : BinaryPrimitives.ReadUInt32LittleEndian(stat[20..]);
        identity = new HostFileIdentity(
            BinaryPrimitives.ReadUInt64LittleEndian(stat),
            BinaryPrimitives.ReadUInt64LittleEndian(stat[8..]),
            links);
        return true;
    }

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

    [DllImport("libc", EntryPoint = "stat", CharSet = CharSet.Ansi, SetLastError = true)]
    private static extern unsafe int Stat([MarshalAs(UnmanagedType.LPUTF8Str)] string path, byte* buffer);

    [DllImport("libc", EntryPoint = "stat$INODE64", CharSet = CharSet.Ansi, SetLastError = true)]
    private static extern unsafe int MacStatInode64([MarshalAs(UnmanagedType.LPUTF8Str)] string path, byte* buffer);

    [DllImport("kernel32.dll", EntryPoint = "CreateFileW", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern SafeFileHandle CreateFile(
        string fileName, uint desiredAccess, uint shareMode, nint securityAttributes, uint creationDisposition,
        uint flagsAndAttributes, nint templateFile);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetFileInformationByHandle(SafeFileHandle file, out ByHandleFileInformation information);
}
