// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE;

namespace SharpEmu.Libs.Kernel;

public static partial class KernelPosixCompatExports
{
    private const int Eio = 5;
    private const int Erofs = 30;
    private const int StatfsSize = 472;
    private const uint StatfsVersion = 0x20030518;
    private const ulong MountReadOnly = 0x1;
    private const uint FileReadOnlyVolume = 0x80000;
    private const int OwnerWriteBit = 0x80;
    private const int HostOwnerMask = 0x1C0;
    private const int HostGroupOtherMask = 0x3F;
    private const int HostOwnerReadWrite = 0x180;
    private const int HostOwnerSearch = 0x40;
    private static int _directoryModeReported;

    [SysAbiExport(Nid = "n01yNbQO5W4", ExportName = "fchmod", Target = Generation.Gen5, LibraryName = "libkernel")]
    public static int Fchmod(CpuContext ctx)
    {
        var error = ChangeDescriptorMode(ctx);
        return error == 0 ? ReturnPosix(ctx, 0) : PosixFailure(ctx, error);
    }

    [SysAbiExport(Nid = "UtszJWHrDcA", ExportName = "sceKernelFchmod", Target = Generation.Gen5, LibraryName = "libKernel")]
    public static int KernelFchmod(CpuContext ctx)
    {
        var error = ChangeDescriptorMode(ctx);
        return error == 0 ? ctx.SetReturn(0) : KernelErrno.Fail(ctx, KernelAbiFlavor.Sce, error);
    }

    // Returns 0 or the errno.
    private static int ChangeDescriptorMode(CpuContext ctx)
    {
        var descriptor = unchecked((int)ctx[CpuRegister.Rdi]);
        var mode = unchecked((int)ctx[CpuRegister.Rsi]) & 0xFFF;
        var kind = KernelMemoryCompatExports.DescribeDescriptor(descriptor, out var path);
        switch (kind)
        {
            case KernelMemoryCompatExports.GuestDescriptorKind.None:
                return KernelSocketCompatExports.IsSocketDescriptor(descriptor) ? Einval : Ebadf;
            case KernelMemoryCompatExports.GuestDescriptorKind.Other:
                return Einval;
        }

        if (KernelMemoryCompatExports.IsHostPathOnReadOnlyMount(path!))
        {
            // The answer the open path gives on a read-only mount.
            Console.Error.WriteLine($"[LOADER][WARN] fchmod: '{path}' is on a read-only mount; returning EROFS.");
            return Erofs;
        }

        return SetGuestMode(path!, kind == KernelMemoryCompatExports.GuestDescriptorKind.Directory, mode);
    }

    /// <summary>
    /// fchmod and chmod on a host file or directory that exists and is not on a read-only mount: the guest's bits are
    /// kept for stat (<see cref="GuestFileModes"/>), and the host file gets them only as far as the emulator stays able to
    /// use it. Returns 0 or the errno (EPERM, ENOENT, EIO).
    /// </summary>
    internal static int SetGuestMode(string hostPath, bool isDirectory, int mode)
    {
        mode &= 0xFFF;
        try
        {
            if (!OperatingSystem.IsWindows())
            {
                // The host file keeps the owner's read and write access (and search on a directory) so the emulator
                // can still open it, and never takes setuid, setgid or the sticky bit from a guest. The guest's group
                // and other bits only narrow what the host file already grants: a guest 0777 must not make a host
                // file world-writable, and stat reports the guest's bits from GuestFileModes anyway. The ceiling is
                // the host file's bits now, not the ones it had before the guest's first chmod, so a guest 0600 then
                // 0644 stays at owner-only on the host; that keeps no state and gives the same answer after a restart.
                var hostGroupOther = (int)File.GetUnixFileMode(hostPath) & HostGroupOtherMask;
                var hostMode = (mode & HostOwnerMask) | HostOwnerReadWrite | (isDirectory ? HostOwnerSearch : 0)
                    | (mode & hostGroupOther);
                File.SetUnixFileMode(hostPath, (UnixFileMode)hostMode);
                if (hostMode != mode)
                {
                    Interlocked.Increment(ref _hostModeAdjustments);
                }
            }
            else if (!isDirectory)
            {
                var attributes = File.GetAttributes(hostPath);
                var updated = (mode & OwnerWriteBit) == 0
                    ? attributes | FileAttributes.ReadOnly
                    : attributes & ~FileAttributes.ReadOnly;
                if (updated != attributes)
                {
                    File.SetAttributes(hostPath, updated);
                }
            }
            else if (Interlocked.Exchange(ref _directoryModeReported, 1) == 0)
            {
                Console.Error.WriteLine($"[LOADER][INFO] chmod: Windows directories have no permission bits; mode 0{Convert.ToString(mode, 8)} on '{hostPath}' is not stored.");
            }

            var created = isDirectory ? Directory.GetCreationTimeUtc(hostPath) : File.GetCreationTimeUtc(hostPath);
            GuestFileModes.Record(hostPath, mode, created);
            return 0;
        }
        catch (UnauthorizedAccessException)
        {
            return Eperm;
        }
        catch (Exception exception) when (exception is FileNotFoundException or DirectoryNotFoundException)
        {
            // A dangling symlink passes File.Exists, but chmod follows it to nothing: ENOENT, as the host's chmod says.
            return Enoent;
        }
        catch (IOException)
        {
            return Eio;
        }
    }

    private static long _hostModeAdjustments;

    /// <summary>fchmod calls whose mode was widened or masked before reaching the host file.</summary>
    internal static long HostModeAdjustments => Interlocked.Read(ref _hostModeAdjustments);

    [SysAbiExport(Nid = "17Mfe1B3X6U", ExportName = "_fstatfs", Target = Generation.Gen5, LibraryName = "libkernel")]
    public static int Fstatfs(CpuContext ctx)
    {
        var descriptor = unchecked((int)ctx[CpuRegister.Rdi]);
        var output = ctx[CpuRegister.Rsi];
        var kind = KernelMemoryCompatExports.DescribeDescriptor(descriptor, out var path);
        switch (kind)
        {
            case KernelMemoryCompatExports.GuestDescriptorKind.None:
                return PosixFailure(ctx, KernelSocketCompatExports.IsSocketDescriptor(descriptor) ? Einval : Ebadf);
            case KernelMemoryCompatExports.GuestDescriptorKind.Other:
                return PosixFailure(ctx, Einval);
        }

        if (!TryQueryHostVolume(path!, out var volume))
        {
            Console.Error.WriteLine($"[LOADER][WARN] _fstatfs: the host volume of '{path}' could not be queried; returning EIO.");
            return PosixFailure(ctx, Eio);
        }

        var record = new byte[StatfsSize];
        BitConverter.GetBytes(StatfsVersion).CopyTo(record, 0);
        // The read-only flag is the guest mount's: the host volume of /app0 or an image mount is writable.
        var readOnly = volume.ReadOnly || KernelMemoryCompatExports.IsHostPathOnReadOnlyMount(path!);
        BitConverter.GetBytes(readOnly ? MountReadOnly : 0UL).CopyTo(record, 8);
        BitConverter.GetBytes(volume.BlockSize).CopyTo(record, 16);
        BitConverter.GetBytes(volume.BlockSize).CopyTo(record, 24);
        BitConverter.GetBytes(volume.TotalBytes / volume.BlockSize).CopyTo(record, 32);
        BitConverter.GetBytes(volume.FreeBytes / volume.BlockSize).CopyTo(record, 40);
        BitConverter.GetBytes(volume.AvailableBytes / volume.BlockSize).CopyTo(record, 48);
        BitConverter.GetBytes(volume.NameMax).CopyTo(record, 184);
        return GuestWrite(ctx, output, record) ? ReturnPosix(ctx, 0) : PosixFailure(ctx, Efault);
    }

    private readonly record struct HostVolume(ulong BlockSize, ulong TotalBytes, ulong FreeBytes, ulong AvailableBytes, uint NameMax, bool ReadOnly);

    private static bool TryQueryHostVolume(string path, out HostVolume volume)
    {
        volume = default;
        if (OperatingSystem.IsWindows())
        {
            var root = new char[Math.Max(path.Length + 2, 260)];
            if (!GetVolumePathNameW(path, root, (uint)root.Length))
            {
                return false;
            }

            var rootPath = new string(root, 0, Array.IndexOf(root, '\0') is var end and >= 0 ? end : root.Length);
            if (!GetDiskFreeSpaceW(rootPath, out var sectorsPerCluster, out var bytesPerSector, out _, out _) ||
                !GetDiskFreeSpaceExW(rootPath, out var available, out var total, out var totalFree) ||
                !GetVolumeInformationW(rootPath, null, 0, out _, out var nameMax, out var flags, null, 0))
            {
                return false;
            }

            var cluster = (ulong)sectorsPerCluster * bytesPerSector;
            if (cluster == 0)
            {
                return false;
            }

            volume = new HostVolume(cluster, total, totalFree, available, nameMax, (flags & FileReadOnlyVolume) != 0);
            return true;
        }

        // The sizes come from the statfs of the file's own volume: DriveInfo asks the host about the path it is given.
        // Matching the path against the mount list picked "/" on macOS, the sealed system volume, for every file
        // that lives on the data volume or an external one.
        try
        {
            var drive = new DriveInfo(path);
            volume = new HostVolume(4096, (ulong)drive.TotalSize, (ulong)drive.TotalFreeSpace, (ulong)drive.AvailableFreeSpace, 255, false);
            return true;
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or ArgumentException)
        {
            return false;
        }
    }

    [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern bool GetVolumePathNameW(string fileName, [Out] char[] volumePathName, uint bufferLength);

    [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern bool GetDiskFreeSpaceW(string rootPathName, out uint sectorsPerCluster, out uint bytesPerSector,
        out uint numberOfFreeClusters, out uint totalNumberOfClusters);

    [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern bool GetDiskFreeSpaceExW(string directoryName, out ulong freeBytesAvailable, out ulong totalNumberOfBytes,
        out ulong totalNumberOfFreeBytes);

    [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern bool GetVolumeInformationW(string rootPathName, char[]? volumeNameBuffer, uint volumeNameSize,
        out uint volumeSerialNumber, out uint maximumComponentLength, out uint fileSystemFlags, char[]? fileSystemNameBuffer,
        uint fileSystemNameSize);
}
