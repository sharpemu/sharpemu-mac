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
