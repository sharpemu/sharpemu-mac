// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;
using Xunit;
using static SharpEmu.Libs.Tests.Memory.HostViews.HostViewTestSupport;

namespace SharpEmu.Libs.Tests.Memory.GuestMemory;

public sealed unsafe partial class GuestSpaceOwnerTests
{
    // The backing under test: the host default, and on macOS each of its two backings explicitly.
    public static TheoryData<bool?> ExecuteBackings => new() { null, true, false };

    // A writable view becomes executable (upstream 936a7a6f3) where the host's backing allows it,
    // and is refused, with the view, its bytes and its page access untouched, where it does not:
    // on macOS the chunked backing in the x64 emulator process can, POSIX shm and any arm64
    // process cannot. Before, macOS mapped the view without execute and then failed the access
    // restore fatally ("Could not restore the page access ... after a partial unmap").
    [Theory]
    [MemberData(nameof(ExecuteBackings))]
    public void TryAllowExecute_LetsAWritableViewBecomeExecutableAndKeepsBytesAndPageAccess(bool? chunked)
    {
        if (!Supported) return;
        if (chunked is not null && !HostBackendUnderTest.SetChunkedBacking(chunked)) return;
        try
        {
            var host = new FailingHostViews(HostViewMemory.Create());
            using var owner = new GuestSpaceOwner(host, BackingSize);
            var address = AcquireRange(owner, host, HoleSize(host));
            Assert.True(owner.MapShared(address, 2 * Page, 0, HostPageProtection.ReadWrite, out var failure), failure.ToString());
            *(ulong*)(address + Page) = Marker;
            Assert.True(owner.SetAccess(address, Page, HostPageProtection.ReadOnly));

            if (!ExpectExecutableViews(chunked))
            {
                Assert.False(owner.TryAllowExecute(address, 2 * Page));
                Assert.Equal(HostPageProtection.ReadOnly, Assert.Single(host.QueryAccess(address, Page)).Protection);
                Assert.Equal(HostPageProtection.ReadWrite, Assert.Single(host.QueryAccess(address + Page, Page)).Protection);
                Assert.Equal(Marker, *(ulong*)(address + Page));
                *(ulong*)(address + Page + 8) = Marker;
                Assert.Equal(Marker, *(ulong*)(owner.AliasBase + Page + 8));
                Assert.True(owner.SetAccess(address, 2 * Page, HostPageProtection.ReadWrite));
                Assert.True(owner.UnmapShared(address, 2 * Page));
                return;
            }

            Assert.True(owner.TryAllowExecute(address, 2 * Page));

            Assert.True(owner.SetAccess(address + Page, Page, HostPageProtection.ReadWriteExecute));
            Assert.Equal(HostPageProtection.ReadWriteExecute,
                Assert.Single(host.QueryAccess(address + Page, Page)).Protection);
            Assert.Equal(HostPageProtection.ReadOnly, Assert.Single(host.QueryAccess(address, Page)).Protection);
            Assert.Equal(Marker, *(ulong*)(address + Page));
            Assert.Equal(Marker, *(ulong*)(owner.AliasBase + Page));

            // Code written through the alias runs from the executable view: mov eax, 0x5A17C0DE; ret.
            if (RuntimeInformation.ProcessArchitecture == Architecture.X64)
            {
                var code = (byte*)(owner.AliasBase + Page + 0x100);
                code[0] = 0xB8;
                *(uint*)(code + 1) = 0x5A17_C0DE;
                code[5] = 0xC3;
                Assert.Equal(0x5A17_C0DEu, ((delegate* unmanaged<uint>)(address + Page + 0x100))());
            }

            Assert.True(owner.SetAccess(address, 2 * Page, HostPageProtection.ReadWrite));
            Assert.True(owner.UnmapShared(address, 2 * Page));
        }
        finally
        {
            if (chunked is not null) HostBackendUnderTest.SetChunkedBacking(null);
        }
    }

    private static bool ExpectExecutableViews(bool? chunked)
    {
        // Where guest code is translated, "executable" is only the guest's own protection, which any view can have.
        if (!OperatingSystem.IsMacOS() || GuestExecution.IsTranslated) return true;
        var usesChunked = chunked ?? !string.Equals(
            Environment.GetEnvironmentVariable("SHARPEMU_GUEST_BACKING"), "shm", StringComparison.OrdinalIgnoreCase);
        return usesChunked && RuntimeInformation.ProcessArchitecture == Architecture.X64;
    }
}
