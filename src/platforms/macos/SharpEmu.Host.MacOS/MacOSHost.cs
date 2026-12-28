// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE.Host;

namespace SharpEmu.Host.MacOS;

/// <summary>
/// Composition entry point for the macOS host package: the only type an
/// application needs to see in order to register this backend.
/// </summary>
public static class MacOSHost
{
    /// <summary>
    /// Creates the macOS host platform.
    /// </summary>
    /// <exception cref="PlatformNotSupportedException">
    /// The current process cannot execute the guest: guest code is translated to
    /// arm64 code, and <see cref="HostPage"/> is the page size of such a process.
    /// </exception>
    /// <param name="audio">
    /// The audio output to use. Null uses this package's native CoreAudio
    /// output, which is the qualified default here; SDL is deliberately not
    /// referenced from the macOS host at all.
    /// </param>
    public static IHostPlatform Create(IHostAudioOutput? audio = null)
    {
        if (!OperatingSystem.IsMacOS() || RuntimeInformation.ProcessArchitecture != Architecture.Arm64)
        {
            throw new PlatformNotSupportedException("SharpEmu for macOS runs only as a native arm64 process.");
        }

        return new MacOSHostPlatform(audio ?? new MacCoreAudioOutput());
    }

    /// <summary>Creates plain host memory without requiring a process that can run guest code.</summary>
    public static IHostMemoryRaw CreateMemory()
    {
        PrepareGuestAddresses();
        return new MacHostMemory();
    }

    /// <summary>
    /// Creates a macOS placeholder/view memory backend. Not gated on the
    /// process architecture: this is plain host virtual memory, usable in
    /// processes that cannot run guest code.
    /// </summary>
    public static IHostViewMemory CreateViewMemory()
    {
        PrepareGuestAddresses();
        return new MacHostViews();
    }

    /// <summary>
    /// Makes room at the guest's own addresses in a process that will run guest code. Best before anything
    /// allocates much: until then such a process has 2 GiB below the range macOS blocks, and what does not fit there
    /// lands right above that range, where a title may ask for memory.
    /// </summary>
    public static void PrepareGuestAddresses() => MacSharedRegion.PrepareLowAddresses();

    /// <summary>
    /// Creates the view backend's guest-memory sharing side, for the two-process split: shared
    /// regions and mirrors of a backing another process owns. Not gated on the process
    /// architecture: the process mapping the mirror is native arm64.
    /// </summary>
    public static IHostGuestMirrorMemory CreateGuestMirrorMemory() => new MacHostViews();

    /// <summary>
    /// Serves a shareable backing's export and its view table to other processes, under a Mach
    /// bootstrap name unique to this call (<paramref name="serviceName"/>), until the result is
    /// disposed. Both must stay alive until then.
    /// </summary>
    public static IDisposable ServeGuestMemory(GuestBackingExport backing, HostSharedRegion viewTable, out string serviceName)
    {
        var server = MacGuestMemoryRendezvous.Serve(backing, viewTable);
        serviceName = server.ServiceName;
        return server;
    }

    /// <summary>
    /// Receives the guest memory another process serves under <paramref name="serviceName"/>,
    /// waiting up to <paramref name="timeout"/> for it to appear and answer.
    /// </summary>
    public static GuestMemoryShare ConnectGuestMemory(string serviceName, TimeSpan timeout) =>
        MacGuestMemoryRendezvous.Connect(serviceName, timeout);
}
