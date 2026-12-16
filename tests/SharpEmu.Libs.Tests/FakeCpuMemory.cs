// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;

namespace SharpEmu.Libs.Tests;

// A single contiguous guest region backed by a byte[]. Enough to hand C strings and small
// structures to HLE exports under test without a live guest.
internal sealed class FakeCpuMemory : ICpuMemory, IGuestMemoryAllocator
{
    private readonly ulong _base;
    private readonly byte[] _storage;
    private ulong _allocBump;

    public FakeCpuMemory(ulong baseAddress, int size)
    {
        _base = baseAddress;
        _storage = new byte[size];
        // Bump from the top so test fixtures at low offsets stay intact.
        _allocBump = baseAddress + (ulong)size;
    }

    [System.Runtime.CompilerServices.ModuleInitializer]
    internal static void ConfigureCommandStreamTests()
    {
        // Command streams run inline whichever backend the host OS provides.
        SharpEmu.Libs.Gpu.GuestGpu.HeadlessCommandStreamFactory =
            SharpEmu.Libs.Agc.AgcExports.GetHeadlessCommandStreamForTests;
        SharpEmu.Gpu.Vulkan.Presentation.VulkanVideoPresenter.TestCommandStreamFactory =
            SharpEmu.Libs.Agc.AgcExports.GetHeadlessCommandStreamForTests;

        // Unlike the shipped applications, the test assembly references every backend
        // package, so it composes the one this machine can actually run: Metal on macOS,
        // Vulkan elsewhere. Registering it here keeps GuestGpu.Current resolvable for the
        // exports under test (behind the headless command-stream seam set above), which the
        // old OS check used to do implicitly.
        if (OperatingSystem.IsMacOS())
        {
            SharpEmu.Platform.MacOS.MacPlatform.Register();
            SharpEmu.Gpu.Metal.MetalGpuBackend.Register();
            // The shipped Metal backend sets process-wide shared-engine settings when it is created
            // (MetalGpuBackend.ConfigureSharedGpuCode: native color-clear metadata off, partial mip
            // chains, compiled transactions, specialization guards...). Created lazily, that happened
            // the first time any test in any collection reached the backend's host, under tests in
            // other collections that were reading those settings. Apply them once here, before any
            // test runs, so every test sees the configuration macOS ships; a test that describes the
            // engine in another mode pins that mode itself. The factory then creates the backend
            // without reconfiguring, so the lazy creation cannot undo such a pin mid-test.
            SharpEmu.Gpu.Metal.MetalGpuBackend.ConfigureSharedGpuCode();
            SharpEmu.Libs.Gpu.GuestGpu.Register(
                static () => new SharpEmu.Gpu.Metal.V2.MetalV2Backend(),
                SharpEmu.Gpu.Metal.MetalGpuBackend.Name);
        }
        else
        {
            SharpEmu.Adapters.Sdl.SdlPlatform.Register();
            SharpEmu.Gpu.Vulkan.VulkanGpuBackend.Register();
        }
    }

    public bool TryRead(ulong virtualAddress, Span<byte> destination)
    {
        if (!TryResolve(virtualAddress, destination.Length, out var offset))
        {
            return false;
        }

        _storage.AsSpan(offset, destination.Length).CopyTo(destination);
        return true;
    }

    public bool TryWrite(ulong virtualAddress, ReadOnlySpan<byte> source)
    {
        if (!TryResolve(virtualAddress, source.Length, out var offset))
        {
            return false;
        }

        source.CopyTo(_storage.AsSpan(offset, source.Length));
        return true;
    }

    public bool TryCompare(ulong virtualAddress, ReadOnlySpan<byte> expected, out bool equal)
    {
        equal = false;
        if (!TryResolve(virtualAddress, expected.Length, out var offset))
        {
            return false;
        }

        equal = _storage.AsSpan(offset, expected.Length).SequenceEqual(expected);
        return true;
    }

    public bool CanRead(ulong address, ulong size) =>
        size != 0 && size <= int.MaxValue && TryResolve(address, (int)size, out _);

    public bool TryAllocateGuestMemory(ulong size, ulong alignment, out ulong address)
    {
        address = 0;
        if (size == 0 || alignment == 0 || (alignment & (alignment - 1)) != 0)
        {
            return false;
        }

        var alignedSize = (size + alignment - 1) & ~(alignment - 1);
        if (alignedSize > _allocBump - _base)
        {
            return false;
        }

        var next = (_allocBump - alignedSize) & ~(alignment - 1);
        if (next < _base)
        {
            return false;
        }

        _allocBump = next;
        address = next;
        return true;
    }

    public bool TryFreeGuestMemory(ulong address) => false;

    public ulong WriteCString(ulong virtualAddress, string text)
    {
        var bytes = System.Text.Encoding.UTF8.GetBytes(text);
        TryWrite(virtualAddress, bytes);
        TryWrite(virtualAddress + (ulong)bytes.Length, stackalloc byte[] { 0 });
        return virtualAddress;
    }

    private bool TryResolve(ulong virtualAddress, int length, out int offset)
    {
        offset = 0;
        if (virtualAddress < _base)
        {
            return false;
        }

        var relative = virtualAddress - _base;
        if (relative + (ulong)length > (ulong)_storage.Length)
        {
            return false;
        }

        offset = (int)relative;
        return true;
    }
}
