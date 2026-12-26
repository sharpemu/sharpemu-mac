// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.ComponentModel;
using System.Runtime.InteropServices;

namespace SharpEmu.Cpu.Translation;

/// <summary>
/// Executable memory that fills up from its start and is never reused, so an address in it stays good for as long as
/// any thread remembers it. <see cref="GuestCode"/> lets one thread at a time change it.
/// </summary>
/// <remarks>
/// MAP_JIT memory needs only the allow-jit entitlement. Pages cost nothing until something is written to them.
/// </remarks>
internal sealed unsafe partial class HostCodeMemory : IDisposable
{
    private const int ProtRead = 1;
    private const int ProtWrite = 2;
    private const int ProtExec = 4;
    private const int MapPrivate = 0x0002;
    private const int MapAnonymous = 0x1000;
    private const int MapJit = 0x0800;

    /// <summary>A branch has 26 bits for a signed distance in words: 128 MiB in either direction.</summary>
    private const nint Reach = 1 << 25;

    private readonly byte* _base;
    private readonly nuint _size;
    private nuint _used;
    private bool _disposed;

    public HostCodeMemory(nuint size)
    {
        if (!OperatingSystem.IsMacOS() || RuntimeInformation.ProcessArchitecture != Architecture.Arm64)
        {
            throw new PlatformNotSupportedException("Translated code runs only in a native arm64 macOS process.");
        }

        _size = size;
        var address = mmap(null, size, ProtRead | ProtWrite | ProtExec, MapPrivate | MapAnonymous | MapJit, -1, 0);
        if (address == (void*)-1)
        {
            throw new Win32Exception(Marshal.GetLastPInvokeError(), "mmap for translated code failed");
        }

        _base = (byte*)address;
    }

    public nuint BytesUsed => _used;

    public nint Start => (nint)_base;

    public nint End => (nint)(_base + _size);

    /// <summary>Where the next <see cref="Commit"/> will put its code.</summary>
    public nint NextAddress => (nint)_base + (nint)((_used + 15) & ~(nuint)15);

    public static bool CanReach(nint site, nint target) => (target - site) >> 2 is >= -Reach and < Reach;

    /// <summary>The b or bl instruction with its target replaced.</summary>
    public static uint Branch(uint instruction, nint site, nint target) => CanReach(site, target)
        ? (instruction & 0xFC00_0000) | ((uint)((target - site) >> 2) & 0x03FF_FFFF)
        : throw new ArgumentOutOfRangeException(nameof(target));

    /// <summary>
    /// Replaces single instructions in committed code, which other threads may be running: both the old and the new
    /// one have to be a b, bl or nop, the ones ARM allows this for.
    /// </summary>
    public static void Patch(ReadOnlySpan<CodePatch> patches)
    {
        fixed (CodePatch* first = patches)
        {
            sharpemu_jit_patch(first, (nuint)patches.Length);
        }
    }

    /// <summary>Copies finished code into executable memory and returns its address.</summary>
    public nint Commit(ReadOnlySpan<uint> code)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var target = NextAddress;
        var bytes = code.Length * sizeof(uint);
        if (target + bytes > End)
        {
            // Dropping translations here would need every guest thread to stop first.
            throw new InvalidOperationException($"The {_size >> 20} MiB for translated code are full.");
        }

        fixed (uint* source = code)
        {
            sharpemu_jit_write((void*)target, source, (nuint)bytes);
        }

        _used = (nuint)(target + bytes - (nint)_base);
        return target;
    }

    /// <summary>Leaves a gap, for tests of distances.</summary>
    public void Skip(nuint bytes) => _used += bytes;

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            munmap(_base, _size);
        }
    }

    [LibraryImport("libSystem.B.dylib", SetLastError = true)]
    private static partial void* mmap(void* address, nuint length, int protection, int flags, int descriptor, long offset);

    [LibraryImport("libsharpemu-translation.dylib")]
    private static partial void sharpemu_jit_write(void* target, void* code, nuint bytes);

    [LibraryImport("libsharpemu-translation.dylib")]
    private static partial void sharpemu_jit_patch(CodePatch* patches, nuint count);

    [LibraryImport("libSystem.B.dylib")]
    private static partial int munmap(void* address, nuint length);
}

/// <summary>struct code_patch in Native/jit-memory.c.</summary>
[StructLayout(LayoutKind.Sequential)]
internal readonly record struct CodePatch(nint Site, ulong Instruction);
