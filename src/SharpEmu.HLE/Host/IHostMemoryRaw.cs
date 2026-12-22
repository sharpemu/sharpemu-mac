// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.HLE.Host;

/// <summary>Legacy scalar operations implemented by the canonical memory provider.</summary>
/// <remarks>
/// Raw flags/protection values retain the platform's existing compatibility
/// semantics. They are not neutral permissions, transferable between OSes,
/// or a native ownership receipt. Query preserves the complete legacy layout.
/// </remarks>
public interface IHostMemoryRaw : IHostMemory
{
    ulong AllocateRaw(ulong desiredAddress, ulong size, uint allocationType, uint rawProtection);
    bool FreeRaw(ulong address, ulong size, uint freeType);
    nuint QueryRaw(ulong address, out HostMemory.BasicInfo info);

    /// <summary>
    /// Writes a few bytes of code, at most a page, and leaves the pages with the protection they had. False when one of
    /// them is not this provider's or cannot be opened; nothing is written then.
    /// </summary>
    /// <remarks>
    /// Others open and close code pages too: guest memory does for every read of a title's execute-only code. A provider
    /// with a lock around its protection changes holds it from opening the pages to closing them. This default has none,
    /// so a page that another thread closes in between faults the write.
    /// </remarks>
    unsafe bool WriteCode(ulong address, ReadOnlySpan<byte> code)
    {
        if (code.IsEmpty || code.Length > Environment.SystemPageSize || QueryRaw(address, out var first) == 0 ||
            first.BaseAddress > address || first.RegionSize > ulong.MaxValue - first.BaseAddress)
        {
            return false;
        }

        // The code can cross into pages with another protection.
        var firstLength = Math.Min((ulong)code.Length, first.BaseAddress + first.RegionSize - address);
        var secondLength = (ulong)code.Length - firstLength;
        if (firstLength == 0 || !ProtectRaw(address, firstLength, HostMemory.PAGE_EXECUTE_READWRITE, out var firstProtection))
        {
            return false;
        }

        var secondProtection = 0u;
        var secondOpen = secondLength != 0 && ProtectRaw(address + firstLength, secondLength, HostMemory.PAGE_EXECUTE_READWRITE, out secondProtection);
        try
        {
            if (secondLength != 0 && !secondOpen)
            {
                return false;
            }

            code.CopyTo(new Span<byte>((void*)address, code.Length));
            return true;
        }
        finally
        {
            if (secondOpen)
            {
                ProtectRaw(address + firstLength, secondLength, secondProtection, out _);
            }

            ProtectRaw(address, firstLength, firstProtection, out _);
            FlushInstructionCache(address, (ulong)code.Length);
        }
    }
}
