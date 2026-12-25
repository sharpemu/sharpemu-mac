// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// An Objective-C block made by hand: a global literal (<c>_NSConcreteGlobalBlock</c>,
/// <c>BLOCK_IS_GLOBAL</c>) whose <c>invoke</c> is an <see cref="UnmanagedCallersOnlyAttribute"/>
/// function. Copying or releasing one does nothing, so its memory stays the maker's, and what
/// follows the literal is still there when it is called: <see cref="Context"/>.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct MetalGlobalBlock
{
    // Block_private.h: BLOCK_IS_GLOBAL.
    private const int BlockIsGlobal = 1 << 28;

    private nint _isa;
    private int _flags;
    private int _reserved;
    private nint _invoke;
    private nint _descriptor;

    /// <summary>Whatever the block's function needs to know which block it was called through.</summary>
    public int Context;

    [StructLayout(LayoutKind.Sequential)]
    private struct BlockDescriptor
    {
        public nuint Reserved;
        public nuint Size;
    }

    /// <summary>A block around <paramref name="invoke"/>, or null when the process has no block runtime.</summary>
    public static MetalGlobalBlock* TryCreate(nint invoke, int context = 0)
    {
        if (!NativeLibrary.TryLoad("/usr/lib/libSystem.B.dylib", out var library) ||
            !NativeLibrary.TryGetExport(library, "_NSConcreteGlobalBlock", out var isa) ||
            isa == 0)
        {
            return null;
        }

        var descriptor = (BlockDescriptor*)NativeMemory.AllocZeroed((nuint)sizeof(BlockDescriptor));
        descriptor->Size = (nuint)sizeof(MetalGlobalBlock);
        var block = (MetalGlobalBlock*)NativeMemory.AllocZeroed((nuint)sizeof(MetalGlobalBlock));
        block->_isa = isa;
        block->_flags = BlockIsGlobal;
        block->_invoke = invoke;
        block->_descriptor = (nint)descriptor;
        block->Context = context;
        return block;
    }
}
