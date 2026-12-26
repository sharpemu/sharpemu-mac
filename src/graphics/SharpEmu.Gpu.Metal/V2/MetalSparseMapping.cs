// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Tiles a sparse texture gains or loses, laid out as MTL4UpdateSparseTextureMappingOperation. The classic API picks the
/// heap's tiles itself and has no use for <see cref="HeapOffset"/>.
/// </summary>
[StructLayout(LayoutKind.Sequential)]
internal struct MetalSparseMapping
{
    public const nuint Map = 0;
    public const nuint Unmap = 1;

    public nuint Mode;

    // In tiles, like the offset.
    public MtlRegion Region;
    public nuint Level;
    public nuint Slice;
    public nuint HeapOffset;
}

/// <summary>
/// Makes the heap of a sparse texture live as long as the texture, and finds it again from the texture or a view of it:
/// on a Metal 4 queue the heap has to be resident wherever the texture is.
/// </summary>
internal static unsafe class MetalSparseHeap
{
    private const nuint AssociationRetain = 0x301;

    // The key the heap hangs off its texture by; only its address matters.
    private static readonly nint Key = (nint)NativeMemory.Alloc(1);

    private static volatile bool _any;

    /// <summary>The texture holds the heap from now on; the caller's reference stays the caller's.</summary>
    public static void Attach(nint texture, nint heap)
    {
        MetalV2Native.SetAssociatedObject(texture, Key, heap, AssociationRetain);
        _any = true;
    }

    /// <summary>The heap behind a texture or a view of one, or zero, as for any other object.</summary>
    public static nint Of(nint resource)
    {
        if (!_any)
        {
            return 0;
        }

        if (MetalNative.SendBool(resource, Sel.RespondsTo, Sel.ParentTexture))
        {
            for (var parent = resource; parent != 0; parent = MetalNative.Send(resource, Sel.ParentTexture))
            {
                resource = parent;
            }
        }

        return MetalV2Native.GetAssociatedObject(resource, Key);
    }

    private static class Sel
    {
        public static readonly nint RespondsTo = MetalNative.Selector("respondsToSelector:");
        public static readonly nint ParentTexture = MetalNative.Selector("parentTexture");
    }
}
