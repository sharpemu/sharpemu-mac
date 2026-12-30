// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu;
using SharpEmu.ShaderCompiler.Metal;

namespace SharpEmu.Gpu.Metal;

[StructLayout(LayoutKind.Sequential)]
internal struct CGSize
{
    public double Width;
    public double Height;
}

[StructLayout(LayoutKind.Sequential)]
internal struct MtlClearColor
{
    public double Red;
    public double Green;
    public double Blue;
    public double Alpha;
}

/// <summary>MTLTextureSwizzle.</summary>
internal enum MtlTextureSwizzle : byte
{
    Zero = 0,
    One = 1,
    Red = 2,
    Green = 3,
    Blue = 4,
    Alpha = 5,
}

/// <summary>MTLTextureSwizzleChannels: one MTLTextureSwizzle byte per output
/// channel (Zero=0, One=1, Red=2, Green=3, Blue=4, Alpha=5).</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct MtlTextureSwizzleChannels
{
    public byte Red;
    public byte Green;
    public byte Blue;
    public byte Alpha;
}

[StructLayout(LayoutKind.Sequential)]
internal struct MtlRegion
{
    public nuint X;
    public nuint Y;
    public nuint Z;
    public nuint Width;
    public nuint Height;
    public nuint Depth;
}

[StructLayout(LayoutKind.Sequential)]
internal struct MtlSize
{
    public nuint Width;
    public nuint Height;
    public nuint Depth;
}

[StructLayout(LayoutKind.Sequential)]
internal struct MtlOrigin
{
    public nuint X;
    public nuint Y;
    public nuint Z;
}

[StructLayout(LayoutKind.Sequential)]
internal struct NsRange
{
    public nuint Location;
    public nuint Length;
}

internal struct MtlScissorRect
{
    public nuint X;
    public nuint Y;
    public nuint Width;
    public nuint Height;
}

[StructLayout(LayoutKind.Sequential)]
internal struct MtlViewport
{
    public double OriginX;
    public double OriginY;
    public double Width;
    public double Height;
    public double ZNear;
    public double ZFar;
}

/// <summary>
/// Objective-C runtime access for the Metal presenter: QuartzCore and Metal
/// through objc_msgSend, with one LibraryImport overload per distinct native
/// signature. Dependency-free by design — this plus the OS frameworks is the entire
/// Metal path, which is what keeps it NativeAOT-clean.
/// </summary>
internal static partial class MetalNative
{
    private const string ObjCLibrary = "/usr/lib/libobjc.A.dylib";
    private const string MetalFramework = "/System/Library/Frameworks/Metal.framework/Metal";
    private const string QuartzCoreFramework = "/System/Library/Frameworks/QuartzCore.framework/QuartzCore";

    private static bool _frameworksLoaded;

    /// <summary>
    /// Makes QuartzCore classes visible to objc_getClass; Metal is
    /// pulled in by its own LibraryImport. Call once before any Class() lookup.
    /// </summary>
    public static void EnsureFrameworksLoaded()
    {
        if (_frameworksLoaded)
        {
            return;
        }

        CheckShaderCacheSize();
        NativeLibrary.Load(QuartzCoreFramework);
        _frameworksLoaded = true;
    }

    /// <summary>
    /// The largest size macOS's per-app Metal shader cache can have, in bytes: 1 GiB. It is
    /// also the size Metal uses when MTL_SHADER_CACHE_SIZE is not set.
    /// </summary>
    /// <remarks>
    /// The cache keeps the compiled form of MSL libraries up to its size. The size is for the
    /// whole bundle: every title and every build share it. When the cache was full, a
    /// Demon's Souls start after half an hour of other titles compiled the 143 prewarmed
    /// computes cold (43 s instead of 6 s) and some 50 graphics libraries on the GPU worker at
    /// about a second each (runs 20261016-174800-ds-base-2, 20261016-180157-ds-fixA-1).
    /// MTL_SHADER_CACHE_SIZE cannot prevent this. Metal changes each value above 1 GiB to
    /// 1 GiB, so SharpEmu does not set the variable. On macOS 27.2.1 a test app wrote 25000
    /// pipelines (about 1.6 GB) into one cache from one process. With the default size and
    /// with 3 GiB, functions.data stopped at the same 1411055616 bytes. With 512 MiB, it
    /// stopped at 704577536 bytes.
    /// </remarks>
    internal const long ShaderCacheMaximumBytes = 1L << 30;

    private const string ShaderCacheSizeVariable = "MTL_SHADER_CACHE_SIZE";

    // Metal reads this one after MTL_SHADER_CACHE_SIZE and, when it is set, uses it instead.
    private const string ShaderCacheSizeOverrideVariable = "FS_CACHE_SIZE";

    private static void CheckShaderCacheSize()
    {
        var name = ShaderCacheSizeOverrideVariable;
        var configured = getenv(name);
        if (configured == 0)
        {
            name = ShaderCacheSizeVariable;
            configured = getenv(name);
        }

        if (configured != 0 && ShaderCacheSizeWarning(name, Marshal.PtrToStringUTF8(configured) ?? string.Empty) is { } warning)
        {
            Console.Error.WriteLine(warning);
        }
    }

    /// <summary>
    /// The warning for a shader cache size variable Metal will not use as written: one that turns the
    /// cache off, or that gives another size than the text says. Null when Metal uses the size given.
    /// </summary>
    /// <remarks>
    /// Metal reads the value with strtol(value, NULL, 0) and keeps the low 32 bits of the result
    /// (disassembly of MTLCompilerFSCache's constructor and MTLGetEnvDefault, macOS 27.2.1). So the
    /// value may be hexadecimal or octal, text that is not a number reads as 0 (cache off), a unit
    /// suffix is ignored ("512M" is 512 bytes), and a value past the range of a long reads as the
    /// largest long, whose low 32 bits are above 1 GiB. The same call is made here.
    /// </remarks>
    internal static string? ShaderCacheSizeWarning(string name, string value)
    {
        var parsed = ParseAsMetalDoes(value, out var wholeValueRead);
        var effective = EffectiveShaderCacheBytes(unchecked((ulong)parsed));
        if (effective == 0)
        {
            return $"[METAL][WARN] {name}={value} turns macOS's Metal shader cache off: " +
                $"every start compiles every shader again. Use {ShaderCacheMaximumBytes} (1 GiB) or less.";
        }

        // A leading zero makes the value octal: "010" is 8 bytes, not the 10 its digits say.
        // strtol skips leading white space and a sign first, so " 010" and "+010" are 8 too.
        var readsAsAnotherNumber = long.TryParse(value,
            System.Globalization.NumberStyles.AllowLeadingWhite | System.Globalization.NumberStyles.AllowLeadingSign,
            System.Globalization.CultureInfo.InvariantCulture, out var decimalValue) && decimalValue != parsed;
        if (effective != parsed || !wholeValueRead || readsAsAnotherNumber)
        {
            return $"[METAL][WARN] {name}={value}: Metal uses {effective} bytes instead. " +
                $"The largest size is {ShaderCacheMaximumBytes} (1 GiB).";
        }

        return null;
    }

    private static unsafe long ParseAsMetalDoes(string value, out bool wholeValueRead)
    {
        var text = Marshal.StringToCoTaskMemUTF8(value);
        try
        {
            var parsed = strtol(text, out var end, 0);
            // A number followed by nothing: strtol stops at the first character it cannot use.
            wholeValueRead = end != text && *(byte*)end == 0;
            return parsed;
        }
        finally
        {
            Marshal.FreeCoTaskMem(text);
        }
    }

    /// <summary>
    /// The size, in bytes, that Metal uses for a MTL_SHADER_CACHE_SIZE value. 0 means that the
    /// cache is off.
    /// </summary>
    /// <remarks>
    /// Metal keeps only the low 32 bits of the value it parsed (ShaderCacheSizeWarning). It then
    /// changes a result above 1 GiB to 1 GiB. Thus 4 GiB and each multiple of 4 GiB turn the cache off, and 4 GiB + 1 MiB
    /// gives 1 MiB. On macOS 27.2.1 a test app wrote the same cache file sizes with 1 MiB and
    /// with 4 GiB + 1 MiB, and wrote no cache file with 4 GiB. With the cache off, each
    /// SharpEmu start compiles each shader again: the warm Demon's Souls boot took 55 s of
    /// prewarm and drew its first frame at 154 s (run 20261017-031602-ds-main-2).
    /// </remarks>
    internal static long EffectiveShaderCacheBytes(ulong requested) =>
        Math.Min(unchecked((uint)requested), ShaderCacheMaximumBytes);

    [LibraryImport("/usr/lib/libSystem.dylib", StringMarshalling = StringMarshalling.Utf8)]
    private static partial nint getenv(string name);

    [LibraryImport("/usr/lib/libSystem.dylib")]
    private static partial nint strtol(nint text, out nint end, int numberBase);

    [LibraryImport(MetalFramework)]
    public static partial nint MTLCreateSystemDefaultDevice();

    [LibraryImport(ObjCLibrary, StringMarshalling = StringMarshalling.Utf8)]
    private static partial nint objc_getClass(string name);

    [LibraryImport(ObjCLibrary, StringMarshalling = StringMarshalling.Utf8)]
    private static partial nint sel_registerName(string name);

    [LibraryImport(ObjCLibrary)]
    public static partial nint objc_autoreleasePoolPush();

    [LibraryImport(ObjCLibrary)]
    public static partial void objc_autoreleasePoolPop(nint pool);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial nint Send(nint receiver, nint selector);

    /// <summary>objc_msgSend for -gpuResourceID. MTLResourceID is a one-field
    /// 8-byte struct, returned in a register on the x86-64 ABI, so it maps to a
    /// ulong return — the value written into a Tier 2 argument buffer slot.</summary>
    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial ulong SendGpuResourceId(nint receiver, nint selector);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial nint Send(nint receiver, nint selector, nint argument);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial nint Send(nint receiver, nint selector, nint argument, ref nint error);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial nint Send(nint receiver, nint selector, nint argument0, nint argument1, ref nint error);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial nint SendAtIndex(nint receiver, nint selector, nuint index);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    [return: MarshalAs(UnmanagedType.I1)]
    public static partial bool SendBool(nint receiver, nint selector);

    /// <summary>One-argument BOOL sends, e.g. respondsToSelector:.</summary>
    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    [return: MarshalAs(UnmanagedType.I1)]
    public static partial bool SendBool(nint receiver, nint selector, nint argument);


    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial double SendDouble(nint receiver, nint selector);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial void SendVoidNow(nint receiver, nint selector);

    /// <remarks>
    /// Every release of the backend comes through here. While an encoder ring holds work that may name the object, the
    /// release is made behind that work (<see cref="V2.MetalEncodeRing.TryDefer(nint)"/>).
    /// </remarks>
    public static void SendVoid(nint receiver, nint selector)
    {
        if (selector == SelRelease && V2.MetalEncodeRing.TryDefer(receiver))
        {
            return;
        }

        SendVoidNow(receiver, selector);
    }

    /// <summary>Releases an object that no recorded work names any more.</summary>
    internal static void ReleaseNow(nint handle) => SendVoidNow(handle, SelRelease);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendVoid(nint receiver, nint selector, nint argument);

    /// <summary>Two-object-argument void sends, e.g. setObject:forKey:.</summary>
    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendVoid(nint receiver, nint selector, nint argument0, nint argument1);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendVoidBool(nint receiver, nint selector, [MarshalAs(UnmanagedType.I1)] bool argument);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendVoidNUInt(nint receiver, nint selector, nuint argument);

    // MTLLanguageVersion3_2: (major << 16) | minor. Texture atomics arrived in
    // MSL 3.1 and MTLCompileOptions still defaults to an older version, so every
    // site that compiles MSL asks for this one rather than taking the default.
    public const nuint MslLanguageVersion = (3 << 16) | 2;

    /// <summary>Pins the MSL version a library is compiled against.</summary>
    public static void SetMslLanguageVersion(nint options) =>
        SetMslLanguageVersion(options, MslLanguageVersion);

    /// <summary>Pins a library to a specific MSL version, for source that needs a newer one.</summary>
    public static void SetMslLanguageVersion(nint options, nuint version) =>
        SendVoidNUInt(options, Selector("setLanguageVersion:"), version);

    /// <summary>
    /// The compile options every translated-guest MSL library is built with: fast
    /// math off, because the translated GCN float semantics do not survive it, with the
    /// relaxed math mode on top (<see cref="MslMathMode"/>: contraction and reassociation
    /// allowed, NaN and infinity kept, library functions precise), an explicit language
    /// version so MSL 3.1+ features are available, and invariance preserved, so a
    /// [[position, invariant]] output is computed the same way in every program (a
    /// depth-EQUAL pass against a prepass depends on it).
    /// </summary>
    public static void ApplyMslCompileOptions(nint options)
    {
        SendVoidBool(options, Selector("setFastMathEnabled:"), false);
        ApplyMslMathMode(options, MslMathMode.Default);
        SendVoidBool(options, Selector("setPreserveInvariance:"), true);
        SetMslLanguageVersion(options);
    }

    /// <summary>Sets the math mode on a compile options object; a driver without the
    /// MSL 3.2 math-mode selectors keeps the safe mode setFastMathEnabled: false asked for.</summary>
    public static void ApplyMslMathMode(nint options, nuint mode)
    {
        if (mode == MslMathMode.Safe ||
            !SendBool(options, Selector("respondsToSelector:"), Selector("setMathMode:")))
        {
            return;
        }

        SendVoidNUInt(options, Selector("setMathMode:"), mode);
        if (SendBool(options, Selector("respondsToSelector:"), Selector("setMathFloatingPointFunctions:")))
        {
            SendVoidNUInt(options, Selector("setMathFloatingPointFunctions:"), MslMathMode.FunctionsPrecise);
        }
    }

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendVoidDouble(nint receiver, nint selector, double argument);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendVoidSize(nint receiver, nint selector, CGSize size);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendVoidClearColor(nint receiver, nint selector, MtlClearColor color);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendVoidBlendColor(
        nint receiver,
        nint selector,
        float red,
        float green,
        float blue,
        float alpha);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendVoidViewport(nint receiver, nint selector, MtlViewport viewport);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendSetAtIndex(nint receiver, nint selector, nint value, nuint index);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendCopyTextureSlice(nint receiver, nint selector, nint source,
        nuint sourceSlice, nuint sourceLevel, MtlOrigin sourceOrigin, MtlSize sourceSize,
        nint destination, nuint destinationSlice, nuint destinationLevel, MtlOrigin destinationOrigin);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial nint SendBuffer(nint receiver, nint selector, nint bytes, nuint length, nuint options);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial nint SendNewBuffer(nint receiver, nint selector, nuint length, nuint options);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendCopyTextureToBuffer(
        nint receiver,
        nint selector,
        nint sourceTexture,
        nuint sourceSlice,
        nuint sourceLevel,
        MtlOrigin sourceOrigin,
        MtlSize sourceSize,
        nint destinationBuffer,
        nuint destinationOffset,
        nuint destinationBytesPerRow,
        nuint destinationBytesPerImage);

    /// <summary>
    /// copyFromBuffer:...:toTexture:...:options: — the depth/stencil-aware upload. A
    /// combined depth-stencil texture has one plane per aspect, so the plane is chosen
    /// by MTLBlitOption rather than by the pixel format.
    /// </summary>
    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendCopyBufferToTextureOptions(
        nint receiver,
        nint selector,
        nint sourceBuffer,
        nuint sourceOffset,
        nuint sourceBytesPerRow,
        nuint sourceBytesPerImage,
        MtlSize sourceSize,
        nint destinationTexture,
        nuint destinationSlice,
        nuint destinationLevel,
        MtlOrigin destinationOrigin,
        nuint options);

    /// <summary>copyFromTexture:...:toBuffer:...:options: — the readback twin of
    /// <see cref="SendCopyBufferToTextureOptions"/>.</summary>
    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendCopyTextureToBufferOptions(
        nint receiver,
        nint selector,
        nint sourceTexture,
        nuint sourceSlice,
        nuint sourceLevel,
        MtlOrigin sourceOrigin,
        MtlSize sourceSize,
        nint destinationBuffer,
        nuint destinationOffset,
        nuint destinationBytesPerRow,
        nuint destinationBytesPerImage,
        nuint options);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendDispatch(
        nint receiver,
        nint selector,
        MtlSize threadgroups,
        MtlSize threadsPerThreadgroup);

    /// <summary>setBytes:length:atIndex: — per-dispatch constants without a ring
    /// buffer; Metal copies them into the encoder's own argument storage.</summary>
    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendSetBytes(nint receiver, nint selector, nint bytes, nuint length, nuint index);

    /// <summary>setConstantValue:type:atIndex: on MTLFunctionConstantValues.</summary>
    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendSetConstantValue(nint receiver, nint selector, nint value, nuint type, nuint index);

    /// <summary>objc_msgSend for the NSUInteger-returning property getters.</summary>
    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial nuint SendUInteger(nint receiver, nint selector);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial void SendSetBufferNative(nint receiver, nint selector, nint buffer, nuint offset, nuint index);

    /// <summary>
    /// setBuffer:offset:atIndex: and its stage forms. Under SHARPEMU_METAL_V2_BUFFER_LIVENESS=1 a buffer whose memory is
    /// already freed is reported with where it was released (MetalBufferLiveness) before the driver's retain of it
    /// crashes.
    /// </summary>
    public static void SendSetBuffer(nint receiver, nint selector, nint buffer, nuint offset, nuint index)
    {
        if (MetalBufferLiveness.Enabled && buffer != 0)
        {
            MetalBufferLiveness.CheckBound(buffer, selector, index);
        }

        SendSetBufferNative(receiver, selector, buffer, offset, index);
    }

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendFillBuffer(nint receiver, nint selector, nint buffer, NsRange range, byte value);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendCopyBuffer(nint receiver, nint selector, nint source, nuint sourceOffset, nint destination, nuint destinationOffset, nuint size);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendUseResource(nint receiver, nint selector, nint resource, nuint usage, nuint stages);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendUseResourceUsage(nint receiver, nint selector, nint resource, nuint usage);

    // useResources:count:usage: — a C array of resources in one message.
    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static unsafe partial void SendUseResources(nint receiver, nint selector, nint* resources, nuint count, nuint usage);

    // useResources:count:usage:stages:
    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static unsafe partial void SendUseResourcesStages(
        nint receiver, nint selector, nint* resources, nuint count, nuint usage, nuint stages);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial ulong SendGpuAddress(nint receiver, nint selector);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendVoidScissor(nint receiver, nint selector, MtlScissorRect rect);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendDrawPrimitivesInstanced(
        nint receiver,
        nint selector,
        nuint primitiveType,
        nuint vertexStart,
        nuint vertexCount,
        nuint instanceCount);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial nint SendTextureDescriptor(
        nint receiver,
        nint selector,
        nuint pixelFormat,
        nuint width,
        nuint height,
        [MarshalAs(UnmanagedType.I1)] bool mipmapped);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendReplaceRegion(
        nint receiver,
        nint selector,
        MtlRegion region,
        nuint mipmapLevel,
        nint bytes,
        nuint bytesPerRow);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendDrawPrimitives(
        nint receiver,
        nint selector,
        nuint primitiveType,
        nuint vertexStart,
        nuint vertexCount);

    public static nint Class(string name) => objc_getClass(name);

    // Objective-C selector identities are process-wide and permanent. Reuse the
    // native identity instead of marshalling/registering constant names on every
    // encoder call. Concurrent first use may register twice; both yield the same
    // identity, and no native object retain/release belongs to this cache.
    private static readonly ConcurrentDictionary<string, nint> Selectors = new(StringComparer.Ordinal);
    public static nint Selector(string name) => Selectors.TryGetValue(name, out var selector)
        ? selector
        : Selectors.GetOrAdd(name, static key => sel_registerName(key));

    // Behind the table it is looked up in: static fields are set in the order they are written.
    private static readonly nint SelRelease = Selector("release");

    /// <summary>Autoreleased NSString — only valid inside an autorelease pool
    /// unless the caller retains it.</summary>
    public static nint NsString(string value)
    {
        var utf8 = Marshal.StringToCoTaskMemUTF8(value);
        try
        {
            return Send(Class("NSString"), Selector("stringWithUTF8String:"), utf8);
        }
        finally
        {
            Marshal.FreeCoTaskMem(utf8);
        }
    }

    /// <summary>Reads an NSString's UTF-8 contents, or null if the handle is nil.</summary>
    public static string? ReadNsString(nint nsString)
    {
        if (nsString == 0)
        {
            return null;
        }

        var utf8 = Send(nsString, Selector("UTF8String"));
        return utf8 == 0 ? null : Marshal.PtrToStringUTF8(utf8);
    }

    public static string DescribeError(nint error)
    {
        if (error == 0)
        {
            return "unknown error";
        }

        var description = Send(error, Selector("localizedDescription"));
        var utf8 = Send(description, Selector("UTF8String"));
        return Marshal.PtrToStringUTF8(utf8) ?? "unknown error";
    }
}
