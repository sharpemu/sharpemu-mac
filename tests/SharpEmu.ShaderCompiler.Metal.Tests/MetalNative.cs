// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Minimal Metal.framework access via objc_msgSend — just enough to compile MSL source
/// with the OS runtime compiler and dispatch a single-thread compute kernel. Kept
/// dependency-free on purpose; object lifetimes lean on process teardown, which is fine
/// for a test host.
/// </summary>
internal static partial class MetalNative
{
    private const string ObjCLibrary = "/usr/lib/libobjc.A.dylib";
    private const string MetalFramework = "/System/Library/Frameworks/Metal.framework/Metal";

    // MTLLanguageVersion3_2: (major << 16) | minor. Texture atomics arrived in
    // MSL 3.1 and the default version is older, so the backend asks for this one
    // explicitly and the harness has to match it.
    private const nuint MslLanguageVersion = (3 << 16) | 2;

    [StructLayout(LayoutKind.Sequential)]
    private struct MtlSize
    {
        public nuint Width;
        public nuint Height;
        public nuint Depth;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MtlRegion
    {
        public nuint X, Y, Z, Width, Height, Depth;
    }

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial void SendInteger(nint receiver, nint selector, nuint value);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial void SendReplace(nint receiver, nint selector, MtlRegion region,
        nuint level, nuint slice, nint bytes, nuint rowBytes, nuint imageBytes);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial void SendReadTexture(nint receiver, nint selector, nint bytes,
        nuint rowBytes, nuint imageBytes, MtlRegion region, nuint level, nuint slice);

    [LibraryImport(MetalFramework)]
    private static partial nint MTLCreateSystemDefaultDevice();

    [LibraryImport(ObjCLibrary)]
    private static partial nint objc_autoreleasePoolPush();

    [LibraryImport(ObjCLibrary)]
    private static partial void objc_autoreleasePoolPop(nint pool);

    [LibraryImport(ObjCLibrary, StringMarshalling = StringMarshalling.Utf8)]
    private static partial nint objc_getClass(string name);

    [LibraryImport(ObjCLibrary, StringMarshalling = StringMarshalling.Utf8)]
    private static partial nint sel_registerName(string name);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial nint Send(nint receiver, nint selector);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial nint Send(nint receiver, nint selector, nint argument);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial nint Send(nint receiver, nint selector, nint argument0, nint argument1, ref nint error);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial nint Send(nint receiver, nint selector, nint argument, ref nint error);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial nint SendBuffer(nint receiver, nint selector, nint bytes, nuint length, nuint options);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial void SendVoid(nint receiver, nint selector);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial void SendVoid(nint receiver, nint selector, nint argument);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial void SendVoidBool(nint receiver, nint selector, [MarshalAs(UnmanagedType.I1)] bool argument);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial void SendVoidUInt(nint receiver, nint selector, nuint argument);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial void SendSetBuffer(nint receiver, nint selector, nint buffer, nuint offset, nuint index);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial void SendDispatch(nint receiver, nint selector, MtlSize threadgroups, MtlSize threadsPerThreadgroup);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial void SendUseResource(nint receiver, nint selector, nint resource, nuint usage);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial ulong SendULong(nint receiver, nint selector);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial void SendDraw(nint receiver, nint selector, nuint primitive, nuint start, nuint count);

    // MTLResourceUsageRead | MTLResourceUsageWrite for buffers reached through an argument buffer.
    private const nuint ReadWriteUsage = 3;

    private static readonly Lazy<nint> Device = new(() =>
        OperatingSystem.IsMacOS() ? MTLCreateSystemDefaultDevice() : 0);

    // Whether device tests may execute. Hosted CI macOS runners only expose "Apple Paravirtual
    // device": it compiles MSL, but lacks parts of the Metal API the execution tests drive (its
    // render encoder has no setMeshBuffer, and calling it kills the test host). That device does
    // not count as available unless the device gate demands one, in which case it is used and
    // any gap fails loudly. Compile-only paths keep using Device directly.
    public static bool IsAvailable { get; } = Device.Value != 0 && (
        Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1" ||
        !(Marshal.PtrToStringUTF8(Send(Send(Device.Value, Selector("name")), Selector("UTF8String")))
            ?.Contains("Paravirtual", StringComparison.OrdinalIgnoreCase) ?? false));

    private static nint Selector(string name) => sel_registerName(name);

    private static nint NsString(string value)
    {
        var utf8 = Marshal.StringToCoTaskMemUTF8(value);
        try
        {
            return Send(objc_getClass("NSString"), Selector("stringWithUTF8String:"), utf8);
        }
        finally
        {
            Marshal.FreeCoTaskMem(utf8);
        }
    }

    private static string DescribeError(nint error)
    {
        if (error == 0)
        {
            return "unknown error";
        }

        var description = Send(error, Selector("localizedDescription"));
        var utf8 = Send(description, Selector("UTF8String"));
        return Marshal.PtrToStringUTF8(utf8) ?? "unknown error";
    }

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    [return: MarshalAs(UnmanagedType.I1)]
    private static partial bool RespondsTo(nint receiver, nint selector, nint argument);

    private static bool RespondsTo(nint receiver, nint selector) =>
        RespondsTo(receiver, Selector("respondsToSelector:"), selector);

    /// <summary>The emulator's math mode on a compile options object (MetalNative.ApplyMslMathMode
    /// in the Metal backend), so the harness compiles the way the backend does.</summary>
    public static void ApplyMathMode(nint options, nuint mode)
    {
        if (mode == MslMathMode.Safe ||
            !RespondsTo(options, Selector("setMathMode:")))
        {
            return;
        }

        SendVoidUInt(options, Selector("setMathMode:"), mode);
        if (RespondsTo(options, Selector("setMathFloatingPointFunctions:")))
        {
            SendVoidUInt(options, Selector("setMathFloatingPointFunctions:"), MslMathMode.FunctionsPrecise);
        }
    }

    /// <summary>Compiles MSL source with the OS runtime compiler.</summary>
    public static bool TryCompileLibrary(string source, out nint library, out string error, nuint? mathMode = null)
    {
        library = 0;
        error = string.Empty;

        // Metal defaults to fast-math; GCN float semantics do not survive it, so the
        // harness compiles the way a real Metal backend must: fast-math off, and
        // the same language version the backend asks for so a feature that needs
        // MSL 3.1 or later (texture atomics) compiles here too.
        var options = Send(Send(objc_getClass("MTLCompileOptions"), Selector("alloc")), Selector("init"));
        SendVoidBool(options, Selector("setFastMathEnabled:"), false);
        ApplyMathMode(options, mathMode ?? MslMathMode.Default);
        SendVoidUInt(options, Selector("setLanguageVersion:"), MslLanguageVersion);

        nint nsError = 0;
        library = Send(
            Device.Value,
            Selector("newLibraryWithSource:options:error:"),
            NsString(source),
            options,
            ref nsError);
        SendVoid(options, Selector("release"));
        if (library == 0)
        {
            error = DescribeError(nsError);
            return false;
        }

        return true;
    }

    /// <summary>Runs a kernel compiled through a compile request: the argument buffer
    /// is filled directly from the layout with the data buffer's address and length
    /// (every buffer field points at the one data buffer), push data at slot 1.</summary>
    public static bool TryExecuteWithArgumentBuffer(
        nint library,
        string entryPoint,
        byte[] bufferContents,
        byte[] pushData,
        Gen5MslArgumentLayout layout,
        uint threadsPerThreadgroup,
        out byte[] result,
        out string error,
        nint texture = 0,
        nint sampler = 0)
    {
        return TryExecuteWithArgumentBuffer(
            library, entryPoint, bufferContents, pushData, layout, threadsPerThreadgroup,
            out result, out _, out error, texture, sampler);
    }

    /// <summary>
    /// As above, and also reports the step-report word the dispatcher increments when it
    /// runs out of steps — the same word the v2 host binds and reads back per shader hash.
    /// </summary>
    public static bool TryExecuteWithArgumentBuffer(
        nint library,
        string entryPoint,
        byte[] bufferContents,
        byte[] pushData,
        Gen5MslArgumentLayout layout,
        uint threadsPerThreadgroup,
        out byte[] result,
        out uint stepCapHits,
        out string error,
        nint texture = 0,
        nint sampler = 0,
        uint threadgroupCount = 1,
        IReadOnlyList<DeviceTable>? tables = null,
        IReadOnlyList<DeviceTable>? bindlessTables = null,
        Func<DescriptorBindingKind, nint>? textureOfClass = null,
        IReadOnlyList<(uint Index, uint Value)>? constants = null,
        (DeviceTable Elements, DeviceTable Feedback)? heap = null,
        DeviceTable? callFaults = null,
        Func<int, bool>? nullBuffer = null,
        Func<int, nint>? samplerOfElement = null,
        Func<DescriptorBindingKind, int, nint>? textureOfElement = null,
        uint[]? pairLockWords = null)
    {
        result = [];
        stepCapHits = 0;
        // Every object made for this one execution is released when it returns, and the autoreleased
        // ones (strings, the command buffer and encoder) are drained: a test runs this thousands of times.
        var pool = objc_autoreleasePoolPush();
        var made = new List<nint>(5);
        try
        {
            return ExecuteWithArgumentBuffer(
                library, entryPoint, bufferContents, pushData, layout, threadsPerThreadgroup, made,
                out result, out stepCapHits, out error, texture, sampler, threadgroupCount, tables, bindlessTables,
                textureOfClass, constants, heap, callFaults, nullBuffer, samplerOfElement, textureOfElement, pairLockWords);
        }
        finally
        {
            foreach (var created in made)
            {
                SendVoid(created, Selector("release"));
            }

            objc_autoreleasePoolPop(pool);
        }
    }

    // The argument buffer of one execution: every buffer field points at the one data buffer.
    private static byte[] FillArguments(
        Gen5MslArgumentLayout layout,
        ulong address,
        uint dataLength,
        ulong stepReportAddress,
        ulong pairLocksAddress,
        nint texture = 0,
        nint sampler = 0,
        IReadOnlyList<DeviceTable>? tables = null,
        IReadOnlyList<DeviceTable>? bindlessTables = null,
        Func<DescriptorBindingKind, nint>? textureOfClass = null,
        (DeviceTable Elements, DeviceTable Feedback)? heap = null,
        DeviceTable? callFaults = null,
        Func<int, bool>? nullBuffer = null,
        Func<int, nint>? samplerOfElement = null,
        Func<DescriptorBindingKind, int, nint>? textureOfElement = null)
    {
        var arguments = new byte[Math.Max(layout.ByteSize, 8)];
        foreach (var field in layout.Fields)
        {
            for (var element = 0; element < field.Count; element++)
            {
                switch (field.FieldKind)
                {
                    case MslArgumentFieldKind.BufferPointers:
                        // A null V# binds as the host binds it: no address and (below) a length of 0.
                        BitConverter.TryWriteBytes(arguments.AsSpan((int)field.ByteOffset + (element * 8)),
                            nullBuffer?.Invoke(element) == true ? 0ul : address);
                        break;
                    case MslArgumentFieldKind.Textures:
                        BitConverter.TryWriteBytes(arguments.AsSpan((int)field.ByteOffset + (element * 8)),
                            SendULong(textureOfElement?.Invoke(field.Kind, element) ?? textureOfClass?.Invoke(field.Kind) ?? texture,
                                Selector("gpuResourceID")));
                        break;
                    case MslArgumentFieldKind.BindlessImageTables:
                        // One device handle table per slot, in slot order.
                        BitConverter.TryWriteBytes(arguments.AsSpan((int)field.ByteOffset + (element * 8)),
                            SendULong(bindlessTables![element].Buffer, Selector("gpuAddress")));
                        break;
                    case MslArgumentFieldKind.Samplers:
                        BitConverter.TryWriteBytes(arguments.AsSpan((int)field.ByteOffset + (element * 8)),
                            SendULong(samplerOfElement?.Invoke(element) ?? sampler, Selector("gpuResourceID")));
                        break;
                    case MslArgumentFieldKind.BindlessHeapElements:
                        BitConverter.TryWriteBytes(arguments.AsSpan((int)field.ByteOffset), SendULong(heap!.Value.Elements.Buffer, Selector("gpuAddress")));
                        break;
                    case MslArgumentFieldKind.BindlessHeapFeedback:
                        BitConverter.TryWriteBytes(arguments.AsSpan((int)field.ByteOffset), SendULong(heap!.Value.Feedback.Buffer, Selector("gpuAddress")));
                        break;
                    case MslArgumentFieldKind.BufferByteCounts:
                        BitConverter.TryWriteBytes(arguments.AsSpan((int)field.ByteOffset + (element * 4)),
                            nullBuffer?.Invoke(element) == true ? 0u : dataLength);
                        break;
                    case MslArgumentFieldKind.StepReport:
                        BitConverter.TryWriteBytes(arguments.AsSpan((int)field.ByteOffset), stepReportAddress);
                        break;
                    case MslArgumentFieldKind.PairLocks:
                        BitConverter.TryWriteBytes(arguments.AsSpan((int)field.ByteOffset), pairLocksAddress);
                        break;
                    case MslArgumentFieldKind.CallFaults:
                        // The call fault report of a linked program, or none (the shader skips the report).
                        BitConverter.TryWriteBytes(arguments.AsSpan((int)field.ByteOffset),
                            callFaults is { } faults ? SendULong(faults.Buffer, Selector("gpuAddress")) : 0ul);
                        break;
                    case MslArgumentFieldKind.Pointer:
                        // A read-only table the host fills before the encode: the user
                        // data words, the flattened resource table, the address ranges.
                        // Zero-filled here, which is what an untouched one holds, unless
                        // the caller supplies the binding's table.
                        BitConverter.TryWriteBytes(
                            arguments.AsSpan((int)field.ByteOffset),
                            FindTable(tables, field.Kind) is { } table ? SendULong(table.Buffer, Selector("gpuAddress")) + table.Offset : SharedTableAddress());
                        break;
                    case MslArgumentFieldKind.Word:
                        BitConverter.TryWriteBytes(
                            arguments.AsSpan((int)field.ByteOffset),
                            FindTable(tables, field.Kind) is { } counted ? counted.Count : SharedTableDwords);
                        break;
                }
            }
        }

        return arguments;
    }

    private static bool ExecuteWithArgumentBuffer(
        nint library,
        string entryPoint,
        byte[] bufferContents,
        byte[] pushData,
        Gen5MslArgumentLayout layout,
        uint threadsPerThreadgroup,
        List<nint> made,
        out byte[] result,
        out uint stepCapHits,
        out string error,
        nint texture,
        nint sampler,
        uint threadgroupCount,
        IReadOnlyList<DeviceTable>? tables,
        IReadOnlyList<DeviceTable>? bindlessTables,
        Func<DescriptorBindingKind, nint>? textureOfClass,
        IReadOnlyList<(uint Index, uint Value)>? constants,
        (DeviceTable Elements, DeviceTable Feedback)? heap,
        DeviceTable? callFaults,
        Func<int, bool>? nullBuffer,
        Func<int, nint>? samplerOfElement,
        Func<DescriptorBindingKind, int, nint>? textureOfElement,
        uint[]? pairLockWords)
    {
        result = [];
        stepCapHits = 0;
        var buffer = Made(made, SharedBuffer(bufferContents));
        if (buffer == 0)
        {
            error = "failed to create the data buffer";
            return false;
        }

        var address = SendULong(buffer, Selector("gpuAddress"));
        var stepReport = Made(made, SharedBuffer(new byte[sizeof(uint)]));
        if (stepReport == 0)
        {
            error = "failed to create the step-report buffer";
            return false;
        }

        var stepReportAddress = SendULong(stepReport, Selector("gpuAddress"));
        // The pair-lock table the v2 host binds for every program: zeroed, unless the caller gives its words, which then
        // come back as the program left them.
        var pairLockBytes = new byte[Gen5MslArgumentLayout.PairLockTableWords * sizeof(uint)];
        MemoryMarshal.AsBytes(pairLockWords.AsSpan()).CopyTo(pairLockBytes);
        var pairLocks = Made(made, SharedBuffer(pairLockBytes));
        if (pairLocks == 0)
        {
            error = "failed to create the pair-lock table";
            return false;
        }

        var pairLocksAddress = SendULong(pairLocks, Selector("gpuAddress"));
        var arguments = FillArguments(layout, address, (uint)bufferContents.Length, stepReportAddress, pairLocksAddress,
            texture, sampler, tables, bindlessTables, textureOfClass, heap, callFaults, nullBuffer, samplerOfElement,
            textureOfElement);

        var argumentBuffer = Made(made, SharedBuffer(arguments));
        var pushBuffer = Made(made, SharedBuffer(pushData.Length == 0 ? new byte[4] : pushData));
        if (argumentBuffer == 0 || pushBuffer == 0)
        {
            error = "failed to create the argument or push buffer";
            return false;
        }

        if (!RunKernel(
                library,
                entryPoint,
                [(argumentBuffer, (nuint)Gen5MslArgumentLayout.ResourcesBufferIndex), (pushBuffer, (nuint)Gen5MslArgumentLayout.PushDataBufferIndex)],
                [
                    buffer, stepReport, pairLocks, SharedTable.Value,
                    .. texture == 0 ? Array.Empty<nint>() : [texture],
                    .. (tables ?? []).SelectMany(static table => (nint[])[table.Buffer, .. table.Residents]),
                    .. (bindlessTables ?? []).SelectMany(static table => (nint[])[table.Buffer, .. table.Residents]),
                    .. heap is { } heapTables
                        ? (nint[])[heapTables.Elements.Buffer, .. heapTables.Elements.Residents, heapTables.Feedback.Buffer]
                        : [],
                    .. callFaults is { } faultTable ? (nint[])[faultTable.Buffer] : [],
                    .. textureOfClass is null ? Array.Empty<nint>() : layout.Fields
                        .Where(static field => field.FieldKind == MslArgumentFieldKind.Textures)
                        .Select(field => textureOfClass(field.Kind)).Where(static bound => bound != 0).Distinct(),
                    .. textureOfElement is null ? Array.Empty<nint>() : layout.Fields
                        .Where(static field => field.FieldKind == MslArgumentFieldKind.Textures)
                        .SelectMany(field => Enumerable.Range(0, (int)field.Count).Select(element => textureOfElement(field.Kind, element)))
                        .Where(static bound => bound != 0).Distinct(),
                ],
                threadsPerThreadgroup,
                buffer,
                bufferContents.Length,
                out result,
                out error,
                threadgroupCount,
                constants))
        {
            return false;
        }

        var stepContents = Send(stepReport, Selector("contents"));
        if (stepContents == 0)
        {
            error = "step-report contents unavailable after execution";
            return false;
        }

        stepCapHits = unchecked((uint)Marshal.ReadInt32(stepContents));
        if (pairLockWords is not null)
        {
            var left = new int[pairLockWords.Length];
            Marshal.Copy(Send(pairLocks, Selector("contents")), left, 0, left.Length);
            MemoryMarshal.Cast<int, uint>(left).CopyTo(pairLockWords);
        }

        return true;
    }

    /// <summary>Float RGBA fixture with one distinct value per texel/mip/layer.
    /// Texture type is the actual MSL backing (1D guest images use height-one2D).</summary>
    public static nint CreateFloatTexture(uint type, uint width, uint height, uint layers,
        uint depth, IReadOnlyList<byte[]> mipBytes)
    {
        var descriptor = Send(Send(objc_getClass("MTLTextureDescriptor"), Selector("alloc")), Selector("init"));
        SendInteger(descriptor, Selector("setPixelFormat:"), 125); // RGBA32Float
        SendInteger(descriptor, Selector("setTextureType:"), type);
        SendInteger(descriptor, Selector("setWidth:"), width);
        SendInteger(descriptor, Selector("setHeight:"), height);
        SendInteger(descriptor, Selector("setDepth:"), depth);
        SendInteger(descriptor, Selector("setArrayLength:"), layers);
        SendInteger(descriptor, Selector("setMipmapLevelCount:"), (nuint)mipBytes.Count);
        SendInteger(descriptor, Selector("setStorageMode:"), 0);
        SendInteger(descriptor, Selector("setUsage:"), 3);
        var texture = Send(Device.Value, Selector("newTextureWithDescriptor:"), descriptor);
        if (texture == 0) throw new InvalidOperationException("Failed to create fixture texture.");
        for (uint level = 0; level < mipBytes.Count; level++)
        {
            var w = Math.Max(width >> (int)level, 1u);
            var h = Math.Max(height >> (int)level, 1u);
            var d = Math.Max(depth >> (int)level, 1u);
            var imageBytes = w * h * 16;
            unsafe
            {
                fixed (byte* bytes = mipBytes[(int)level])
                {
                    for (uint layer = 0; layer < layers; layer++)
                    {
                        SendReplace(texture, Selector("replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:"),
                            new MtlRegion { Width = w, Height = h, Depth = d }, level, layer,
                            (nint)(bytes + layer * imageBytes), w * 16, type == 7 ? imageBytes : 0);
                    }
                }
            }
        }
        return texture;
    }

    /// <summary>
    /// A single-level R32Uint 2D texture a shader may run atomics on. Metal
    /// allows a texture atomic only on an R32Uint/R32Sint (or R64Uint) texture
    /// created with MTLTextureUsageShaderAtomic, which is usage bit 5.
    /// </summary>
    public static nint CreateAtomicUintTexture(
        uint width, uint height, IReadOnlyList<uint> texels, nuint usage = 1 | 2 | 32)
    {
        const nuint R32Uint = 53;
        var descriptor = Send(Send(objc_getClass("MTLTextureDescriptor"), Selector("alloc")), Selector("init"));
        SendInteger(descriptor, Selector("setPixelFormat:"), R32Uint);
        SendInteger(descriptor, Selector("setTextureType:"), 2); // MTLTextureType2D
        SendInteger(descriptor, Selector("setWidth:"), width);
        SendInteger(descriptor, Selector("setHeight:"), height);
        SendInteger(descriptor, Selector("setDepth:"), 1);
        SendInteger(descriptor, Selector("setArrayLength:"), 1);
        SendInteger(descriptor, Selector("setMipmapLevelCount:"), 1);
        SendInteger(descriptor, Selector("setStorageMode:"), 0);
        SendInteger(descriptor, Selector("setUsage:"), usage);
        var texture = Send(Device.Value, Selector("newTextureWithDescriptor:"), descriptor);
        if (texture == 0)
        {
            throw new InvalidOperationException(
                "Failed to create an atomic R32Uint fixture texture; MTLTextureUsageShaderAtomic needs macOS 14 or later.");
        }

        var bytes = new byte[width * height * sizeof(uint)];
        for (var index = 0; index < texels.Count; index++)
        {
            System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(index * sizeof(uint)), texels[index]);
        }

        unsafe
        {
            fixed (byte* raw = bytes)
            {
                SendReplace(texture, Selector("replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:"),
                    new MtlRegion { Width = width, Height = height, Depth = 1 }, 0, 0,
                    (nint)raw, width * sizeof(uint), 0);
            }
        }

        return texture;
    }

    /// <summary>
    /// A single-level RG32Uint 2D texture for 64-bit texture atomics, which Metal runs on
    /// RG32Uint textures created with MTLTextureUsageShaderAtomic. Each texel is one ulong.
    /// </summary>
    public static nint CreateAtomicUlongTexture(
        uint width, uint height, IReadOnlyList<ulong> texels, nuint usage = 1 | 2 | 32)
    {
        const nuint RG32Uint = 103;
        var descriptor = Send(Send(objc_getClass("MTLTextureDescriptor"), Selector("alloc")), Selector("init"));
        SendInteger(descriptor, Selector("setPixelFormat:"), RG32Uint);
        SendInteger(descriptor, Selector("setTextureType:"), 2); // MTLTextureType2D
        SendInteger(descriptor, Selector("setWidth:"), width);
        SendInteger(descriptor, Selector("setHeight:"), height);
        SendInteger(descriptor, Selector("setDepth:"), 1);
        SendInteger(descriptor, Selector("setArrayLength:"), 1);
        SendInteger(descriptor, Selector("setMipmapLevelCount:"), 1);
        SendInteger(descriptor, Selector("setStorageMode:"), 0);
        SendInteger(descriptor, Selector("setUsage:"), usage);
        var texture = Send(Device.Value, Selector("newTextureWithDescriptor:"), descriptor);
        if (texture == 0)
        {
            throw new InvalidOperationException("Failed to create an atomic RG32Uint fixture texture.");
        }

        var bytes = new byte[width * height * sizeof(ulong)];
        for (var index = 0; index < texels.Count; index++)
        {
            System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(bytes.AsSpan(index * sizeof(ulong)), texels[index]);
        }

        unsafe
        {
            fixed (byte* raw = bytes)
            {
                SendReplace(texture, Selector("replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:"),
                    new MtlRegion { Width = width, Height = height, Depth = 1 }, 0, 0,
                    (nint)raw, width * sizeof(ulong), 0);
            }
        }

        return texture;
    }

    public static ulong[] ReadAtomicUlongTexture(nint texture, uint width, uint height)
    {
        var bytes = new byte[width * height * sizeof(ulong)];
        unsafe
        {
            fixed (byte* raw = bytes)
            {
                SendReadTexture(texture, Selector("getBytes:bytesPerRow:bytesPerImage:fromRegion:mipmapLevel:slice:"),
                    (nint)raw, width * sizeof(ulong), 0,
                    new MtlRegion { Width = width, Height = height, Depth = 1 }, 0, 0);
            }
        }

        var texels = new ulong[width * height];
        for (var index = 0; index < texels.Length; index++)
        {
            texels[index] = System.Buffers.Binary.BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan(index * sizeof(ulong)));
        }

        return texels;
    }

    public static uint[] ReadAtomicUintTexture(nint texture, uint width, uint height)
    {
        var bytes = new byte[width * height * sizeof(uint)];
        unsafe
        {
            fixed (byte* raw = bytes)
            {
                SendReadTexture(texture, Selector("getBytes:bytesPerRow:bytesPerImage:fromRegion:mipmapLevel:slice:"),
                    (nint)raw, width * sizeof(uint), 0,
                    new MtlRegion { Width = width, Height = height, Depth = 1 }, 0, 0);
            }
        }

        var texels = new uint[width * height];
        for (var index = 0; index < texels.Length; index++)
        {
            texels[index] = System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(index * sizeof(uint)));
        }

        return texels;
    }

    public static byte[] ReadFloatTexture(nint texture, uint width, uint height, uint layers, uint depth)
    {
        var data = new byte[width * height * layers * depth * 16];
        unsafe
        {
            fixed (byte* bytes = data)
            {
                for (uint layer = 0; layer < layers; layer++)
                {
                    SendReadTexture(texture, Selector("getBytes:bytesPerRow:bytesPerImage:fromRegion:mipmapLevel:slice:"),
                        (nint)(bytes + layer * width * height * 16), width * 16, depth > 1 ? width * height * 16 : 0,
                        new MtlRegion { Width = width, Height = height, Depth = depth }, 0, layer);
                }
            }
        }
        return data;
    }

    /// <summary>
    /// A private RGBA32Float multisampled texture (2D, or a 2D array when
    /// <paramref name="layers"/> exceeds one) whose sample s of texel (x, y) in layer l holds
    /// l * 1000 + s * 100 + y * 10 + x plus the channel index. A multisampled texture cannot
    /// be uploaded, so each layer is drawn by a per-sample fragment shader.
    /// </summary>
    public static nint CreateMultisampleFloatTexture(uint width, uint height, uint samples, uint layers)
    {
        const string source = """
            #include <metal_stdlib>
            using namespace metal;
            struct Fill { float4 position [[position]]; };
            vertex Fill fill_vertex(uint id [[vertex_id]])
            {
                float2 corner = float2((id << 1) & 2u, id & 2u);
                return { float4(corner * 2.0f - 1.0f, 0.0f, 1.0f) };
            }
            fragment float4 fill_fragment(Fill in [[stage_in]], uint sample [[sample_id]], constant uint& layer [[buffer(0)]])
            {
                float2 texel = floor(in.position.xy);
                float value = float(layer) * 1000.0f + float(sample) * 100.0f + texel.y * 10.0f + texel.x;
                return float4(value, value + 1.0f, value + 2.0f, value + 3.0f);
            }
            """;
        if (!TryCompileLibrary(source, out var library, out var error))
        {
            throw new InvalidOperationException($"MSAA fill shader: {error}");
        }

        var descriptor = Send(Send(objc_getClass("MTLTextureDescriptor"), Selector("alloc")), Selector("init"));
        SendInteger(descriptor, Selector("setPixelFormat:"), 125); // RGBA32Float
        SendInteger(descriptor, Selector("setTextureType:"), layers > 1 ? 8u : 4u); // 2DMultisample(Array)
        SendInteger(descriptor, Selector("setWidth:"), width);
        SendInteger(descriptor, Selector("setHeight:"), height);
        SendInteger(descriptor, Selector("setDepth:"), 1);
        SendInteger(descriptor, Selector("setArrayLength:"), layers);
        SendInteger(descriptor, Selector("setSampleCount:"), samples);
        SendInteger(descriptor, Selector("setStorageMode:"), 2); // private
        SendInteger(descriptor, Selector("setUsage:"), 1 | 4); // shader read, render target
        var texture = Send(Device.Value, Selector("newTextureWithDescriptor:"), descriptor);
        if (texture == 0) throw new InvalidOperationException("Failed to create the multisampled fixture texture.");

        var pipelineDescriptor = Send(Send(objc_getClass("MTLRenderPipelineDescriptor"), Selector("alloc")), Selector("init"));
        SendVoid(pipelineDescriptor, Selector("setVertexFunction:"), Send(library, Selector("newFunctionWithName:"), NsString("fill_vertex")));
        SendVoid(pipelineDescriptor, Selector("setFragmentFunction:"), Send(library, Selector("newFunctionWithName:"), NsString("fill_fragment")));
        SendInteger(pipelineDescriptor, Selector("setRasterSampleCount:"), samples);
        var colorDescriptor = Send(Send(pipelineDescriptor, Selector("colorAttachments")), Selector("objectAtIndexedSubscript:"), 0);
        SendInteger(colorDescriptor, Selector("setPixelFormat:"), 125);
        nint pipelineError = 0;
        var pipeline = Send(Device.Value, Selector("newRenderPipelineStateWithDescriptor:error:"), pipelineDescriptor, ref pipelineError);
        if (pipeline == 0) throw new InvalidOperationException($"MSAA fill pipeline: {DescribeError(pipelineError)}");

        var queue = SharedQueue.Value;
        var commandBuffer = Send(queue, Selector("commandBuffer"));
        for (uint layer = 0; layer < layers; layer++)
        {
            var pass = Send(objc_getClass("MTLRenderPassDescriptor"), Selector("renderPassDescriptor"));
            var attachment = Send(Send(pass, Selector("colorAttachments")), Selector("objectAtIndexedSubscript:"), 0);
            SendVoid(attachment, Selector("setTexture:"), texture);
            SendInteger(attachment, Selector("setSlice:"), layer);
            SendInteger(attachment, Selector("setLoadAction:"), 0); // don't care: every sample is drawn
            SendInteger(attachment, Selector("setStoreAction:"), 1); // store
            var encoder = Send(commandBuffer, Selector("renderCommandEncoderWithDescriptor:"), pass);
            SendVoid(encoder, Selector("setRenderPipelineState:"), pipeline);
            unsafe
            {
                var value = layer;
                SendSetBuffer(encoder, Selector("setFragmentBytes:length:atIndex:"), (nint)(&value), sizeof(uint), 0);
            }

            SendDraw(encoder, Selector("drawPrimitives:vertexStart:vertexCount:"), 3, 0, 3); // triangles
            SendVoid(encoder, Selector("endEncoding"));
        }

        SendVoid(commandBuffer, Selector("commit"));
        SendVoid(commandBuffer, Selector("waitUntilCompleted"));
        if (Send(commandBuffer, Selector("error")) is var failure and not 0)
        {
            throw new InvalidOperationException("Fixture texture fill failed: " + DescribeError(failure));
        }

        return texture;
    }

    /// <summary>A single-level shared 2D texture of any pixel format, filled from raw
    /// bytes, readable and writable by shaders.</summary>
    public static nint CreateRawTexture(nuint pixelFormat, uint width, uint height, uint bytesPerPixel, byte[] bytes)
    {
        var descriptor = Send(Send(objc_getClass("MTLTextureDescriptor"), Selector("alloc")), Selector("init"));
        SendInteger(descriptor, Selector("setPixelFormat:"), pixelFormat);
        SendInteger(descriptor, Selector("setTextureType:"), 2);
        SendInteger(descriptor, Selector("setWidth:"), width);
        SendInteger(descriptor, Selector("setHeight:"), height);
        SendInteger(descriptor, Selector("setStorageMode:"), 0);
        SendInteger(descriptor, Selector("setUsage:"), 3);
        var texture = Send(Device.Value, Selector("newTextureWithDescriptor:"), descriptor);
        if (texture == 0) throw new InvalidOperationException($"Failed to create a pixel format {pixelFormat} fixture texture.");
        unsafe
        {
            fixed (byte* raw = bytes)
            {
                SendReplace(texture, Selector("replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:"),
                    new MtlRegion { Width = width, Height = height, Depth = 1 }, 0, 0,
                    (nint)raw, width * bytesPerPixel, 0);
            }
        }

        return texture;
    }

    public static byte[] ReadRawTexture(nint texture, uint width, uint height, uint bytesPerPixel)
    {
        var bytes = new byte[width * height * bytesPerPixel];
        unsafe
        {
            fixed (byte* raw = bytes)
            {
                SendReadTexture(texture, Selector("getBytes:bytesPerRow:bytesPerImage:fromRegion:mipmapLevel:slice:"),
                    (nint)raw, width * bytesPerPixel, 0,
                    new MtlRegion { Width = width, Height = height, Depth = 1 }, 0, 0);
            }
        }

        return bytes;
    }

    public static nint CreatePointSampler()
    {
        var descriptor = Send(Send(objc_getClass("MTLSamplerDescriptor"), Selector("alloc")), Selector("init"));
        SendVoidBool(descriptor, Selector("setSupportArgumentBuffers:"), true);
        SendInteger(descriptor, Selector("setNormalizedCoordinates:"), 1);
        SendInteger(descriptor, Selector("setMipFilter:"), 1);
        return Send(Device.Value, Selector("newSamplerStateWithDescriptor:"), descriptor);
    }

    // A zero-filled table for every read-only pointer field of an argument buffer, kept
    // for the process so one allocation serves every execution.
    // One command queue for the process: a queue per execution runs the device out of queues
    // partway through a large conformance category.
    private static readonly Lazy<nint> SharedQueue = new(() => Send(Device.Value, Selector("newCommandQueue")));

    private const uint SharedTableDwords = 256;

    private static readonly Lazy<nint> SharedTable =
        new(() => SharedBuffer(new byte[SharpEmu.ShaderCompiler.Resources.DeviceAddressFlatLayout.TopBytes + (SharedTableDwords * sizeof(uint))]));

    // Zeros lie in front too, where a program looks for the flat table: nothing is mapped.
    private static ulong SharedTableAddress() =>
        SendULong(SharedTable.Value, Selector("gpuAddress")) + SharpEmu.ShaderCompiler.Resources.DeviceAddressFlatLayout.TopBytes;

    private static nint Made(List<nint> made, nint created)
    {
        if (created != 0)
        {
            made.Add(created);
        }

        return created;
    }

    // One compute pipeline per library, entry point and constants: a test runs the same kernel for
    // thousands of cases, and making the function and pipeline each time was most of its run time.
    // The library is retained while its pipeline is cached, so its address cannot name another one.
    private static readonly ConcurrentDictionary<(nint Library, string EntryPoint, string Constants), nint> Pipelines = new();

    /// <summary>Releases a library from <see cref="TryCompileLibrary(string, out nint, out string, nuint?)"/> with the
    /// pipelines cached for it. Every library a test compiles costs about 65 KB of native heap, and a test run compiles
    /// thousands: a test that is done with one releases it (0 is ignored).</summary>
    public static void ReleaseLibrary(nint library)
    {
        if (library == 0)
        {
            return;
        }

        foreach (var key in Pipelines.Keys)
        {
            if (key.Library == library && Pipelines.TryRemove(key, out var pipeline))
            {
                SendVoid(pipeline, Selector("release"));
                SendVoid(library, Selector("release")); // the retain the cached pipeline held
            }
        }

        SendVoid(library, Selector("release"));
    }

    /// <summary>Releases the library (and its cached pipelines) when disposed:
    /// <c>using var lease = MetalNative.Lease(library);</c>.</summary>
    public static LibraryLease Lease(nint library) => new(library);

    internal readonly struct LibraryLease(nint library) : IDisposable
    {
        public void Dispose() => ReleaseLibrary(library);
    }

    /// <summary>Whether the OS runtime compiler accepts <paramref name="source"/>; the library is released.</summary>
    public static bool CompilesOnDevice(string source, out string error, nuint? mathMode = null)
    {
        if (!TryCompileLibrary(source, out var library, out error, mathMode))
        {
            return false;
        }

        ReleaseLibrary(library);
        return true;
    }

    private static nint Pipeline(nint library, string entryPoint, IReadOnlyList<(uint Index, uint Value)>? constants, out string error)
    {
        error = string.Empty;
        var key = (library, entryPoint, constants is null ? "plain" : string.Join(',', constants.Select(static c => $"{c.Index}={c.Value}")));
        if (Pipelines.TryGetValue(key, out var cached))
        {
            return cached;
        }

        var function = NewFunction(library, entryPoint, constants, out error);
        if (function == 0)
        {
            return 0;
        }

        nint nsError = 0;
        var pipeline = Send(
            Device.Value,
            Selector("newComputePipelineStateWithFunction:error:"),
            function,
            ref nsError);
        SendVoid(function, Selector("release"));
        if (pipeline == 0)
        {
            error = $"pipeline creation failed: {DescribeError(nsError)}";
            return 0;
        }

        Send(library, Selector("retain"));
        if (Pipelines.TryAdd(key, pipeline))
        {
            return pipeline;
        }

        SendVoid(pipeline, Selector("release"));
        SendVoid(library, Selector("release"));
        return Pipelines[key];
    }

    // options 0 = MTLResourceStorageModeShared: CPU-visible for readback.
    private static nint SharedBuffer(byte[] contents)
    {
        unsafe
        {
            fixed (byte* bytes = contents)
            {
                return SendBuffer(
                    Device.Value,
                    Selector("newBufferWithBytes:length:options:"),
                    (nint)bytes,
                    (nuint)contents.Length,
                    0);
            }
        }
    }

    private const nuint MetalDataTypeUInt = 33;

    /// <summary>A library function: plain (<c>newFunctionWithName:</c>) when
    /// <paramref name="constants"/> is null, otherwise specialized with those uint function
    /// constants (<c>newFunctionWithName:constantValues:error:</c>), an empty list giving none.</summary>
    public static unsafe nint NewFunction(
        nint library, string entryPoint, IReadOnlyList<(uint Index, uint Value)>? constants, out string error)
    {
        error = string.Empty;
        if (constants is null)
        {
            var plain = Send(library, Selector("newFunctionWithName:"), NsString(entryPoint));
            if (plain == 0)
            {
                error = $"entry point '{entryPoint}' not found in the compiled library";
            }

            return plain;
        }

        var values = Send(Send(objc_getClass("MTLFunctionConstantValues"), Selector("alloc")), Selector("init"));
        foreach (var (index, value) in constants)
        {
            var word = value;
            SendSetBuffer(values, Selector("setConstantValue:type:atIndex:"), (nint)(&word), MetalDataTypeUInt, index);
        }

        nint nsError = 0;
        var function = Send(library, Selector("newFunctionWithName:constantValues:error:"), NsString(entryPoint), values, ref nsError);
        SendVoid(values, Selector("release"));
        if (function == 0)
        {
            error = $"specializing '{entryPoint}' failed: {DescribeError(nsError)}";
        }

        return function;
    }

    private static bool RunKernel(
        nint library,
        string entryPoint,
        IReadOnlyList<(nint Buffer, nuint Index)> bindings,
        IReadOnlyList<nint> residentBuffers,
        uint threadsPerThreadgroup,
        nint resultBuffer,
        int resultLength,
        out byte[] result,
        out string error,
        uint threadgroupCount = 1,
        IReadOnlyList<(uint Index, uint Value)>? constants = null)
    {
        result = [];
        var pool = objc_autoreleasePoolPush();
        try
        {
            return RunKernelInPool(library, entryPoint, bindings, residentBuffers, threadsPerThreadgroup,
                resultBuffer, resultLength, out result, out error, threadgroupCount, constants);
        }
        finally
        {
            objc_autoreleasePoolPop(pool);
        }
    }

    private static bool RunKernelInPool(
        nint library,
        string entryPoint,
        IReadOnlyList<(nint Buffer, nuint Index)> bindings,
        IReadOnlyList<nint> residentBuffers,
        uint threadsPerThreadgroup,
        nint resultBuffer,
        int resultLength,
        out byte[] result,
        out string error,
        uint threadgroupCount,
        IReadOnlyList<(uint Index, uint Value)>? constants)
    {
        result = [];
        var pipeline = Pipeline(library, entryPoint, constants, out error);
        if (pipeline == 0)
        {
            return false;
        }

        var queue = SharedQueue.Value;
        if (queue == 0)
        {
            error = "failed to create the command queue";
            return false;
        }

        var commandBuffer = Send(queue, Selector("commandBuffer"));
        var encoder = Send(commandBuffer, Selector("computeCommandEncoder"));
        SendVoid(encoder, Selector("setComputePipelineState:"), pipeline);
        foreach (var (buffer, index) in bindings)
        {
            SendSetBuffer(encoder, Selector("setBuffer:offset:atIndex:"), buffer, 0, index);
        }

        // The dispatch is one part: its first group is group 0 (Gen5MslShader.GroupsWaitForEachOther). setBytes copies.
        var groupBase = Marshal.AllocHGlobal(3 * sizeof(uint));
        Marshal.Copy(new int[3], 0, groupBase, 3);
        SendSetBuffer(encoder, Selector("setBytes:length:atIndex:"), groupBase, 3 * sizeof(uint), Gen5MslArgumentLayout.GroupBaseBufferIndex);
        Marshal.FreeHGlobal(groupBase);

        foreach (var resident in residentBuffers)
        {
            SendUseResource(encoder, Selector("useResource:usage:"), resident, ReadWriteUsage);
        }

        var groups = new MtlSize { Width = threadgroupCount, Height = 1, Depth = 1 };
        var threads = new MtlSize { Width = threadsPerThreadgroup, Height = 1, Depth = 1 };
        SendDispatch(encoder, Selector("dispatchThreadgroups:threadsPerThreadgroup:"), groups, threads);
        SendVoid(encoder, Selector("endEncoding"));
        SendVoid(commandBuffer, Selector("commit"));
        SendVoid(commandBuffer, Selector("waitUntilCompleted"));

        var commandError = Send(commandBuffer, Selector("error"));
        if (commandError != 0)
        {
            error = "GPU execution failed: " + DescribeError(commandError);
            return false;
        }
        var contentsPointer = Send(resultBuffer, Selector("contents"));
        if (contentsPointer == 0)
        {
            error = "buffer contents unavailable after execution";
            return false;
        }

        result = new byte[resultLength];
        Marshal.Copy(contentsPointer, result, 0, result.Length);
        return true;
    }
}
