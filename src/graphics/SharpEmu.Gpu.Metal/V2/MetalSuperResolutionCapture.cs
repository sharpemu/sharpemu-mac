// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The PSSR capture's dump half on the Metal backend (upstream F10 / scePsmlMfsrRequestCapture,
/// GuestImageCache.SaveDiagnosticImage(pssrCapture: true)): each named texture of a captured
/// dispatch is copied into a shared buffer on the dispatch's own command buffer, and written as
/// <c>&lt;frame path&gt;-&lt;input&gt;.bin</c> (tightly packed level 0) plus a <c>.json</c> manifest with
/// upstream's fields once the GPU has finished.
/// </summary>
/// <remarks>
/// A capture is requested in the process that runs the dispatches: F10 in the game window
/// (<see cref="SharpEmu.Libs.Psml.PsmlExports.RequestCaptureFromWindow"/>), the guest's own
/// scePsmlMfsrRequestCapture in one process, or that export relayed from the split's guest process
/// (<see cref="SharpEmu.Libs.Psml.PsmlExports.RequestCaptureForContext"/>). The capture state lives
/// with the PSML exports, and the render host asks it for a frame path on every dispatch
/// (BeginCaptureFrame).
/// </remarks>
internal sealed class MetalSuperResolutionCapture : IDisposable
{
    private const long MaxBytes = 128L * 1024 * 1024;

    private static readonly nint SelBlitEncoder = MetalNative.Selector("blitCommandEncoder");
    private static readonly nint SelEndEncoding = MetalNative.Selector("endEncoding");
    private static readonly nint SelRelease = MetalNative.Selector("release");
    private static readonly nint SelContents = MetalNative.Selector("contents");
    private static readonly nint SelNewBuffer = MetalNative.Selector("newBufferWithLength:options:");
    private static readonly nint SelWidth = MetalNative.Selector("width");
    private static readonly nint SelHeight = MetalNative.Selector("height");
    private static readonly nint SelPixelFormat = MetalNative.Selector("pixelFormat");
    private static readonly nint SelCopy = MetalNative.Selector(
        "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:options:");

    private readonly List<Pending> _pending = [];

    private readonly record struct Pending(string Path, nint Buffer, string Manifest, int Size);

    /// <summary>Bytes per pixel of a format the capture copies (0: not captured).</summary>
    internal static uint BytesPerPixel(ulong format) => format switch
    {
        MtlFormat.Rgba32Float => 16,
        MtlFormat.Rgba16Float or MtlFormat.Rgba16Unorm or MtlFormat.Rg32Float => 8,
        MtlFormat.R32Float or MtlFormat.Rg16Float or MtlFormat.Rg16Unorm or MtlFormat.Rgba8Unorm or MtlFormat.Rgba8UnormSrgb or
            MtlFormat.Bgra8Unorm or MtlFormat.Bgra8UnormSrgb or MtlFormat.Rgb10A2Unorm or MtlFormat.Bgr10A2Unorm or
            MtlFormat.Rg11B10Float or MtlFormat.Rgb9E5Float or MtlFormat.Depth32Float or MtlFormat.Depth32FloatStencil8 => 4,
        MtlFormat.R16Float or MtlFormat.R16Unorm or MtlFormat.Rg8Unorm or MtlFormat.Depth16Unorm => 2,
        MtlFormat.R8Unorm => 1,
        _ => 0,
    };

    /// <summary>
    /// Copies <paramref name="texture"/>'s level 0 into a buffer on <paramref name="commandBuffer"/>; the
    /// files are written by <see cref="WriteCompleted"/> once that buffer has completed.
    /// </summary>
    public void Copy(nint device, nint commandBuffer, nint texture, string path, ulong guestAddress, ulong tick,
        Action<nint>? started = null, Action<nint>? ending = null)
    {
        var width = (uint)MetalV2Native.SendValue(texture, SelWidth);
        var height = (uint)MetalV2Native.SendValue(texture, SelHeight);
        var format = MetalV2Native.SendValue(texture, SelPixelFormat);
        var bytesPerPixel = BytesPerPixel(format);
        var size = (long)width * height * bytesPerPixel;
        if (bytesPerPixel == 0 || size == 0 || size > MaxBytes)
        {
            Console.Error.WriteLine($"[GPU][WARN] ImageSnapshot unsupported path={path} format={format} size={size}.");
            return;
        }

        var buffer = MetalNative.SendNewBuffer(device, SelNewBuffer, (nuint)size, 0);
        if (buffer == 0)
        {
            Console.Error.WriteLine($"[GPU][WARN] ImageSnapshot could not allocate {size} bytes for {path}.");
            return;
        }

        var blit = MetalNative.Send(commandBuffer, SelBlitEncoder);
        started?.Invoke(blit);
        MetalNative.SendCopyTextureToBufferOptions(
            blit, SelCopy, texture, 0, 0, default, new MtlSize { Width = width, Height = height, Depth = 1 },
            buffer, 0, (nuint)(width * bytesPerPixel), (nuint)size,
            (nuint)(format == MtlFormat.Depth32FloatStencil8 ? MtlBlitOption.DepthFromDepthStencil : MtlBlitOption.None));
        ending?.Invoke(blit);
        MetalNative.SendVoid(blit, SelEndEncoding);
        var manifest = FormattableString.Invariant(
            $"{{\"Address\":\"0x{guestAddress:X16}\",\"Format\":\"MTLPixelFormat{format}\",\"Width\":{width},\"Height\":{height},\"Depth\":1,") +
            FormattableString.Invariant($"\"BytesPerPixel\":{bytesPerPixel},\"Size\":{size},\"Tick\":{tick}}}");
        _pending.Add(new Pending(path, buffer, manifest, (int)size));
    }

    /// <summary>Writes every copy recorded so far; the caller has waited for their command buffer.</summary>
    public unsafe void WriteCompleted()
    {
        foreach (var pending in _pending)
        {
            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(pending.Path)!);
                var contents = MetalNative.Send(pending.Buffer, SelContents);
                File.WriteAllBytes(pending.Path + ".bin", new ReadOnlySpan<byte>((void*)contents, pending.Size).ToArray());
                File.WriteAllText(pending.Path + ".json", pending.Manifest);
                Console.Error.WriteLine($"[GPU][TRACE] ImageSnapshot saved={pending.Path}");
            }
            catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
            {
                Console.Error.WriteLine($"[GPU][WARN] ImageSnapshot write failed: {exception.Message}");
            }
            finally
            {
                MetalNative.SendVoid(pending.Buffer, SelRelease);
            }
        }

        _pending.Clear();
    }

    public void Dispose()
    {
        foreach (var pending in _pending)
        {
            MetalNative.SendVoid(pending.Buffer, SelRelease);
        }

        _pending.Clear();
    }
}
