// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Logging;

namespace SharpEmu.Gpu.Metal.V2;

// SHARPEMU_METAL_V2_DUMP_BC_UPLOAD=<dir>|1 (1 = metal-bc-uploads under the logs folder): after every whole-image upload of a BC6H array or
// cube image, logs the content hash of the guest bytes the upload read and, for the first
// few distinct contents of an address, writes those bytes and (once the GPU has finished)
// the compressed blocks of every (level, layer) of the Metal texture. A watcher then
// re-reads each tracked guest range every few seconds and logs when the guest bytes no
// longer match what was last uploaded, which is what a texture the cache failed to
// refresh looks like. Debug only.
// SHARPEMU_METAL_V2_DUMP_IMAGE_MATCH=<GuestFormat>:<W>x<H>[,...] (with the dump directory above) also captures
// whole uploads of 2D images of those shapes, and the texture of every write-back of one, level by level.
internal static class MetalBlockCubeDump
{
    private const int MaxDistinctPerAddress = 6;
    private const int MaxDriftPerAddress = 4;

    private static readonly string? Directory = SharpEmuPaths.ResolveDumpPath("SHARPEMU_METAL_V2_DUMP_BC_UPLOAD", "metal-bc-uploads");
    private static readonly nint SelContents = MetalNative.Selector("contents");
    private static readonly nint SelCopy = MetalNative.Selector(
        "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:" +
        "toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:options:");
    private static readonly nint SelNewBuffer = MetalNative.Selector("newBufferWithLength:options:");
    private static readonly Dictionary<ulong, Tracked> Seen = [];
    private static readonly Dictionary<ulong, int> Writebacks = [];
    private static readonly (GuestPixelFormat Format, uint Width, uint Height)[] MatchList = ParseMatches(
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DUMP_IMAGE_MATCH"));
    private static bool _watcher;

    public delegate bool PeekGuest(ulong address, Span<byte> destination);

    public static PeekGuest? Peek;

    private sealed class Tracked
    {
        public ulong Size;
        public ulong LastUploadedHash;
        public ulong LastSeenHash;
        public int Uploads;
        public int Distinct;
        public int Drift;
        public string Shape = string.Empty;
    }

    public static void Capture(
        IMetalSubmissionContext context, MetalTiler tiler, in ImageDescription description,
        MetalGuestRange source, nint texture, ulong guestBase, ulong pieceSize)
    {
        var cube = description.Resources.Layers >= 6 &&
            description.GuestFormat is (GuestPixelFormat.Bc6UFloat or GuestPixelFormat.Bc6SFloat);
        if (Directory is null || texture == 0 || !(cube || Matches(in description)) ||
            guestBase != 0 || pieceSize != description.Data.Size || !source.IsValid)
        {
            return;
        }

        var address = description.Data.Address;
        var contents = MetalNative.Send(source.Buffer, SelContents) + (nint)source.Offset;
        var guest = new byte[source.Size];
        Marshal.Copy(contents, guest, 0, guest.Length);
        var hash = Hash(guest);
        var levels = description.Resources.Levels;
        var layers = description.Resources.Layers;
        var width = description.Extent.Width;
        var height = description.Extent.Height;
        var shape = string.Create(CultureInfo.InvariantCulture,
            $"address=0x{address:X} format={description.GuestFormat} tile={description.TileMode} " +
            $"extent={width}x{height} levels={levels} layers={layers} guestBytes={source.Size} mtlFormat={description.PixelFormat}");
        Tracked tracked;
        int sequence;
        lock (Seen)
        {
            if (!Seen.TryGetValue(address, out tracked!))
            {
                if (Seen.Count >= 96)
                {
                    return;
                }

                tracked = new Tracked { Size = source.Size, Shape = shape };
                Seen[address] = tracked;
            }

            tracked.Uploads++;
            var changed = hash != tracked.LastUploadedHash;
            tracked.LastUploadedHash = hash;
            tracked.LastSeenHash = hash;
            Console.Error.WriteLine($"[METAL-V2][BC-DUMP] upload #{tracked.Uploads} {shape} hash={hash:X16} changed={changed}");
            if (!changed || tracked.Distinct >= MaxDistinctPerAddress)
            {
                StartWatcher();
                return;
            }

            sequence = tracked.Distinct++;
            StartWatcher();
        }

        System.IO.Directory.CreateDirectory(Directory);
        File.WriteAllBytes(Path.Combine(Directory, $"guest-{address:X}-{sequence}.bin"), guest);
        File.WriteAllText(Path.Combine(Directory, $"meta-{address:X}-{sequence}.txt"), shape + "\n");

        var block = description.IsBlock ? 4u : 1u;
        var offsets = new ulong[levels];
        ulong total = 0;
        for (uint level = 0; level < levels; level++)
        {
            offsets[level] = total;
            total += Units(width, level, block) * Units(height, level, block) * description.BytesPerBlock * layers;
        }

        var buffer = MetalNative.SendNewBuffer(context.Device, SelNewBuffer, (nuint)total, 0);
        var blit = tiler.BeginBlit(context);
        for (uint level = 0; level < levels; level++)
        {
            var rowBytes = Units(width, level, block) * description.BytesPerBlock;
            var imageBytes = rowBytes * Units(height, level, block);
            for (uint layer = 0; layer < layers; layer++)
            {
                MetalNative.SendCopyTextureToBufferOptions(
                    blit, SelCopy, texture, layer, level, default,
                    new MtlSize { Width = Math.Max(width >> (int)level, 1), Height = Math.Max(height >> (int)level, 1), Depth = 1 },
                    buffer, (nuint)(offsets[level] + layer * imageBytes), (nuint)rowBytes, (nuint)imageBytes, 0);
            }
        }

        MetalTiler.EndEncoding(context, blit);
        var serial = context.SubmissionSerial;
        var directory = Directory;
        _ = Task.Run(() =>
        {
            if (!WaitForCompletion(context, serial, $"mtl-{address:X}-{sequence}.bin"))
            {
                return;
            }

            var bytes = new byte[total];
            Marshal.Copy(MetalNative.Send(buffer, SelContents), bytes, 0, bytes.Length);
            File.WriteAllBytes(Path.Combine(directory, $"mtl-{address:X}-{sequence}.bin"), bytes);
            Console.Error.WriteLine($"[METAL-V2][BC-DUMP] wrote mtl-{address:X}-{sequence}.bin");
        });
    }

    // The texture a write-back of a matched image reads, every level of layer 0, as the texels or blocks Metal holds.
    public static void CaptureWriteback(IMetalSubmissionContext context, MetalTiler tiler, in ImageDescription description, nint texture)
    {
        if (Directory is null || texture == 0 || !Matches(in description))
        {
            return;
        }

        var address = description.Data.Address;
        int sequence;
        lock (Writebacks)
        {
            Writebacks.TryGetValue(address, out sequence);
            if (sequence >= 3 || (sequence == 0 && Writebacks.Count >= 48))
            {
                return;
            }

            Writebacks[address] = sequence + 1;
        }

        // The texture may hold fewer levels than the guest image (a view or a trimmed chain): copy only those it has.
        var levels = Math.Min(description.Resources.Levels, (uint)MetalV2Native.SendValue(texture, MetalNative.Selector("mipmapLevelCount")));
        var width = description.Extent.Width;
        var height = description.Extent.Height;
        var block = description.IsBlock ? 4u : 1u;
        var offsets = new ulong[levels];
        ulong total = 0;
        for (uint level = 0; level < levels; level++)
        {
            offsets[level] = total;
            total += Units(width, level, block) * Units(height, level, block) * description.BytesPerBlock;
        }

        System.IO.Directory.CreateDirectory(Directory);
        var name = $"wb-{address:X}-{sequence}";
        File.WriteAllText(Path.Combine(Directory, name + ".txt"), string.Create(CultureInfo.InvariantCulture,
            $"address=0x{address:X} format={description.GuestFormat} tile={description.TileMode} extent={width}x{height} " +
            $"levels={levels} bytesPerBlock={description.BytesPerBlock} serial={context.SubmissionSerial}\n"));
        var buffer = MetalNative.SendNewBuffer(context.Device, SelNewBuffer, (nuint)total, 0);
        var blit = tiler.BeginBlit(context);
        for (uint level = 0; level < levels; level++)
        {
            var rowBytes = Units(width, level, block) * description.BytesPerBlock;
            MetalNative.SendCopyTextureToBufferOptions(
                blit, SelCopy, texture, 0, level, default,
                new MtlSize { Width = Math.Max(width >> (int)level, 1), Height = Math.Max(height >> (int)level, 1), Depth = 1 },
                buffer, (nuint)offsets[level], (nuint)rowBytes, (nuint)(rowBytes * Units(height, level, block)), 0);
        }

        MetalTiler.EndEncoding(context, blit);
        var serial = context.SubmissionSerial;
        var directory = Directory;
        Console.Error.WriteLine($"[METAL-V2][BC-DUMP] write-back {name} format={description.GuestFormat} {width}x{height} serial={serial}");
        _ = Task.Run(() =>
        {
            if (!WaitForCompletion(context, serial, name + ".bin"))
            {
                return;
            }

            var bytes = new byte[total];
            Marshal.Copy(MetalNative.Send(buffer, SelContents), bytes, 0, bytes.Length);
            File.WriteAllBytes(Path.Combine(directory, name + ".bin"), bytes);
        });
    }

    // Waits for the command buffer that copies a dump; gives the dump up, loudly, if it has not completed in time
    // (a lost device or a stalled queue), so the task does not spin for the rest of the run.
    private static bool WaitForCompletion(IMetalSubmissionContext context, ulong serial, string file)
    {
        var deadline = Environment.TickCount64 + 30_000;
        while (context.CompletedSerial < serial)
        {
            if (Environment.TickCount64 > deadline)
            {
                Console.Error.WriteLine($"[METAL-V2][BC-DUMP][WARN] serial {serial} did not complete in 30 s; {file} not written.");
                return false;
            }

            Thread.Sleep(20);
        }

        return true;
    }

    // A buffer copy of a multisampled or depth/stencil texture is not a plain texel copy in Metal, so those never match.
    private static bool Matches(in ImageDescription description)
    {
        if (description.Samples > 1 || description.IsDepth || description.HasStencil)
        {
            return false;
        }

        foreach (var (format, width, height) in MatchList)
        {
            if (description.GuestFormat == format && description.Extent.Width == width &&
                description.Extent.Height == height && !description.IsVolume)
            {
                return true;
            }
        }

        return false;
    }

    private static (GuestPixelFormat, uint, uint)[] ParseMatches(string? text)
    {
        List<(GuestPixelFormat, uint, uint)> result = [];
        foreach (var item in (text ?? string.Empty).Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var parts = item.Split(':');
            var size = parts.Length == 2 ? parts[1].Split('x') : [];
            // Names only: Enum.TryParse would also take a number, defined or not.
            if (size.Length == 2 && Enum.GetNames<GuestPixelFormat>().Any(name => string.Equals(name, parts[0], StringComparison.OrdinalIgnoreCase)) &&
                Enum.TryParse<GuestPixelFormat>(parts[0], true, out var format) &&
                uint.TryParse(size[0], CultureInfo.InvariantCulture, out var width) &&
                uint.TryParse(size[1], CultureInfo.InvariantCulture, out var height))
            {
                result.Add((format, width, height));
            }
            else
            {
                Console.Error.WriteLine($"[METAL-V2][BC-DUMP] SHARPEMU_METAL_V2_DUMP_IMAGE_MATCH entry '{item}' is not <GuestFormat>:<W>x<H>; ignored.");
            }
        }

        return [.. result];
    }

    private static ulong Units(uint extent, uint level, uint block) => (Math.Max(extent >> (int)level, 1) + block - 1) / block;

    private static void StartWatcher()
    {
        if (_watcher)
        {
            return;
        }

        _watcher = true;
        _ = Task.Run(() =>
        {
            while (true)
            {
                Thread.Sleep(2000);
                KeyValuePair<ulong, Tracked>[] entries;
                lock (Seen)
                {
                    entries = [.. Seen];
                }

                foreach (var (address, tracked) in entries)
                {
                    var bytes = new byte[tracked.Size];
                    if (Peek is null || !Peek(address, bytes))
                    {
                        continue;
                    }

                    var hash = Hash(bytes);
                    if (hash == tracked.LastSeenHash)
                    {
                        continue;
                    }

                    tracked.LastSeenHash = hash;
                    Console.Error.WriteLine(
                        $"[METAL-V2][BC-DUMP] guest drift 0x{address:X} hash={hash:X16} uploadedHash={tracked.LastUploadedHash:X16} uploads={tracked.Uploads}");
                    if (tracked.Drift++ < MaxDriftPerAddress)
                    {
                        File.WriteAllBytes(Path.Combine(Directory!, $"guest-{address:X}-drift{tracked.Drift}.bin"), bytes);
                    }
                }
            }
        });
    }

    private static ulong Hash(byte[] bytes)
    {
        var hash = 14695981039346656037UL;
        for (var index = 0; index + 8 <= bytes.Length; index += 8)
        {
            hash = (hash ^ BitConverter.ToUInt64(bytes, index)) * 1099511628211UL;
        }

        return hash;
    }

}
