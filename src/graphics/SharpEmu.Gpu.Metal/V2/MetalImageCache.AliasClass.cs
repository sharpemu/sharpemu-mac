// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// SHARPEMU_METAL_V2_ALIAS_CLASSIFY=1 (off by default, counters only): every alias of a GPU-written image the sync
/// settles is counted by class - the outcome, why the same-range device copy did not take it, the two shapes, how
/// their guest ranges relate, the requester's use - with the shared and written-back bytes, and the classes are
/// logged as [METAL-V2][ALIAS-CLASS] lines with every 2 s stats window, largest first. It sizes which refused pairs
/// could move their bytes on the device; it changes nothing.
/// </summary>
internal sealed partial class MetalImageCache
{
    private static readonly bool AliasClassifyEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_ALIAS_CLASSIFY") == "1";

    private const int AliasClassLinesPerWindow = 96;

    private sealed class AliasClassCounts
    {
        public long Count, SharedBytes, WritebackBytes;
    }

    private readonly Dictionary<string, AliasClassCounts> _aliasClasses = new(StringComparer.Ordinal);

    // Why TryPublishAliasOnDevice refused the pair last; read by the classifier only.
    private string _aliasDeviceRefusal = "-";

    private static string DeviceAliasRefusal(MetalCachedImage image, MetalCachedImage other) =>
        image.Texture == 0 || other.Texture == 0 ? "no-texture"
        : image.IsWindowLinearView || other.IsWindowLinearView ? "linear-view"
        : image.FirstLevel != 0 || other.FirstLevel != 0 ? "first-level"
        : image.Texture == other.Texture ? "same-texture"
        : image.Description.Data.Address != other.Description.Data.Address ? "address"
        : image.Description.Data.Size != other.Description.Data.Size ? "size"
        : other.IsCpuDirty ? "other-cpu-dirty"
        : "-";

    // Caller holds the lock, inside SynchronizeAliases; the trace mark was taken when the pair was found.
    private void ClassifyAlias(string kind, MetalCachedImage image, MetalCachedImage other, ulong sharedSize)
    {
        if (!AliasClassifyEnabled)
        {
            return;
        }

        ref readonly var req = ref image.Description;
        ref readonly var oth = ref other.Description;
        var reqStart = req.Data.Address;
        var reqEnd = reqStart + req.Data.Size;
        var othStart = oth.Data.Address;
        var othEnd = othStart + oth.Data.Size;
        string relation;
        if (reqStart == othStart && reqEnd == othEnd)
        {
            relation = "same";
        }
        else if (reqStart == othStart)
        {
            relation = req.Data.Size < oth.Data.Size ? "same-base-req-smaller" : "same-base-req-larger";
        }
        else if (reqStart >= othStart && reqEnd <= othEnd)
        {
            relation = "req-inside" + LayerAlignment(in oth, reqStart - othStart, req.Data.Size);
        }
        else if (othStart >= reqStart && othEnd <= reqEnd)
        {
            relation = "other-inside" + LayerAlignment(in req, othStart - reqStart, oth.Data.Size);
        }
        else
        {
            relation = "partial-overlap";
        }

        // The signed distance from the other image's base to the requester's, which says whether one is the other
        // shifted by whole tile rows or layers.
        var delta = reqStart >= othStart ? $"+0x{reqStart - othStart:X}" : $"-0x{othStart - reqStart:X}";
        var key = $"kind={kind} refused={_aliasDeviceRefusal} role={_aliasSyncRole} rel={relation} delta={delta} " +
            $"layout={(SameTexelLayout(in req, in oth) ? "same" : "differs")} " +
            $"req=<{ShapeText(in req)}> other=<{ShapeText(in oth)}>";
        if (!_aliasClasses.TryGetValue(key, out var counts))
        {
            _aliasClasses[key] = counts = new AliasClassCounts();
        }

        counts.Count++;
        counts.SharedBytes += (long)sharedSize;
        counts.WritebackBytes += _writebackBytes - _aliasTraceMark;
    }

    // Whether the inner range starts and ends on whole layers of the outer image (":layers"), else ":unaligned".
    private static string LayerAlignment(in ImageDescription outer, ulong offset, ulong size)
    {
        var layers = Math.Max(1u, outer.Resources.Layers);
        var stride = outer.Data.Size / layers;
        return stride != 0 && offset % stride == 0 && size % stride == 0 ? ":layers" : ":unaligned";
    }

    private static string ShapeText(in ImageDescription d) =>
        $"{d.PixelFormat} {d.Extent.Width}x{d.Extent.Height}x{d.Extent.Depth} L{d.Resources.Layers} M{d.Resources.Levels} " +
        $"p{d.Pitch} {d.TileMode}{(d.HasStencil ? " +S" : "")}";

    /// <summary>The alias classes of the window, largest by shared bytes first; empty with the classifier off.</summary>
    internal string TakeAliasClassText()
    {
        if (!AliasClassifyEnabled)
        {
            return string.Empty;
        }

        using var held = _lock.Hold();
        if (_aliasClasses.Count == 0)
        {
            return string.Empty;
        }

        var text = new StringBuilder();
        long totalCount = 0, totalShared = 0, totalWb = 0;
        foreach (var counts in _aliasClasses.Values)
        {
            totalCount += counts.Count;
            totalShared += counts.SharedBytes;
            totalWb += counts.WritebackBytes;
        }

        string Mb(long bytes) => (bytes / 1048576.0).ToString("F2", CultureInfo.InvariantCulture);
        text.Append(CultureInfo.InvariantCulture,
            $"[METAL-V2][ALIAS-CLASS] window pairs={totalCount} shared_mib={Mb(totalShared)} wb_mib={Mb(totalWb)} classes={_aliasClasses.Count}\n");
        foreach (var (key, counts) in _aliasClasses.OrderByDescending(p => p.Value.SharedBytes + p.Value.WritebackBytes)
                     .Take(AliasClassLinesPerWindow))
        {
            text.Append(CultureInfo.InvariantCulture,
                $"[METAL-V2][ALIAS-CLASS] n={counts.Count} shared_mib={Mb(counts.SharedBytes)} wb_mib={Mb(counts.WritebackBytes)} {key}\n");
        }

        _aliasClasses.Clear();
        return text.ToString();
    }
}
