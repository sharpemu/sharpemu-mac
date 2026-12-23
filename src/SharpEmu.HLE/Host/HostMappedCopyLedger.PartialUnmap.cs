// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.HLE.Host;

public sealed unsafe partial class HostMappedCopyLedger
{
    /// <summary>
    /// What stays mapped of the views an unmap of the range cuts: a part in front of it, a part behind it, with the rights
    /// they had. Prepared before the native effect (<see cref="BeforeNativeEffect"/> revokes the whole views) and published
    /// with <see cref="PublishPartsKept"/> once it succeeded. Running out of room only loses the optional copies.
    /// </summary>
    public IReadOnlyList<View> PreparePartsKept(ulong address, ulong size)
    {
        RequireGate();
        if (unknownAlias || !TryEffectRange(address, size, out var effect)) return [];
        var end = effect.Address + effect.Size;
        List<View>? kept = null;
        for (var index = FindAtOrBelow(end - 1); index >= 0; index--)
        {
            var view = views.Values[index];
            var viewEnd = view.Address + view.Size;
            if (viewEnd <= effect.Address) break;
            if (view.Revoked != 0 || view.Backing.IsClosing || view.Backing.IsDisposed) continue;
            if (view.Address < effect.Address) Keep(view, view.Address, effect.Address - view.Address);
            if (viewEnd > end) Keep(view, end, viewEnd - end);
        }

        if (kept is null || views.Count + kept.Count > MaximumMappings) return [];
        // Reserved here: nothing may fail between the native effect and the publication.
        if (views.Capacity < views.Count + kept.Count) views.Capacity = views.Count + kept.Count;
        return kept;

        void Keep(View old, ulong start, ulong count)
        {
            if (nextIncarnation == long.MaxValue) return;
            (kept ??= new(2)).Add(new View(this, old.Backing, start, count, old.Offset + start - old.Address, old.Access, ++nextIncarnation)
            { GuestAccessKnown = old.GuestAccessKnown, CopyAvailable = old.CopyAvailable });
        }
    }

    /// <summary>Publishes the parts <see cref="PreparePartsKept"/> named, under the same hold of the gate.</summary>
    public void PublishPartsKept(IReadOnlyList<View> kept)
    {
        foreach (var view in kept) PublishView(view);
    }
}
