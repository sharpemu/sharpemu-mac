// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Ampr;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Kernel;

namespace SharpEmu.Libs.Gpu.FrameState;

/// <summary>
/// What a title's own calls leave behind in the HLE libraries for the GPU side to look up, set from a recording instead: a frame
/// replay (docs/macos/frame-replay.md) runs no title.
/// </summary>
public static class FrameReplayGuest
{
    /// <summary>The id a recording gives the AMM area; PRT apertures go by their aperture's.</summary>
    public const int AmmArea = 0x100;

    /// <summary>The kernel's mapping table. <paramref name="outOfReach"/>: ranges the GPU has no right to store to.</summary>
    public static void AdoptMappings(
        IGuestBackedSpace owner, IEnumerable<(ulong Address, ulong Size, ulong Offset)> views, IReadOnlyList<(ulong Address, ulong Size)> outOfReach) =>
        KernelMemoryCompatExports.AdoptMappingsForReplay(owner, views, outOfReach);

    /// <summary>A range whose unmapped pages read as zero; size 0 takes it back.</summary>
    public static void AdoptResidencyRange(int id, ulong address, ulong size, bool lazilyBacked)
    {
        if (id == AmmArea)
        {
            AmprExports.AdoptAmmAreaForReplay(address, size);
        }
        else
        {
            KernelRuntimeCompatExports.AdoptPrtApertureForReplay(id, address, size);
        }

        if (lazilyBacked)
        {
            GuestGpuMemoryHook.NoteLazyRange(id, address, size);
        }
    }

    /// <summary>What <see cref="AdoptResidencyRange"/> takes, of the title that runs: for a recording.</summary>
    internal static IEnumerable<FrameResidencyRange> ResidencyRanges()
    {
        if (AmprExports.AmmAreaForRecording is { Size: not 0 } area)
        {
            yield return new FrameResidencyRange { Id = AmmArea, Address = area.Address, Size = area.Size };
        }

        foreach (var (id, address, size) in KernelRuntimeCompatExports.PrtAperturesForRecording())
        {
            yield return new FrameResidencyRange { Id = id, Address = address, Size = size, LazilyBacked = 1 };
        }
    }

    /// <summary>What sceAgcCreateShader captured of a program's header when the title called it.</summary>
    public static void RegisterShader(ulong codeAddress, ShaderDescriptorSnapshot snapshot) =>
        AgcExports.RegisterShaderForReplay(codeAddress, snapshot);
}
