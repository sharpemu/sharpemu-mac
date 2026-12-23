// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;

namespace SharpEmu.Gpu.Metal.V2;

// Dispatches of a program whose LDS is in device memory (LocalDataShareSpill).
internal sealed partial class MetalRenderHost
{
    public uint LocalDataShareSpillCapacity => LocalDataShareSpill.MaxSlots;

    // Metal states no limit on the threadgroups of a grid; the counts are held to what the Vulkan devices take, so a program's
    // record of nonsense runs nothing here either.
    public (uint X, uint Y, uint Z) MaxComputeWorkGroupCount => (65535, 65535, 65535);

    public uint ReserveLocalDataShareSpill(ulong groups) =>
        throw Fatal($"A compute program keeps its LDS in device memory, which the Metal host does not bind yet: groups={groups}.");

    public void DispatchLocalDataShareSpillChunk(in LocalDataShareSpill.Chunk chunk, bool afterPrevious) =>
        throw Fatal("A compute program keeps its LDS in device memory, which the Metal host does not dispatch yet.");
}
