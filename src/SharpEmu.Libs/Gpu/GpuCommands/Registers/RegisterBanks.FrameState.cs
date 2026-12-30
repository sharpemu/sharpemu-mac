// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.FrameState;

namespace SharpEmu.Libs.Gpu.GpuCommands.Registers;

public sealed partial class RegisterBanks
{
    // What the banks hold between two frames. The rest is sharing between snapshots and write stamps: serial numbers of this process,
    // which name nothing in another one.
    internal static readonly string[] SavedFields =
    [
        nameof(Context), nameof(Shader), nameof(UserConfig), nameof(_savedContext), nameof(_savedCompositeDepthSizeXy),
        nameof(CompositeDepthSizeXy), nameof(UserDataMarker), nameof(IndexTypeAndSize),
    ];

    internal static readonly string[] FieldsMadeFresh =
    [
        nameof(Fatal), nameof(_commandBatch), nameof(_stamps), nameof(_contextShared), nameof(_vertexShared), nameof(_pixelShared),
        nameof(_computeShared), nameof(_userConfigShared), nameof(_lastSnapshot), nameof(_writtenSinceSnapshot), nameof(IsSnapshot),
        nameof(_lastDrawGeometryData), nameof(_lastDrawPixelData), nameof(_screenViewportShared), nameof(_secondaryViewportsShared),
        nameof(_sampleLocationsShared), nameof(_shaderInterfaceShared), nameof(_blendControlsShared), nameof(_colorTargetsShared),
        nameof(_userClipPlanesShared), nameof(_unmodeledShared), nameof(_pixelScalarsShared), nameof(_hullScalarsShared),
        nameof(_geometryScalarsShared), nameof(_legacyVertexScalarsShared), nameof(_exportScalarsShared), nameof(_computeScalarsShared),
        nameof(_objects), nameof(_snapshotsElsewhere), nameof(SnapshotSerial), nameof(_snapshotShaderHash),
    ];

    internal void SaveFrameState(BinaryWriter writer, PlainGraph graph) => graph.WriteNamed(writer, this, SavedFields);

    /// <summary>Takes saved banks over. The parts are new objects, so nothing is shared, and every stamp is new.</summary>
    internal void LoadFrameState(BinaryReader reader, PlainGraph graph)
    {
        graph.ReadNamed(reader, this, SavedFields);
        OwnContext(Context);
        _vertexShared = _pixelShared = _computeShared = _userConfigShared = false;
        _pixelScalarsShared = _hullScalarsShared = _geometryScalarsShared = false;
        _legacyVertexScalarsShared = _exportScalarsShared = _computeScalarsShared = false;
        _lastDrawGeometryData = _lastDrawPixelData = 0;
        _lastSnapshot = null;
        _stamps = InitialStamps();
    }

    internal static void FillFreshStamps(Span<ulong> stamps)
    {
        foreach (ref var stamp in stamps)
        {
            stamp = NextSerial();
        }
    }
}
