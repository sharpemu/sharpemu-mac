// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Globalization;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The draw replay (MetalRenderHost.Replay.cs) of stages that read guest memory through device addresses
/// (SHARPEMU_DRAW_REPLAY_POINTER_READS). Nothing of such a read is in the capture: the ranges evaluated for the draw being
/// replayed are bound again, by the full path's own code (BindDeviceAddressRanges), whether or not they are the sealed
/// draw's. That lands the copies, staged stores and image contents owed over them, so the shader reads the newest bytes, and
/// names the windows they lie in for this command buffer, without which its loads read zero. Either can end the pass, move
/// an image or write the address table again: the replay asks afterwards whether its draw still stands, and the argument
/// buffer of a stage that names another table than the current one is written again.
///
/// A stage that stores through a device address, one with call records, and any dispatch are refused at capture
/// (device_addresses).
/// </summary>
internal sealed partial class MetalRenderHost
{
    public bool ReplaysPointerReads => DrawReplayEnabled && LiveSwitches.DrawReplayPointerReads.Value != 0;

    /// <summary>Tests: runs before a replay binds the ranges of its stages; true leaves them unbound, as a replay that forgot them would.</summary>
    internal Func<bool>? PointerRangesProbe { get; set; }

    private bool CapturesPointerReads(MetalStageBindings stage, ResourceSnapshot snapshot)
    {
        if (!ReplaysPointerReads || stage.CallRecordRanges.Length != 0)
        {
            return false;
        }

        foreach (var range in snapshot.DeviceAddressRanges)
        {
            if (range.Written)
            {
                return false;
            }
        }

        return true;
    }

    private static bool HasPointerStage(ReplayCapture capture)
    {
        for (var position = 0; position < capture.StageCount; position++)
        {
            if (capture.Stages[position].Pointers)
            {
                return true;
            }
        }

        return false;
    }

    // Every stage's ranges before any argument buffer is written: binding one can write the address table again. All of them from
    // the resources of the draw being replayed: a range can be narrowed by user data (DeviceAddressBands), which differs from the
    // sealed draw's also where nothing else of the stage does.
    private bool BindPointerStages(ReplayCapture capture, in ShaderStageResources vertex, in ShaderStageResources pixel)
    {
        if (!ReplaysPointerReads)
        {
            return false;
        }

        PrepareDeviceAddresses();
        if (PointerRangesProbe?.Invoke() == true)
        {
            return true;
        }

        for (var position = 0; position < capture.StageCount; position++)
        {
            var stage = capture.Stages[position];
            if (!stage.Pointers)
            {
                continue;
            }

            ref readonly var current = ref stage.StageIndex == StageFragment ? ref pixel : ref vertex;
            BindDeviceAddressRanges(stage.Bindings, stage.Bindings.Program.Resources!.Info, current.Resources);
        }

        return true;
    }

    // The table as of now, which a mapping added since the draw was sealed is in even when no range of the draw reaches it.
    private bool PointerTableMoved(ReplayStage stage) =>
        stage is { Pointers: true, UsesDeviceAddresses: true } &&
        (UploadDeviceAddressTable() == 0 || _deviceAddressTableVersion != stage.PointerTable);

    private static string DescribeDeviceRanges(MetalStageBindings stage) =>
        (stage.DeviceRangesOrdered ? "" : "unordered ") + string.Join(" ", stage.DeviceRanges.Take(stage.DeviceRangeCount)
            .Select(static range => string.Create(CultureInfo.InvariantCulture, $"{range.Base:X}+{range.Size:X}")));

    // SHARPEMU_DRAW_DELTA=verify: the table a stage names is the current one, until something writes it again.
    private void ForeseePointerTable(List<(string Name, object? Value)> state, int stageIndex, in ShaderStageResources stage)
    {
        if (stage.Program is not { UsesDeviceAddresses: true, Bindings: { } layout })
        {
            return;
        }

        var table = _deviceAddressTable;
        var serial = _deviceAddressTableSerial;
        var version = _deviceAddressTableVersion;
        bool Stands() => _deviceAddressTableVersion == version && _deviceAddressTableSerial == serial;
        foreach (var field in ArgumentPlanOf(layout).Fields)
        {
            if (field.Kind != DescriptorBindingKind.DeviceAddressPageTable)
            {
                continue;
            }

            var bytes = new byte[field.ByteSize];
            if (field.FieldKind == MslArgumentFieldKind.Pointer)
            {
                BinaryPrimitives.WriteUInt64LittleEndian(bytes, table);
            }
            else
            {
                BinaryPrimitives.WriteUInt32LittleEndian(bytes, _deviceAddressEntryCount | MetalDeviceAddressIndex.IndexedFlag);
            }

            SetEntry(state, ArgumentEntryName(stageIndex, field), new DrawRepeat.Foreseen(Convert.ToHexString(bytes), Stands));
        }
    }

    // ---- SHARPEMU_DRAW_REPLAY_POINTER_READS=verify and the verify of repeats and deltas: a replay against the full bind ----

    private List<(string Name, object? Value)> _replayExpected = [];
    private HashSet<(nint Resource, nuint Usage)> _replayExpectedUsed = [];
    private long _replayExpectedCommits;
    private ulong _replayExpectedSerial;

    bool IRenderHost.ExpectDrawReplay(in ShaderStageResources vertex, in ShaderStageResources pixel, bool pixelActive, bool vertexTable, bool pixelTable)
    {
        var replayed = ReplayDraw(vertex.Resources.UserData, pixelActive ? pixel.Resources.UserData : ReadOnlySpan<uint>.Empty, in vertex, in pixel,
            (vertexTable ? ReboundVertex : 0) | (pixelTable ? ReboundPixel : 0));
        if (replayed)
        {
            _drawReplaysServed--;
            _drawReplaysRebound -= vertexTable || pixelTable ? 1 : 0;
            _replayExpected = DescribeReplayedBindings(_drawReplay.Stages.AsSpan(0, _drawReplay.StageCount));
            _replayExpectedUsed = UsedResources();
            _replayExpectedCommits = _replayCommits;
            _replayExpectedSerial = _submissionSerial;
        }

        // The full path starts from a preparation as BeginPreparation opened it: nothing was bound in this one yet.
        OpenPreparation();
        return replayed;
    }

    string? IRenderHost.CompareDrawReplay(out bool compared)
    {
        compared = _replayExpectedCommits + 1 == _replayCommits && _replayExpectedSerial == _submissionSerial;
        if (!compared)
        {
            return null;
        }

        var stages = new ReplayStage[_replayCommitStageCount];
        for (var position = 0; position < stages.Length; position++)
        {
            var bindings = _replayCommitStages[position]!;
            stages[position] = new ReplayStage { Bindings = bindings, StageIndex = StageIndexOf(bindings.Program.Stage) };
        }

        var differences = BindingDifferences(DescribeReplayedBindings(stages), _replayExpected);
        // The replay may name more: the sealed draw's were read after it was encoded.
        var unnamed = UsedResources();
        unnamed.ExceptWith(_replayExpectedUsed);
        return unnamed.Count == 0 ? differences
            : $"{(differences is null ? "" : differences + "; ")}not named: {string.Join(" ", unnamed.Select(static used => $"{used.Resource:X}:{used.Usage}"))}";
    }

    // What the pending draw binds, names for its encoder and reads through device addresses.
    private List<(string Name, object? Value)> DescribeReplayedBindings(ReadOnlySpan<ReplayStage> stages)
    {
        var state = new List<(string Name, object? Value)>
        {
            ("prepared_stages", _preparedStageMask),
            (PushEntry, DescribePush()),
            ("vertex_buffers", _vertexBufferCount),
        };
        for (var index = 0; index < _vertexBufferCount; index++)
        {
            state.Add(($"vertex[{index}]", (_vertexBuffers[index], _vertexOffsets[index])));
        }

        foreach (var stage in stages)
        {
            DescribeRecipeStage(state, stage.Bindings, stage.StageIndex);
            state.Add(($"uses_device_addresses[{stage.StageIndex}]", _stageUsesDeviceAddresses[stage.StageIndex]));
        }

        var windows = new System.Text.StringBuilder();
        foreach (var window in DeviceAddressNamedWindows())
        {
            windows.Append(CultureInfo.InvariantCulture, $"{window} ");
        }

        state.Add(("named_windows", windows.ToString()));
        return state;
    }

    private HashSet<(nint Resource, nuint Usage)> UsedResources()
    {
        var used = new HashSet<(nint Resource, nuint Usage)>();
        for (var index = 0; index < _usedResourceCount; index++)
        {
            used.Add((_usedResources[index], _usedResourceUsage[index]));
        }

        return used;
    }
}
