// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using SharpEmu.Libs.Gpu.Rendering;

namespace SharpEmu.Gpu.Metal.V2;

// Compute input trace (upstream's VulkanVideoPresenter.ComputeInputTrace.cs, 3b5896ee4), a diagnostic off by default:
// - SHARPEMU_DIAG_TRACE_COMPUTE=<hash,...>: the first four dispatches of each listed program print their groups, indirect
//   arguments, user data, the tables user data points at (and the V#s in them), their buffers and device-address ranges.
// - SHARPEMU_DIAG_WATCH_ADDRESS=<address,...>: before each traced or watched dispatch, 16 bytes at each address are read and
//   printed when they changed since the last dispatch, with the dispatch before it.
// - SHARPEMU_DIAG_WATCH_USER_DATA=<hash>,<high>,<low>: adds the address user_data[high]:user_data[low] of that program's
//   dispatches to the watched addresses (at most 64).
// Bytes a GPU write may still own are read after it lands (TryReadGuestWord waits), as upstream synchronizes the CPU read.
internal sealed partial class MetalRenderHost
{
    internal sealed class ComputeInputTraceSettings
    {
        public readonly HashSet<ulong> TraceHashes;
        // Immutable: one settings object (ComputeTraceConfigured) is shared by every host; a host keeps the watches a
        // user-data watch adds in its own list (_computeTraceWatches).
        public readonly IReadOnlyList<ulong> WatchAddresses;
        public readonly (ulong Hash, int High, int Low) WatchUserData;

        public ComputeInputTraceSettings(string? traceHashes, string? watchAddresses, string? watchUserData)
        {
            TraceHashes = ParseHexList(traceHashes);
            WatchAddresses = [.. ParseHexList(watchAddresses).Order()];
            WatchUserData = ParseWatchUserData(watchUserData);
        }

        public bool Active => TraceHashes.Count != 0 || WatchAddresses.Count != 0 || WatchUserData.Hash != 0;

        public static ComputeInputTraceSettings FromEnvironment() => new(
            Environment.GetEnvironmentVariable("SHARPEMU_DIAG_TRACE_COMPUTE"),
            Environment.GetEnvironmentVariable("SHARPEMU_DIAG_WATCH_ADDRESS"),
            Environment.GetEnvironmentVariable("SHARPEMU_DIAG_WATCH_USER_DATA"));

        // Hex values, 0x optional, separated by commas or semicolons; zero and unparsable entries are left out.
        internal static HashSet<ulong> ParseHexList(string? text)
        {
            var values = new HashSet<ulong>();
            foreach (var entry in (text ?? string.Empty).Split([',', ';'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                if (ulong.TryParse(entry.Replace("0x", "", StringComparison.OrdinalIgnoreCase), NumberStyles.HexNumber,
                        CultureInfo.InvariantCulture, out var value) && value != 0)
                {
                    values.Add(value);
                }
            }

            return values;
        }

        // hash (hex), high, low (decimal user-data indices); anything else is no watch.
        internal static (ulong Hash, int High, int Low) ParseWatchUserData(string? text)
        {
            var parts = (text ?? string.Empty).Split(',', StringSplitOptions.TrimEntries);
            return parts.Length == 3 &&
                   ulong.TryParse(parts[0].Replace("0x", "", StringComparison.OrdinalIgnoreCase), NumberStyles.HexNumber,
                       CultureInfo.InvariantCulture, out var hash) &&
                   int.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out var high) &&
                   int.TryParse(parts[2], NumberStyles.Integer, CultureInfo.InvariantCulture, out var low) && high >= 0 && low >= 0
                ? (hash, high, low)
                : (0, 0, 0);
        }
    }

    private static readonly ComputeInputTraceSettings ComputeTraceConfigured = ComputeInputTraceSettings.FromEnvironment();

    // Tests set it.
    internal ComputeInputTraceSettings ComputeTrace { get; set; } = ComputeTraceConfigured;

    // Tests read what the trace printed.
    internal TextWriter ComputeTraceOutput { get; set; } = Console.Error;

    // Concurrent resolves record dispatches from several threads.
    private readonly object _computeTraceLock = new();
    private readonly Dictionary<ulong, int> _traceComputeCounts = [];
    private readonly Dictionary<ulong, byte[]> _watchValues = [];
    private ulong _watchPreviousHash;
    private ulong _watchPreviousShader;
    private long _watchDispatches;
    // This host's watches: the settings' addresses, then those its user-data watch added (TraceComputeInputsLocked).
    private List<ulong> _computeTraceWatches = [];
    private ComputeInputTraceSettings? _computeTraceWatchesOf;

    public void TraceComputeInputs(in ShaderStageResources stage, ulong indirectArguments, uint groupsX, uint groupsY, uint groupsZ)
    {
        var settings = ComputeTrace;
        if (!settings.Active || stage.Program is not { } program ||
            (settings.WatchAddresses.Count == 0 && settings.WatchUserData.Hash == 0 && !settings.TraceHashes.Contains(program.Hash)))
        {
            return;
        }

        lock (_computeTraceLock)
        {
            TraceComputeInputsLocked(settings, program, stage, indirectArguments, groupsX, groupsY, groupsZ);
        }
    }

    private void TraceComputeInputsLocked(ComputeInputTraceSettings settings, ShaderProgramInfo program, in ShaderStageResources stage,
        ulong indirectArguments, uint groupsX, uint groupsY, uint groupsZ)
    {
        var output = ComputeTraceOutput;
        if (!ReferenceEquals(_computeTraceWatchesOf, settings))
        {
            _computeTraceWatches = [.. settings.WatchAddresses];
            _computeTraceWatchesOf = settings;
        }

        var watches = _computeTraceWatches;
        if (program.Hash == settings.WatchUserData.Hash && stage.Resources.UserData is { } watchedUserData &&
            Math.Max(settings.WatchUserData.High, settings.WatchUserData.Low) < watchedUserData.Length && watches.Count < 64)
        {
            var watched = ((ulong)watchedUserData[settings.WatchUserData.High] << 32) | watchedUserData[settings.WatchUserData.Low];
            if (!watches.Contains(watched))
            {
                watches.Add(watched);
                output.WriteLine($"[METAL-V2][DIAG] Watch added 0x{watched:X16} from hash=0x{program.Hash:X16} " +
                    $"user_data[{settings.WatchUserData.High}]:[{settings.WatchUserData.Low}]");
            }
        }

        if (watches.Count != 0)
        {
            WatchAddresses(output, watches, program, stage.ShaderBase);
        }

        var traced = _traceComputeCounts.GetValueOrDefault(program.Hash);
        if (!settings.TraceHashes.Contains(program.Hash) || traced >= 4)
        {
            return;
        }

        var sequence = _traceComputeCounts[program.Hash] = traced + 1;
        var resources = stage.Resources;
        var userData = resources.UserData ?? [];
        var prefix = $"[METAL-V2][DIAG] ComputeInputs hash=0x{program.Hash:X16} sequence={sequence}";
        output.WriteLine($"{prefix} shader=0x{stage.ShaderBase:X16} serial={SubmissionSerial} completed={CompletedSerial} " +
            $"groups={groupsX}x{groupsY}x{groupsZ} indirect=0x{indirectArguments:X16} " +
            $"user_data=[{string.Join(',', userData.Select(word => word.ToString("X8", CultureInfo.InvariantCulture)))}]");
        if (indirectArguments != 0)
        {
            TraceGuestRange(output, prefix, "indirect", indirectArguments, 16);
        }

        for (var index = 0; index + 1 < userData.Length; index++)
        {
            var pointer = userData[index] | ((ulong)(userData[index + 1] & 0xFFFF) << 32);
            if (pointer < 0x1_0000_0000 || (pointer & 3) != 0 || !_backing.IsBackedRange(pointer, 1))
            {
                continue;
            }

            var table = TraceGuestRange(output, prefix, $"user_data[{index}] pointer", pointer, 128);
            for (var offset = 0; offset + 16 <= table.Length; offset += 16)
            {
                var descriptor = BufferDescriptorWords.From(MemoryMarshal.Cast<byte, uint>(table.AsSpan(offset, 16)));
                if (descriptor.Address < 0x1_0000_0000 || descriptor.Footprint() is not { } footprint || footprint == 0 ||
                    !_backing.IsBackedRange(descriptor.Address, 1))
                {
                    continue;
                }

                TraceGuestRange(output, prefix,
                    $"user_data[{index}]+{offset} V# stride={descriptor.Stride} records={descriptor.RecordCount} footprint=0x{footprint:X} word3=0x{descriptor.Word3:X8}",
                    descriptor.Address, Math.Min(footprint, 512));
            }
        }

        for (var index = 0; index < resources.Buffers.Length; index++)
        {
            if (resources.Buffers[index] is not { Length: >= 4 } words)
            {
                continue;
            }

            var descriptor = BufferDescriptorWords.From(words);
            var footprint = descriptor.Footprint() ?? 0;
            TraceGuestRange(output, prefix, $"buffer[{index}] stride={descriptor.Stride} records={descriptor.RecordCount} footprint=0x{footprint:X}",
                descriptor.Address, Math.Min(footprint, 512));
        }

        for (var index = 0; index < resources.DeviceAddressRanges.Length; index++)
        {
            var range = resources.DeviceAddressRanges[index];
            TraceGuestRange(output, prefix, $"range[{index}] handle={range.Handle} planned={range.Planned} written={range.Written} size=0x{range.Size:X}",
                range.Base, Math.Min(range.Size == 0 ? 256 : range.Size, 512));
        }
    }

    private void WatchAddresses(TextWriter output, List<ulong> watches, ShaderProgramInfo program, ulong shaderBase)
    {
        var dispatch = ++_watchDispatches;
        foreach (var address in watches)
        {
            var bytes = new byte[16];
            if (!TryReadTraceBytes(address, bytes, out var gpuDirty))
            {
                continue;
            }

            if (_watchValues.TryGetValue(address, out var previous) && previous.AsSpan().SequenceEqual(bytes))
            {
                continue;
            }

            output.WriteLine(
                $"[METAL-V2][DIAG] Watch 0x{address:X16} changed before dispatch #{dispatch} hash=0x{program.Hash:X16} shader=0x{shaderBase:X16} " +
                $"(previous dispatch hash=0x{_watchPreviousHash:X16} shader=0x{_watchPreviousShader:X16}) serial={SubmissionSerial} " +
                $"gpu_dirty={gpuDirty}: {(previous is null ? "first" : Convert.ToHexString(previous))} -> {Convert.ToHexString(bytes)}");
            _watchValues[address] = bytes;
        }

        _watchPreviousHash = program.Hash;
        _watchPreviousShader = shaderBase;
    }

    // The guest's bytes as the next GPU command sees them: bytes no pending GPU write owns are read at once, the others
    // word by word after the write lands (TryReadGuestWord waits for it).
    private bool TryReadTraceBytes(ulong address, Span<byte> bytes, out bool gpuDirty)
    {
        gpuDirty = !TryReadResidentGuestBytes(address, bytes, clean: true);
        if (!gpuDirty)
        {
            return true;
        }

        for (var offset = 0; offset + 4 <= bytes.Length; offset += 4)
        {
            if (!TryReadGuestWord(address + (ulong)offset, out var word))
            {
                return false;
            }

            BinaryPrimitives.WriteUInt32LittleEndian(bytes[offset..], word);
        }

        return true;
    }

    private byte[] TraceGuestRange(TextWriter output, string prefix, string label, ulong address, ulong size)
    {
        size = (size + 3) & ~3ul;
        if (address == 0 || size == 0)
        {
            output.WriteLine($"{prefix} {label} address=0x{address:X16} empty");
            return [];
        }

        var bytes = new byte[size];
        var readable = TryReadTraceBytes(address, bytes, out var gpuDirty);
        var builder = new StringBuilder();
        builder.Append(CultureInfo.InvariantCulture,
            $"{prefix} {label} address=0x{address:X16} bytes={size} gpu_dirty={gpuDirty} readable={readable}");
        if (readable)
        {
            for (var offset = 0; offset < bytes.Length; offset += 4)
            {
                if (offset % 64 == 0)
                {
                    builder.Append(CultureInfo.InvariantCulture, $"\n{prefix}   +{offset:X3}:");
                }

                builder.Append(' ').Append(BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(offset)).ToString("X8", CultureInfo.InvariantCulture));
            }
        }

        output.WriteLine(builder.ToString());
        return readable ? bytes : [];
    }
}
