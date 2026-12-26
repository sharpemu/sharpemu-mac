// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// SHARPEMU_METAL_V2_CAP_CAPTURE=<hash> with SHARPEMU_METAL_V2_CAP_CAPTURE_DIR=<dir> (diagnostic): when that compute program
// hits the step cap, what it read and how it came to be, the first MaxCapCaptures times: <dir>/cap-<n>.txt, the dispatches
// and other recorded GPU writes before it in order (serial, encoder, how each was ordered behind the one before, groups,
// user data, table words, buffers with where they were bound), and for each of its last dispatches the bytes of its buffers,
// the first with three times its size ahead of it: a BVH builder keeps the sorted keys and the leaf map right before the
// parent links the program walks. Unlike SHARPEMU_METAL_V2_DUMP_DISPATCH_INPUTS it never waits for the GPU, which would hide
// a race: the cap is looked for where the host has waited anyway, before anything that overwrites those bytes is recorded.
// SHARPEMU_METAL_V2_CAP_CAPTURE_WITH=<hash>[,<hash>...] writes what the last dispatches of those programs bound as well, as
// it is at the cap, each range once: the passes that made what the capped program read.
internal sealed partial class MetalRenderHost
{
    private const int MaxCapCaptures = 4;
    private const int CapCaptureLines = 16384;
    private const int CapCaptureDispatches = 96;
    private const ulong CapCaptureMaxBytes = 32UL << 20;
    private const ulong CapCaptureTotalBytes = 256UL << 20;

    internal ulong CapCaptureHash { get; set; } = ulong.TryParse(
        (Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_CAP_CAPTURE") ?? string.Empty).Replace("0x", string.Empty, StringComparison.OrdinalIgnoreCase),
        NumberStyles.HexNumber, CultureInfo.InvariantCulture, out var hash) ? hash : 0;

    internal string? CapCaptureDirectory { get; set; } = Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_CAP_CAPTURE_DIR");

    internal HashSet<ulong> CapCaptureWith { get; } =
        (Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_CAP_CAPTURE_WITH") ?? string.Empty)
            .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(static text => ulong.TryParse(text.Replace("0x", string.Empty, StringComparison.OrdinalIgnoreCase), NumberStyles.HexNumber,
                CultureInfo.InvariantCulture, out var value) ? value : 0)
            .Where(static value => value != 0).ToHashSet();

    private readonly record struct CapCaptureDispatch(long Line, ulong Serial, (ulong Address, ulong Size)[] Buffers);

    private string?[] _capCaptureRing = [];
    private readonly Queue<CapCaptureDispatch> _capCaptureDispatches = new();
    private long _capCaptureLine;
    private int _capCaptures;
    private MetalStageBindings? _capCaptureStage;
    private string _capCaptureGroups = string.Empty;

    private bool CapCaptureOn => CapCaptureHash != 0 && _capCaptures < MaxCapCaptures && CapCaptureDirectory is { Length: > 0 };

    private void AddCapCaptureLine(string text)
    {
        if (_capCaptureRing.Length == 0)
        {
            _capCaptureRing = new string?[CapCaptureLines];
        }

        _capCaptureRing[_capCaptureLine++ % CapCaptureLines] = text;
    }

    // A compute stage's storage buffers were bound: the next dispatch reads and writes them.
    private void NoteCapCaptureStage(MetalStageBindings stage)
    {
        if (CapCaptureOn && stage.Program.Stage == ShaderStageKind.Compute)
        {
            _capCaptureStage = stage;
        }
    }

    private void NoteCapCaptureGroups(uint groupsX, uint groupsY, uint groupsZ, ulong indirect)
    {
        if (CapCaptureOn)
        {
            _capCaptureGroups = indirect != 0 ? $"indirect:{indirect:X}" : $"{groupsX}x{groupsY}x{groupsZ}";
        }
    }

    // order: B a barrier before it, - none (the guest marked it), F the first of its encoder or right behind a barrier, S a serial encoder.
    internal void NoteCapCaptureDispatch(MetalEncoder encoder, char order)
    {
        if (!CapCaptureOn)
        {
            return;
        }

        var text = new StringBuilder(256);
        text.Append(CultureInfo.InvariantCulture, $"D {_submissionSerial} e{encoder.Handle & 0xFFFFFF:X} {order} g={_capCaptureGroups}");
        _capCaptureGroups = string.Empty;
        var stage = _capCaptureStage;
        _capCaptureStage = null;
        if (stage?.StageResources.Resources is not { } snapshot)
        {
            // A replayed dispatch that writes nothing binds no buffers of its own.
            text.Append(CultureInfo.InvariantCulture, $" h={_pendingComputePipeline?.VertexHash ?? 0:X16} replayed");
            AddCapCaptureLine(text.ToString());
            return;
        }

        text.Append(CultureInfo.InvariantCulture, $" h={stage.Program.Hash:X16} ud=");
        AppendWords(text, snapshot.UserData);
        text.Append(" t=");
        AppendWords(text, snapshot.FlattenedResourceTable);
        var ranges = new (ulong, ulong)[stage.BufferCount];
        for (var index = 0; index < stage.BufferCount; index++)
        {
            var range = stage.Buffers[index];
            var words = snapshot.Buffers[index];
            if (words.Length < 4 || !range.IsValid)
            {
                text.Append(CultureInfo.InvariantCulture, $" {index}:null");
                continue;
            }

            var descriptor = BufferDescriptorWords.From(words);
            ranges[index] = (descriptor.Address, range.Size);
            var written = stage.Program.Resources?.Info.Buffers is { } infos && index < infos.Count && infos[index].Written;
            text.Append(CultureInfo.InvariantCulture,
                $" {index}{(written ? "w" : string.Empty)}:{descriptor.Address:X}+{range.Size:X}/{descriptor.Stride:X}{(_guestMemory.IsInPlace(range) ? string.Empty : "!staged")}@{range.GpuAddress:X}");
        }

        if (stage.Program.Hash == CapCaptureHash || CapCaptureWith.Contains(stage.Program.Hash))
        {
            _capCaptureDispatches.Enqueue(new CapCaptureDispatch(_capCaptureLine, _submissionSerial, ranges));
            if (_capCaptureDispatches.Count > CapCaptureDispatches)
            {
                _capCaptureDispatches.Dequeue();
            }
        }

        AddCapCaptureLine(text.ToString());
    }

    private static void AppendWords(StringBuilder text, IReadOnlyList<uint>? words)
    {
        for (var index = 0; index < (words?.Count ?? 0) && index < 48; index++)
        {
            text.Append(index == 0 ? string.Empty : ",").Append(words![index].ToString("X", CultureInfo.InvariantCulture));
        }
    }

    // Any other recorded GPU write. Labels are left out: tens of thousands a second, four or eight bytes each.
    private void NoteCapCaptureWrite(ulong address, ulong size, MetalGpuWriteOrigin origin)
    {
        if (origin is not (MetalGpuWriteOrigin.StorageBuffer or MetalGpuWriteOrigin.EndOfPipeLabel) && CapCaptureOn)
        {
            AddCapCaptureLine(string.Create(CultureInfo.InvariantCulture, $"W {_submissionSerial} {origin} {address:X}+{size:X}"));
        }
    }

    // The host has waited for the GPU: a cap of the work it waited for is reported now, not at the next flush.
    private void ReportCapsAfterWait()
    {
        if (CapCaptureOn && _stepReportSlotByHash.TryGetValue(CapCaptureHash, out var slot) && _stepReportContents != 0 &&
            StepReportWords[slot * StepReportStride] != 0)
        {
            ReportStepCaps();
        }
    }

    private void CaptureCap(ulong hash, uint hits)
    {
        if (hash != CapCaptureHash || !CapCaptureOn)
        {
            return;
        }

        var prefix = Path.Combine(CapCaptureDirectory!, $"cap-{_capCaptures++}");
        try
        {
            Directory.CreateDirectory(CapCaptureDirectory!);
            using (var text = new StreamWriter(prefix + ".txt"))
            {
                text.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"hash={hash:X16} invocations={hits} recording={_submissionSerial} completed={CompletedSerial} lines={_capCaptureLine}"));
                // The newest first: the ranges of the build that capped, before those of the builds ahead of it.
                var written = new Dictionary<(ulong, ulong), string>();
                var total = 0UL;
                foreach (var dispatch in _capCaptureDispatches.Reverse())
                {
                    for (var index = 0; index < dispatch.Buffers.Length; index++)
                    {
                        var (address, size) = dispatch.Buffers[index];
                        if (size == 0)
                        {
                            continue;
                        }

                        var ahead = index == 0 ? Math.Min((3 * size) + 1024, address) & ~3UL : 0;
                        if (written.TryGetValue((address - ahead, ahead + size), out var same))
                        {
                            text.WriteLine(string.Create(CultureInfo.InvariantCulture,
                                $"dump line={dispatch.Line} serial={dispatch.Serial} b{index}={address:X}+{size:X} from={address - ahead:X} bytes={Math.Min(ahead + size, CapCaptureMaxBytes):X} read=True file={same}"));
                            continue;
                        }

                        if (total > CapCaptureTotalBytes)
                        {
                            continue;
                        }

                        var bytes = new byte[Math.Min(ahead + size, CapCaptureMaxBytes)];
                        total += (ulong)bytes.Length;
                        var read = _memory.TryRead(address - ahead, bytes);
                        var name = $"{Path.GetFileName(prefix)}-{dispatch.Line}-b{index}.bin";
                        File.WriteAllBytes(Path.Combine(CapCaptureDirectory!, name), bytes);
                        written[(address - ahead, ahead + size)] = name;
                        text.WriteLine(string.Create(CultureInfo.InvariantCulture,
                            $"dump line={dispatch.Line} serial={dispatch.Serial} b{index}={address:X}+{size:X} from={address - ahead:X} bytes={bytes.Length:X} read={read} file={name}"));
                    }
                }

                for (var line = Math.Max(0, _capCaptureLine - CapCaptureLines); line < _capCaptureLine; line++)
                {
                    text.WriteLine($"{line} {_capCaptureRing[line % CapCaptureLines]}");
                }
            }

            Console.Error.WriteLine($"[METAL-V2][CAP-CAPTURE] hash=0x{hash:X16} invocations={hits} dispatches={_capCaptureDispatches.Count} -> {prefix}.txt");
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[METAL-V2][CAP-CAPTURE] cannot write: {error.Message}");
        }
    }
}
