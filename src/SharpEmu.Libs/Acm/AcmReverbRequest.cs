// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using SharpEmu.HLE;

namespace SharpEmu.Libs.Acm;

/// <summary>
/// One sceAcm_ConvReverb_SharedInput call as the title made it. The arrays of descriptor addresses and the gains are read
/// in the call: titles keep them on the caller's stack. What the descriptors name is read when the job runs.
/// </summary>
internal sealed class AcmReverbRequest
{
    private const uint MaxOutputs = 64;

    private readonly ulong[] _impulses;
    private readonly ulong[] _outputs;
    private readonly float[]? _gains;
    private readonly int _readableGains;

    private AcmReverbRequest(ulong input, ulong[] impulses, ulong[] outputs, float[]? gains, int readableGains)
    {
        InputAddress = input;
        _impulses = impulses;
        _outputs = outputs;
        _gains = gains;
        _readableGains = readableGains;
        Control = HostFloatingPointControl.Capture();
    }

    public ulong InputAddress { get; }

    public int OutputCount => _impulses.Length;

    /// <summary>The floating-point control of the calling guest thread, which the job's results depend on.</summary>
    public HostFloatingPointControl Control { get; }

    /// <summary>The batch that ran this job before its own started (AcmReverbBatches.CompleteBefore), or null.</summary>
    public AcmReverbBatches.Batch? Early { get; set; }

    /// <summary>What the job returned there, a fault until it has: its own batch reports this and does not run it again.</summary>
    public OrbisGen2Result EarlyResult { get; set; } = OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;

    /// <summary>The call's request, or null when an argument it cannot do without is missing.</summary>
    public static AcmReverbRequest? Read(
        CpuContext ctx, ulong input, uint outputCount, ulong impulseDescriptors, ulong gains, ulong outputDescriptors)
    {
        if (input == 0 || outputCount == 0 || impulseDescriptors == 0 || outputDescriptors == 0)
        {
            return null;
        }

        var count = (int)Math.Min(outputCount, MaxOutputs);
        var impulses = new ulong[count];
        var outputs = new ulong[count];
        var values = gains != 0 ? new float[count] : null;
        var readable = 0;
        Span<byte> gain = stackalloc byte[sizeof(float)];
        for (var index = 0; index < count; index++)
        {
            // An address that cannot be read stays 0, which the job reports as the same fault when it reaches that output.
            _ = ctx.TryReadUInt64(impulseDescriptors + ((ulong)index * sizeof(ulong)), out impulses[index]);
            _ = ctx.TryReadUInt64(outputDescriptors + ((ulong)index * sizeof(ulong)), out outputs[index]);
            if (values is not null && readable == index && ctx.Memory.TryRead(gains + ((ulong)index * sizeof(float)), gain))
            {
                values[index] = BinaryPrimitives.ReadSingleLittleEndian(gain);
                readable++;
            }
        }

        return new AcmReverbRequest(input, impulses, outputs, values, readable);
    }

    public ulong Impulse(int index) => _impulses[index];

    /// <summary>Reads output <paramref name="index"/>'s impulse and output descriptors.</summary>
    public bool TryReadOutput(ICpuMemory memory, int index, Span<byte> impulse, Span<byte> output) =>
        _impulses[index] != 0 && _outputs[index] != 0 &&
        memory.TryRead(_impulses[index], impulse) && memory.TryRead(_outputs[index], output);

    /// <summary>Output <paramref name="index"/>'s gain: 1 without a table; false when its entry could not be read.</summary>
    public bool TryGetGain(int index, out float gain)
    {
        gain = _gains is null ? 1f : _gains[index];
        return _gains is null || index < _readableGains;
    }
}

/// <summary>
/// The rounding and flush-to-zero control of a host thread. An HLE export runs under the guest thread's (the import path
/// does not load the host's), so work an export hands to another thread needs it there for the same bits.
/// </summary>
internal readonly unsafe struct HostFloatingPointControl
{
    // macOS's fenv_t is 16 bytes on both architectures: the x87 control and status words, then MXCSR at +4 (x86-64); FPSR,
    // then FPCR at +8 (arm64).
    private const int MxcsrOffset = 4;
    private const uint MxcsrExceptionMasks = 0x1F80;

    private readonly ulong _low;
    private readonly ulong _high;

    private HostFloatingPointControl(ulong low, ulong high)
    {
        _low = low;
        _high = high;
    }

    /// <summary>Whether this host's control can be read and set here. Without it a job runs on the thread that asked.</summary>
    public static bool IsSupported { get; } = OperatingSystem.IsMacOS() &&
        RuntimeInformation.ProcessArchitecture is Architecture.X64 or Architecture.Arm64;

    public static HostFloatingPointControl Capture()
    {
        if (!IsSupported)
        {
            return default;
        }

        var environment = stackalloc ulong[2];
        return fegetenv(environment) == 0
            ? new HostFloatingPointControl(environment[0], environment[1])
            : throw new InvalidOperationException("fegetenv failed.");
    }

    /// <summary>Puts the calling thread under this control.</summary>
    public void Apply() => Apply(0);

    /// <summary>The same with every floating-point exception masked: a job on another thread must not trap there.</summary>
    public void ApplyMasked() => Apply(MxcsrExceptionMasks);

    private void Apply(uint extraMxcsr)
    {
        if (!IsSupported)
        {
            throw new PlatformNotSupportedException("The floating-point control of this host cannot be set.");
        }

        var environment = stackalloc ulong[2] { _low, _high };
        if (RuntimeInformation.ProcessArchitecture == Architecture.X64)
        {
            *(uint*)((byte*)environment + MxcsrOffset) |= extraMxcsr;
        }

        if (fesetenv(environment) != 0)
        {
            throw new InvalidOperationException("fesetenv failed.");
        }
    }

    [DllImport("libSystem.B.dylib")]
    private static extern int fegetenv(ulong* environment);

    [DllImport("libSystem.B.dylib")]
    private static extern int fesetenv(ulong* environment);
}
