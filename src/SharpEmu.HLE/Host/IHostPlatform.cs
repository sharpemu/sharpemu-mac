// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.HLE.Host;

/// <summary>
/// Aggregates the host-OS primitives the native execution engine depends on.
/// Each supported platform provides one implementation; consumers reach the
/// process-wide instance through <see cref="HostPlatform.Current"/> or accept
/// one by injection.
/// </summary>
public interface IHostPlatform
{
    IHostMemory Memory { get; }

    IHostThreading Threading { get; }

    IHostSymbolResolver Symbols { get; }

    IHostAudioOutput Audio { get; }

    IHostInput Input { get; }

    /// <summary>
    /// Host facts the guest TSC rewrite needs beyond CPUID, established by the host package (for example by running
    /// the instructions once). The default is CPUID-only: nothing probed, and an RDTSCP's TSC_AUX taken to be the
    /// CPU number, as on real x86-64 hardware.
    /// </summary>
    HostTscInstructionFacts ProbeTscInstructions() => HostTscInstructionFacts.CpuidOnly;
}

/// <summary>
/// What the host package established about the instructions the guest TSC rewrite emits.
/// </summary>
/// <param name="ExecutesBmi2">MULX and RORX ran and gave the right result although CPUID may not report BMI2.</param>
/// <param name="TscAuxIsCpuNumber">An RDTSCP's TSC_AUX names the CPU, as the console's and real x86-64 hosts' do.</param>
/// <param name="Evidence">One phrase for the log saying how this was established.</param>
public readonly record struct HostTscInstructionFacts(bool ExecutesBmi2, bool TscAuxIsCpuNumber, string Evidence)
{
    public static HostTscInstructionFacts CpuidOnly { get; } = new(false, true, "not probed on this host");
}
