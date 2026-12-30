// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests.Conformance;

/// <summary>
/// Runs one raw-encoded VALU instruction over many lanes on the device, in the conformance
/// program layout (<see cref="ConformancePrograms.Vector"/>): per lane v1, v2, v3 are the
/// sources and v7 the destination (preset to <c>old</c>), stored back as one dword. The
/// instruction is spliced in by its words, so forms without an llvm-mc table row (the F16
/// transcendentals, VOP3 modifier variants) run through the real decoder and translator.
/// </summary>
internal static class NumericSweep
{
    // What the sweeps are held against is the guest's arithmetic, not the GPU's own handling of zeros, denormals and log2.
    private static readonly Gen5MslCodegenOptions GuestRules = Gen5MslCodegenOptions.FromEnvironment with { NativeFloatEdges = false };

    private const int Wave = 64;
    // v_fract_f32_e32 v7, v1: a table row the placeholder program is assembled with.
    private const uint Placeholder = 0x7E0E4101;

    /// <summary>VOP1 <paramref name="opcode"/> v7, v1.</summary>
    public static uint[] Vop1(uint opcode) => [0x7E000000u | (7u << 17) | (opcode << 9) | 0x101u];

    /// <summary>VOP3 <paramref name="opcode"/> v7, v1, v2, v3 with abs/neg masks.</summary>
    public static uint[] Vop3(uint opcode, uint abs = 0, uint neg = 0, uint sources = 3) =>
    [
        0xD4000000u | (opcode << 16) | (abs << 8) | 7u,
        257u | (sources > 1 ? 258u << 9 : 0) | (sources > 2 ? 259u << 18 : 0) | (neg << 29),
    ];

    /// <summary>buffer_load_format_xy v7, v20, s[8:11], 0 offen: the lane's first dword through the V#'s format.</summary>
    public static readonly uint[] LoadFormatXy = [0xE0041000, 0x80020714];

    /// <summary>buffer_store_format_x v1, v20, s[8:11], 0 offen offset:120, then buffer_load_dword v7 of the
    /// stored dword: v1 encoded with the V#'s format.</summary>
    public static readonly uint[] StoreFormatX =
        [0xE0101078, 0x80020114, 0xBBFD0000, 0xE0301078, 0x80020714, 0xBF8C3F70];

    public static uint[] Run(uint[] instruction, IReadOnlyList<uint> a, IReadOnlyList<uint>? b = null,
        IReadOnlyList<uint>? c = null, uint old = 0, uint floatMode = 0xC0, uint descriptorFormat = 0)
    {
        var mode = new AluMode(floatMode, false, true);
        var words = Assemble(instruction);
        var request = ConformanceRunner.Request(words, Wave, mode);
        if (descriptorFormat != 0)
        {
            var fixture = new Gen5ComputeFixture("numeric-sweep", [.. words], 8, Wave * ConformancePrograms.LaneBytes);
            var userData = new uint[16];
            userData[8] = 0x200000;
            userData[10] = (uint)(Wave * ConformancePrograms.LaneBytes);
            userData[11] = DescriptorConstants.IdentityDestinationSelect | (descriptorFormat << 12);
            request = Gen5ComputeFixtures.RequestOrThrow(Gen5ComputeFixtures.DecodeOrThrow(fixture), ShaderStage.Compute,
                Wave, Wave, runtimeInputs: new ResourceRuntimeInputs { UserData = userData },
                ieeeMode: mode.Ieee, floatMode: mode.FloatMode, dx10Clamp: mode.Dx10Clamp);
        }

        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, GuestRules), error);
        Assert.True(MetalNative.TryCompileLibrary(shader!.Source, out var library, out error), error + shader.Source);
        var results = new uint[a.Count];
        var buffer = new byte[Wave * ConformancePrograms.LaneBytes];
        for (var first = 0; first < a.Count; first += Wave)
        {
            buffer.AsSpan().Clear();
            for (var lane = 0; lane < Wave; lane++)
            {
                var index = Math.Min(first + lane, a.Count - 1);
                Set(buffer, lane, 0, a[index]);
                Set(buffer, lane, 1, b?[index] ?? 0);
                Set(buffer, lane, 2, c?[index] ?? 0);
                Set(buffer, lane, 6, old);
                Set(buffer, lane, 9, 1); // v10 != 0: the lane is in EXEC
            }

            var failure = ConformanceRunner.Execute(shader, library, Wave, buffer, out var result);
            Assert.True(failure is null, failure);
            for (var lane = 0; lane < Wave && first + lane < a.Count; lane++)
            {
                results[first + lane] = BinaryPrimitives.ReadUInt32LittleEndian(
                    result.AsSpan(lane * ConformancePrograms.LaneBytes + ConformancePrograms.OutputDword * 4));
            }
        }

        return results;
    }

    /// <summary>The compiled MSL source of the instruction in the sweep program.</summary>
    public static string Source(uint[] instruction)
    {
        var request = ConformanceRunner.Request(Assemble(instruction), Wave, AluMode.Default);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, GuestRules), error);
        return shader!.Source;
    }

    private static uint[] Assemble(uint[] instruction)
    {
        var missing = new List<string>();
        var words = ConformancePrograms.Assemble(ConformancePrograms.Vector("v_fract_f32_e32 v7, v1", Wave), Wave, missing);
        Assert.True(words is not null, "missing encodings: " + string.Join(" | ", missing));
        var at = Array.IndexOf(words!, Placeholder);
        Assert.True(at >= 0 && Array.IndexOf(words!, Placeholder, at + 1) < 0, "the placeholder is not unique");
        return [.. words![..at], .. instruction, .. words[(at + 1)..]];
    }

    private static void Set(byte[] buffer, int lane, int dword, uint value) =>
        BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(lane * ConformancePrograms.LaneBytes + dword * 4), value);

    public static bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1") return false;
        Assert.True(MetalNative.IsAvailable, "The required execution gate needs a Metal device.");
        return true;
    }
}
