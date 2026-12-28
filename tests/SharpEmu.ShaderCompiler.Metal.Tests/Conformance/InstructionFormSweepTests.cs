// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Text.RegularExpressions;
using SharpEmu.HLE;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests.Conformance;

/// <summary>
/// Every instruction LLVM's gfx1030 assembler accepts, and the ones only its gfx1013 has, in several operand forms of its
/// encoding: translates to text the Metal compiler takes, or is refused for a reason listed in <see cref="Refusals"/>.
/// <c>Rdna2InstructionForms.txt</c> holds the encodings; <c>rdna2_instruction_forms.py</c> writes it. The Metal compiler
/// runs under SHARPEMU_TEST_REQUIRE_DEVICE=1 only.
/// </summary>
public sealed class InstructionFormSweepTests(ITestOutputHelper output)
{
    private const uint UserCount = 24;
    private const ulong Address = 0x100000;
    private const int BatchSize = 40;

    private sealed record Case(uint Wave, string Family, uint[] Words, string Asm)
    {
        public string Mnemonic => Asm.Split(' ')[0];

        public bool NeedsOwnProgram => Family == "SOPP" || IsSubvectorBranch;

        public bool IsSubvectorBranch => Mnemonic is "s_subvector_loop_begin" or "s_subvector_loop_end";

        public ShaderStage Stage => Family is "VINTRP" or "EXP" || Mnemonic.StartsWith("v_interp", StringComparison.Ordinal) ? ShaderStage.Pixel : ShaderStage.Compute;

        public override string ToString() => $"w{Wave} {Asm} [{string.Join(' ', Words.Select(static word => word.ToString("X8", CultureInfo.InvariantCulture)))}]";
    }

    private static readonly Lazy<ILookup<string, Case>> Table = new(Load);

    public static TheoryData<string> Families() => [.. Table.Value.Select(static family => family.Key)];

    [Theory]
    [MemberData(nameof(Families))]
    public void EveryFormTranslatesToTextMetalTakes(string family)
    {
        var compile = Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1";
        if (compile) Assert.True(MetalNative.IsAvailable, "The required execution gate needs a Metal device.");
        var clock = Stopwatch.StartNew();
        var failures = new ConcurrentBag<string>();
        var translated = new ConcurrentBag<Case>();
        var refusals = Refusals.Where(refusal => refusal.Families.Split(' ').Contains(family)).ToArray();
        var seen = new ConcurrentDictionary<Refusal, int>();
        var options = new ParallelOptions { MaxDegreeOfParallelism = Math.Clamp(Environment.ProcessorCount / 2, 1, 6) };
        Parallel.ForEach(Table.Value[family], options, item =>
        {
            if (Translate([item], out _) is not { } error)
            {
                translated.Add(item);
            }
            else if (refusals.FirstOrDefault(refusal => refusal.Error.IsMatch(error) && refusal.Asm.IsMatch(item.Asm)) is { } refusal)
            {
                seen.AddOrUpdate(refusal, 1, static (_, count) => count + 1);
            }
            else
            {
                failures.Add($"{item}: {error}");
            }
        });
        foreach (var refusal in refusals.Where(refusal => !seen.ContainsKey(refusal)))
        {
            failures.Add($"no longer refused, take it off the list: {refusal.Asm} \"{refusal.Error}\"");
        }

        var programs = 0;
        if (compile)
        {
            // Control flow can skip or end the rest of a batch. Compile these forms individually.
            Parallel.ForEach(translated.GroupBy(static item => (item.Wave, item.Stage, ImageShape(item), item.NeedsOwnProgram)).SelectMany(group =>
                group.OrderBy(static item => item.Asm, StringComparer.Ordinal).Chunk(group.Key.NeedsOwnProgram ? 1 : BatchSize)), options, batch => Compile(batch));
        }

        output.WriteLine($"{family}: {translated.Count} translated, {seen.Values.Sum()} refused, {programs} programs compiled, {clock.Elapsed.TotalSeconds:F1} s");
        Assert.True(failures.IsEmpty, $"{failures.Count} failures:\n" + string.Join('\n', failures.Order(StringComparer.Ordinal).Take(60)));

        // A program that fails is halved down to the instructions at fault.
        bool Compile(Case[] batch)
        {
            Interlocked.Increment(ref programs);
            var error = Translate(batch, out var shader);
            if (error is null)
            {
                // Per-vertex pixel inputs are MSL 4.0.
                if (shader!.UsesPerVertexInputs
                    ? !OperatingSystem.IsMacOSVersionAtLeast(26) ||
                        MetalNative.CompilesOnDevice(shader.Source, Gen5MslShader.PerVertexInputsLanguageVersion, out error)
                    : MetalNative.CompilesOnDevice(shader.Source, out error))
                {
                    return true;
                }

                error = "metal: " + error!.Split('\n').FirstOrDefault(static line => line.Contains("error:", StringComparison.Ordinal), error);
            }

            if (batch.Length == 1 || Compile(batch[..(batch.Length / 2)]) & Compile(batch[(batch.Length / 2)..]))
            {
                failures.Add($"{string.Join("; ", batch.AsEnumerable())}: {error}");
            }

            return false;
        }
    }

    private sealed record Refusal(string Families, Regex Asm, Regex Error);

    private static Refusal Refused(string families, string asm, string error) => new(families, new Regex(asm), new Regex(error));

    // Refused loudly on purpose or for want of a game that needs it.
    private static readonly Refusal[] Refusals =
    [
        // Metal has no counterpart.
        Refused("MIMG", " dim:SQ_RSRC_IMG_2D_MSAA", "^translate: .*multisampled image opcode"),
        Refused("MIMG", " dim:SQ_RSRC_IMG_CUBE .*unorm", "^translate: .*unnormalized-coordinate cube"),
        Refused("MIMG", "^image_gather4h ", "^translate: .*1D horizontal image gather"),
        Refused("SOP1", "^s_rfe_b64 ", "^translate: .*has no host equivalent"),
        Refused("SOPP", "^s_(sethalt|sendmsghalt) ", "^translate: .*has no host equivalent"),
        Refused("SOPP", "^s_endpgm_saved$", "^threw ResourcePlanException"),
        Refused("SOPP", "^s_round_mode ", "^translate: .*only round-to-nearest-even"),
        Refused("SOPK", "^s_getreg_b32 ", "^translate: .*only HW_REG_MODE"),
        Refused("SOPK", "^s_setreg(_imm32)?_b32 ", "^translate: .*fixed at launch"),
        Refused("SOPK", "^s_call_b64 ", "^translate: .*control flow the translator does not follow"),
        Refused("SOPK", "^s_subvector_loop_(begin|end) exec_lo,", "^translate: .*invalid subvector save register"),
        Refused("MTBUF", "^tbuffer_(load|store)_format_d16_xyzw? ", "^translate: .*unsupported typed format"),

        // Only gfx10.1 has these.
        Refused("SMEM", "^s_(scratch_load|(scratch_|buffer_)?store)_dword|^s_dcache_discard|^s_get_waveid_in_workgroup", "^decode: unknown-smem"),
        Refused("DS GDS", "_src2_", "^decode: unknown-ds"),

        Refused("GDS", "^ds_", "^translate: .*unsupported GDS opcode"),
        Refused("GDS", "^ds_(swizzle_b32|read_addtid_b32|write_addtid_b32) ", "^translate: .*not valid on the global data share"),
        Refused("GLOBAL", "^global_(load|store)_dword_addtid ", "^translate: .*needs a .* register pair"),
        Refused("VOP1 VOP3 VOPC", "_f64", "^translate: .*FP64 source .*unsupported operand"),
        Refused("VOP3", "^v_(cndmask_b32|add_co_ci_u32|sub_co_ci_u32|subrev_co_ci_u32)_e64 .* null$", "^translate: .*mask operand must be a scalar register"),
        Refused("VOP3", "^v_(pack_b32_f16|cvt_pknorm_[iu]16_f16) ", "^translate: .*op_sel beyond the two sources"),
        Refused("VOP3P", "^v_dot(2_i32_i16|8_i32_i4) ", "^translate: .*(accumulator|neg_lo/neg_hi on an integer dot product)"),
        Refused("VOP1-SDWA VOP1-DPP", "^v_movrel", "^translate: .*expects an unmodified operand"),
        Refused("SOP1", "^s_movrels", "^translate: .*source must be a scalar register"),
    ];

    // The program around the instructions: vector registers 1..32 come from a buffer, so nothing folds away ...
    private static readonly uint[] Prologue =
    [
        .. Enumerable.Range(0, 8).SelectMany(static index => new[] { 0xE0382000u | (uint)index * 16, 0x80050000u | (uint)(1 + 4 * index) << 8 }), // buffer_load_dwordx4 v[1+4i:4+4i], v0, s[20:23], 0 idxen offset:16i
        0x7D8A0280, // v_cmp_ne_u32 vcc, 0, v1
    ];

    // ... and the registers the instructions write go back to it.
    private static uint[] Epilogue(uint wave) =>
    [
        0x7E500204, 0x7E520205, 0x7E54026A, 0x7E56026B, // v_mov_b32 v40, s4; v41, s5; v42, vcc_lo; v43, vcc_hi
        wave == 64 ? 0xBEFE04C1u : 0xBEFE03C1u, // s_mov exec, -1
        0xE0782000, 0x80052800, // buffer_store_dwordx4 v[40:43], v0, s[20:23], 0 idxen
        0xE0782010, 0x80050500, // v[5:8] offset:16
        0xE0782020, 0x80050900, // v[9:12] offset:32
        0xE0782030, 0x80050C00, // v[12:15] offset:48
        0xE0782040, 0x80051000, // v[16:19] offset:64
        0xBF810000,
    ];

    private static string? Translate(Case[] batch, out Gen5MslShader? shader)
    {
        shader = null;
        try
        {
            var first = batch[0];
            var stage = first.Stage;
            var memory = new FakeGuestMemory();
            // Keep the encoded displacement intact, including 0x1234. A forward subvector
            // branch must land on an instruction within the fixture, never beyond its end.
            var padding = first.IsSubvectorBranch ? Math.Max(0, (int)unchecked((short)first.Words[0])) : 0;
            memory.AddRegion(Address, [.. Prologue, .. batch.SelectMany(static item => item.Words),
                .. Enumerable.Repeat(0xBF800000u, padding), .. Epilogue(first.Wave)]);
            if (!Gen5ShaderTranslator.TryDecodeProgram(new CpuContext(memory, Generation.Gen5), Address, out var program, out var decode))
            {
                return "decode: " + decode;
            }

            var userData = UserData(first);
            var plan = ShaderResourcePlan.Extract(program, stage, 0x1234, 0, UserCount);
            var specialization = ResourceSpecialization.Default(plan.Info);
            var snapshot = new ResourceSnapshot();
            if (!ResourceMaterializer.Materialize(plan, new ResourceRuntimeInputs { UserData = userData, ReadMemory = ReadZero, ReadCleanMemory = ReadZero }, ref snapshot, ref specialization, out var failure))
            {
                return "materialize: " + failure;
            }

            var resources = ResourceMaterializer.ApplyTo(plan, specialization);
            var layout = BindingLayout.Allocate(resources.Info, BindingLayout.CollectUserDataRegisters(program, 0, UserCount, 0),
                BindingLayout.UsesGlobalDataShare(program), ShaderCompileRequest.RequiresFlattenedTable(plan, resources), BindingLayout.ReadsShaderBase(program), 0);
            var compute = stage == ShaderStage.Compute;
            var request = new ShaderCompileRequest(plan, resources, layout)
            {
                WaveSize = first.Wave,
                PixelGuestWave32 = !compute && first.Wave == 32,
                LocalSizeX = compute ? 64u : 1,
                LocalSizeY = 1,
                PixelOutputs = compute ? [] : [new Gen5PixelOutputBinding(0, 0, Gen5PixelOutputKind.Float)],
                PixelInputEnable = 2,
                PixelInputAddress = 2,
                LocalDataShareDwords = compute ? 1024u : 0,
                ScratchDwords = 1024,
                SupportsClipDistance = true,
                EnableGraphicsSubgroupOperations = true,
            };
            return Gen5MslTranslator.TryCompileProgram(request, out shader, out var error) ? null : "translate: " + error;
        }
        catch (Exception exception)
        {
            return $"threw {exception.GetType().Name}: {exception.Message}";
        }
    }

    private static bool ReadZero(ulong address, out uint word)
    {
        word = 0;
        return true;
    }

    // s[8:15] a formatted buffer or an image, s[16:19] a sampler, s[20:23] the plain buffer, s[6:7] a pointer.
    private static uint[] UserData(Case item)
    {
        var data = new uint[UserCount];
        data[2] = 16;
        data[3] = 32;
        data[6] = 0x300000;
        data[8] = 0x200000;
        data[10] = 0x1000;
        data[11] = DescriptorConstants.IdentityDestinationSelect | 77u << 12; // 32_32_32_32 float
        data[20] = 0x400000;
        data[21] = 4u << 16;
        data[22] = 0x1000;
        data[23] = DescriptorConstants.IdentityDestinationSelect;
        if (item.Family != "MIMG") return data;
        var dimension = ImageDimension(item);
        var type = dimension + 8;
        data[8] = 0x2000;
        data[9] = ImageFormat(item) << 20;
        data[10] = 63u << 14 | 15;
        data[11] = type << 28 | DescriptorConstants.IdentityDestinationSelect;
        if (type is 11 or 12 or 13 or 15) data[12] = 5;
        if (type is 14 or 15)
        {
            data[11] |= 2u << 16;
            data[13] = 2u << 4;
        }

        data[18] = 1u << 26;
        return data;
    }

    private static uint ImageDimension(Case item) => (item.Words[0] >> 3) & 7;

    private static uint ImageFormat(Case item) => item.Mnemonic.StartsWith("image_atomic", StringComparison.Ordinal) ? 20u : 71u; // 32 uint, 16_16_16_16 float

    // Images of different shapes cannot share the one descriptor of a program.
    private static uint ImageShape(Case item) => item.Family == "MIMG" ? ImageDimension(item) << 8 | ImageFormat(item) : 0;

    private static ILookup<string, Case> Load() =>
        File.ReadLines(Path.Combine(AppContext.BaseDirectory, "Conformance", "Rdna2InstructionForms.txt"))
            .Where(static line => line.Length > 0 && line[0] != '#')
            .Select(static line => line.Split('\t'))
            .SelectMany(static parts => (parts[0] == "*" ? new[] { 32u, 64u } : [uint.Parse(parts[0], CultureInfo.InvariantCulture)])
                .Select(wave => new Case(wave, parts[1],
                    [.. parts[2].Split(' ').Select(static word => uint.Parse(word, NumberStyles.HexNumber, CultureInfo.InvariantCulture))], parts[3])))
            .ToLookup(static item => item.Family);
}
