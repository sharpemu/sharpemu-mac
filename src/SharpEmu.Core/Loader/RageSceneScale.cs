// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.HLE;
using Write = SharpEmu.Core.Loader.RageInterfaceScale.Write;

namespace SharpEmu.Core.Loader;

/// <summary>
/// Some RAGE builds render the scene at a fixed fraction of the display and upscale it themselves; nothing changes the
/// fraction while the title runs (no dynamic resolution, whatever the GPU time). This caps the scene at the size
/// <see cref="TitleDisplayPatches.SceneEnvironmentVariable"/> asks for by lowering the fraction, so the title's own
/// upscaler, output size and interface stay as they are. It never raises the scene size.
/// <para>The size comes from the upscaler object the title picks, and both are capped. The console's own upscaler sets a
/// render scale and an allocation scale (+0x90, +0x94) to one constant, 2/3, each time its size is asked for, and the
/// size is <c>(int)(scale * display)</c> with the scale held between two more constants. PSSR (PS5 Pro mode) takes the
/// scale from a table of four quality levels, with one size spelled out for level 3 at 3840x2160.</para>
/// </summary>
internal static class RageSceneScale
{
    // vbroadcastss xmm0, [scale]; vmovlps [rdi+0x90], xmm0; ret; padding; then the next method:
    // vmovss xmm0, [rdi+0x90]; vmovss xmm1, [largest]; vbroadcastss xmm2, [smallest]; vminss xmm1, xmm1, xmm0;
    // vcmpltss xmm0, xmm0, [smallest]; vcvtsi2ss xmm3, xmm3, ecx; vblendvps xmm0, xmm1, xmm2, xmm0;
    // vmulss xmm1, xmm0, xmm3; vcvtsi2ss xmm2, xmm4, r8d; vmulss xmm0, xmm0, xmm2; vcvttss2si eax, xmm1; mov [rsi], eax;
    // vcvttss2si eax, xmm0; mov [rdx], eax; ret. Null bytes are wildcards.
    private static readonly byte?[] UpscalerSignature =
    [
        0xC4, 0xE2, 0x79, 0x18, 0x05, null, null, null, null, 0xC5, 0xF8, 0x13, 0x87, 0x90, 0x00, 0x00, 0x00, 0xC3,
        0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
        0xC5, 0xFA, 0x10, 0x87, 0x90, 0x00, 0x00, 0x00, 0xC5, 0xFA, 0x10, 0x0D, null, null, null, null,
        0xC4, 0xE2, 0x79, 0x18, 0x15, null, null, null, null, 0xC5, 0xF2, 0x5D, 0xC8,
        0xC5, 0xFA, 0xC2, 0x05, null, null, null, null, 0x01, 0xC5, 0xE2, 0x2A, 0xD9,
        0xC4, 0xE3, 0x71, 0x4A, 0xC2, 0x00, 0xC5, 0xFA, 0x59, 0xCB, 0xC4, 0xC1, 0x5A, 0x2A, 0xD0,
        0xC5, 0xFA, 0x59, 0xC2, 0xC5, 0xFA, 0x2C, 0xC1, 0x89, 0x06, 0xC5, 0xFA, 0x2C, 0xC0, 0x89, 0x02, 0xC3,
    ];

    private const int ScaleDisplacement = 5;
    private const int SmallestDisplacement = 53;

    // Four bytes of the padding behind the first method, as the operand of a mov eax, imm32: the later passes decode the
    // code up to the next unwind entry and stop at bytes that are no instruction, which a bare constant can be.
    private const int ScaleConstant = 20;
    private const byte MoveToEax = 0xB8;

    // cmp r8d, 2160; jne; cmp ecx, 3840; jne; cmp eax, 3; jne; mov [rsi], 2240; mov eax, 1260; jmp;
    // dec eax; cmp eax, 3; ja; mov eax, eax; lea rdi, [table]; vmovss xmm0, [rdi+rax*4].
    private static readonly byte?[] PssrSignature =
    [
        0x41, 0x81, 0xF8, 0x70, 0x08, 0x00, 0x00, 0x75, 0x1A, 0x81, 0xF9, 0x00, 0x0F, 0x00, 0x00, 0x75, 0x12,
        0x83, 0xF8, 0x03, 0x75, 0x0D, 0xC7, 0x06, 0xC0, 0x08, 0x00, 0x00, 0xB8, 0xEC, 0x04, 0x00, 0x00, 0xEB, 0x3A,
        0xFF, 0xC8, 0x83, 0xF8, 0x03, 0x77, 0x10, 0x89, 0xC0, 0x48, 0x8D, 0x3D, null, null, null, null,
        0xC5, 0xFA, 0x10, 0x04, 0x87,
    ];

    private const int SpelledOutSizeJump = 7;
    private const int TableDisplacement = 47;
    private const int QualityLevels = 4;
    private const uint SpelledOutWidth = 2240;
    private const uint SpelledOutHeight = 1260;

    internal sealed record Plan(IReadOnlyList<Write> Writes, string Description, uint SceneWidth, uint SceneHeight);

    /// <summary>Caps the scene; true when the engine is recognised, so the setting was looked at.</summary>
    internal static bool Apply(
        ICpuMemory memory, IReadOnlyList<EngineResolution.Segment> segments, uint width, uint height, (uint Width, uint Height) limit,
        Action<string>? warn = null)
    {
        warn ??= static message => EngineResolution.Warn("RAGE", message);
        var plans = new[]
        {
            (Mode: "the console's upscaler", Plan: PlanUpscaler(segments, width, height, limit)),
            (Mode: "PSSR", Plan: PlanPssr(segments, width, height, limit)),
        };
        if (plans.All(static entry => entry.Plan is null))
        {
            return false;
        }

        foreach (var (mode, plan) in plans)
        {
            if (plan is null)
            {
                warn($"the scene cap was not applied to {mode}: its scale was not found once in this build, " +
                    "so the title keeps its own scene size whenever it uses it.");
                continue;
            }

            foreach (var write in plan.Writes)
            {
                if (!memory.TryWrite(write.Address, write.Bytes))
                {
                    warn($"the scene cap was refused at 0x{write.Address:X}; the title may keep its own scene size.");
                    return true;
                }
            }

            EngineResolution.Report("RAGE", "scene size", plan.SceneWidth, plan.SceneHeight, plan.Description);
            if (plan.SceneWidth > limit.Width || plan.SceneHeight > limit.Height)
            {
                warn($"the scene cap of {limit.Width}x{limit.Height} was not reached for {mode}: the title holds its scale at a " +
                    $"smallest value, which makes the scene {plan.SceneWidth}x{plan.SceneHeight}.");
            }
        }

        return true;
    }

    /// <summary>The console's own upscaler, or null when it is not recognised.</summary>
    internal static Plan? PlanUpscaler(
        IReadOnlyList<EngineResolution.Segment> segments, uint width, uint height, (uint Width, uint Height) limit)
    {
        if (RageRenderTargetSize.Find(segments, UpscalerSignature) is not { } site ||
            ReadScale(segments, RageInterfaceScale.Target(segments, site + ScaleDisplacement)) is not { } own ||
            ReadScale(segments, RageInterfaceScale.Target(segments, site + SmallestDisplacement)) is not { } smallest)
        {
            return null;
        }

        var scale = Math.Max(CappedScale(own, width, height, limit), smallest);
        var (sceneWidth, sceneHeight) = (Scaled(scale, width), Scaled(scale, height));
        var ownSize = $"{Scaled(own, width)}x{Scaled(own, height)}";
        if (scale >= own)
        {
            var within = sceneWidth <= limit.Width && sceneHeight <= limit.Height ? $", within the cap of {limit.Width}x{limit.Height}" : "";
            return new Plan([], $"the title's own size{within}", sceneWidth, sceneHeight);
        }

        var toConstant = new byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(toConstant, ScaleConstant - (ScaleDisplacement + 4));
        var constant = new byte[5];
        constant[0] = MoveToEax;
        BinaryPrimitives.WriteSingleLittleEndian(constant.AsSpan(1), scale);
        return new Plan(
            [new Write(site + ScaleConstant - 1, constant), new Write(site + ScaleDisplacement, toConstant)],
            $"was {ownSize}, the title upscales it to {width}x{height}; scale at 0x{site:X}", sceneWidth, sceneHeight);
    }

    /// <summary>The PS5 Pro mode's PSSR sizes, or null when they are not recognised.</summary>
    internal static Plan? PlanPssr(
        IReadOnlyList<EngineResolution.Segment> segments, uint width, uint height, (uint Width, uint Height) limit)
    {
        if (RageRenderTargetSize.Find(segments, PssrSignature) is not { } site ||
            RageInterfaceScale.Target(segments, site + TableDisplacement) is not { } table)
        {
            return null;
        }

        var levels = new byte[QualityLevels * sizeof(float)];
        var (sceneWidth, sceneHeight) = (0u, 0u);
        var capped = false;
        for (var level = 0; level < QualityLevels; level++)
        {
            if (ReadScale(segments, table + (ulong)(level * sizeof(float))) is not { } own)
            {
                return null;
            }

            var scale = CappedScale(own, width, height, limit);
            capped |= scale < own;
            BinaryPrimitives.WriteSingleLittleEndian(levels.AsSpan(level * sizeof(float)), scale);
            sceneWidth = Math.Max(sceneWidth, Scaled(scale, width));
            sceneHeight = Math.Max(sceneHeight, Scaled(scale, height));
        }

        if (!capped)
        {
            return new Plan(
                [], $"PSSR's largest, the title's own size, within the cap of {limit.Width}x{limit.Height}", sceneWidth, sceneHeight);
        }

        // The table sits among the constants, where the linker may have given it to another reader too.
        if (References(segments, table, levels.Length) != 1)
        {
            EngineResolution.Warn("RAGE", $"PSSR's scene cap is left out: its scale table at 0x{table:X} has other readers.");
            return null;
        }

        var writes = new List<Write> { new(table, levels) };
        if (width == 3840 && height == 2160 && (SpelledOutWidth > limit.Width || SpelledOutHeight > limit.Height))
        {
            // jne -> jmp: level 3 at 3840x2160 reads the table like every other size.
            writes.Add(new Write(site + SpelledOutSizeJump, [0xEB]));
        }

        return new Plan(writes, $"PSSR's largest, upscaled to {width}x{height}; scales at 0x{table:X}", sceneWidth, sceneHeight);
    }

    /// <summary>The largest scale up to <paramref name="own"/> whose size stays inside <paramref name="limit"/>.</summary>
    internal static float CappedScale(float own, uint width, uint height, (uint Width, uint Height) limit)
    {
        if (Fits(own))
        {
            return own;
        }

        // The title truncates the product, so a quotient that was rounded down would lose the last pixel.
        var scale = Math.Min(limit.Width / (float)width, limit.Height / (float)height);
        var next = MathF.BitIncrement(scale);
        return Fits(next) ? next : scale;

        bool Fits(float value) => Scaled(value, width) <= limit.Width && Scaled(value, height) <= limit.Height;
    }

    /// <summary>A scaled size as the title computes it.</summary>
    internal static uint Scaled(float scale, uint size) => (uint)(scale * (float)size);

    private static float? ReadScale(IReadOnlyList<EngineResolution.Segment> segments, ulong? address) =>
        address is { } at && RageInterfaceScale.Read(segments, at, sizeof(float)) is { } bytes &&
        BinaryPrimitives.ReadSingleLittleEndian(bytes) is > 0 and <= 1 and var scale
            ? scale
            : null;

    // Instructions that end in a [rip+disp32] operand inside the range.
    private static int References(IReadOnlyList<EngineResolution.Segment> segments, ulong start, int length)
    {
        var count = 0;
        foreach (var segment in segments)
        {
            if (!segment.Executable)
            {
                continue;
            }

            var code = segment.Bytes.AsSpan();
            for (var at = 0; at + 5 <= code.Length; at++)
            {
                if ((code[at] & 0xC7) == 0x05 &&
                    segment.Start + (ulong)(at + 5) + (ulong)(long)BinaryPrimitives.ReadInt32LittleEndian(code[(at + 1)..]) - start <
                        (ulong)length)
                {
                    count++;
                }
            }
        }

        return count;
    }
}
