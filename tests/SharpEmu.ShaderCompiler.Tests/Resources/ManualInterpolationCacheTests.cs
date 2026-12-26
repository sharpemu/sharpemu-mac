// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Tests.Resources;

public sealed class ManualInterpolationCacheTests : IDisposable
{
    private const uint PerspectiveCenter = 0x2;
    private static readonly uint[] Controls = [0u, 1u];

    private readonly string _folder = Path.Combine(Path.GetTempPath(), "sharpemu-interpolation-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_folder))
        {
            Directory.Delete(_folder, true);
        }
    }

    private static Gen5Operand V(uint register) => Gen5Operand.Vector(register);

    // Parameter 2 is P0, 0 and 1 the other two vertices.
    private static Gen5ShaderInstruction Move(uint pc, uint destination, uint parameter) =>
        new(pc, Gen5ShaderEncoding.Vintrp, "VInterpMovF32", [0u], [V(parameter)], [V(destination)],
            new Gen5InterpolationControl(0, 1) { Parameter = parameter });

    private static Gen5ShaderInstruction Alu(uint pc, string opcode, uint destination, params Gen5Operand[] sources) =>
        new(pc, opcode == "VSubF32" ? Gen5ShaderEncoding.Vop2 : Gen5ShaderEncoding.Vop3, opcode, [0u], sources, [V(destination)],
            opcode == "VSubF32" ? null : new Gen5Vop3Control(0, 0, 0, false, 0, null));

    // v19 = P0 + I (P1 - P0) + J (P2 - P0) of a slot that passes raw vertex values: the plan has the host interpolate it.
    private static Gen5ShaderProgram Program() => new(0x1000,
    [
        Move(0x00, 10, 2), Move(0x04, 11, 0), Move(0x08, 12, 1),
        Alu(0x0C, "VSubF32", 16, V(11), V(10)),
        Alu(0x10, "VSubF32", 17, V(12), V(10)),
        Alu(0x14, "VFmaF32", 18, V(0), V(16), V(10)),
        Alu(0x1C, "VFmaF32", 19, V(1), V(17), V(18)),
        new Gen5ShaderInstruction(0x24, Gen5ShaderEncoding.Exp, "Exp", [0u], [V(19)], [], new Gen5ExportControl(0, 1, false, true, true)),
        ResourceTestProgram.EndProgram(0x2C),
    ]);

    private Gen5ManualInterpolationPlan? Analyze(Gen5ShaderProgram program, out string reason, uint customMask = 1, uint[]? controls = null) =>
        ManualInterpolationCache.Analyze(program, controls ?? Controls, customMask, PerspectiveCenter, false, _folder, out reason);

    private static byte[] Bytes(Gen5ManualInterpolationPlan? plan, string reason) => ManualInterpolationCache.Write("", plan, reason);

    private string[] Files() => Directory.Exists(_folder) ? Directory.GetFiles(_folder, "*" + ManualInterpolationCache.Extension) : [];

    [Theory]
    [InlineData(0u)]
    [InlineData(1u)]
    public void TheSecondSessionReadsWhatTheFirstAnalyzed(uint customMask)
    {
        var direct = Gen5ManualInterpolation.Analyze(Program(), Controls, customMask, PerspectiveCenter, false, out var directReason);
        // Without raw vertex values that is no interpolation; the answer that there is no plan is kept as well.
        Assert.Equal(customMask != 0, direct is { Rewrites.Count: > 0 });
        var first = Analyze(Program(), out var firstReason, customMask);
        var file = Assert.Single(Files());
        var written = File.GetLastWriteTimeUtc(file);

        // Another program object, as the next session decodes one.
        var second = Analyze(Program(), out var secondReason, customMask);

        Assert.Equal(Bytes(direct, directReason), Bytes(first, firstReason));
        Assert.Equal(Bytes(direct, directReason), Bytes(second, secondReason));
        Assert.Equal(written, File.GetLastWriteTimeUtc(Assert.Single(Files())));
    }

    [Fact]
    public void AProgramIsAnalyzedOncePerInputs()
    {
        var program = Program();
        var plan = Analyze(program, out _);
        Directory.Delete(_folder, true);

        Assert.Same(plan, Analyze(program, out _));
        Assert.Empty(Files());

        _ = Analyze(program, out _, customMask: 0);
        Assert.Single(Files());
        _ = Analyze(program, out _, controls: [0u, 2u]);
        Assert.Equal(2, Files().Length);
    }

    [Fact]
    public void EveryFieldOfAPlanComesBack()
    {
        var plan = new Gen5ManualInterpolationPlan
        {
            Attributes = 0x8000_0005, UnreadAttributes = 0x4, Barycentrics = 0x22, LeavesFirstPhases = true,
            Interpolants = [new(3, Gen5InterpolantKind.HalfHigh, 4), new(31, Gen5InterpolantKind.Int, 0)],
            Rewrites = [new(0x1234, 200, 3, 2, Gen5InterpolantKind.Byte3, -0.5f, float.Epsilon, true, 0xC)],
        };

        Assert.True(ManualInterpolationCache.TryRead(ManualInterpolationCache.Write("key", plan, "why"), "key", out var read, out var reason));

        Assert.Equal("why", reason);
        Assert.Equal(System.Text.Json.JsonSerializer.Serialize(plan), System.Text.Json.JsonSerializer.Serialize(read));
        Assert.False(ManualInterpolationCache.TryRead(ManualInterpolationCache.Write("key", plan, "why"), "other", out _, out _));
    }

    [Fact]
    public void ADamagedFileIsAnalyzedAgain()
    {
        var expected = Bytes(Analyze(Program(), out var reason), reason);
        var file = Assert.Single(Files());
        var bytes = File.ReadAllBytes(file);
        bytes[^1] ^= 0xFF;
        File.WriteAllBytes(file, bytes);

        Assert.Equal(expected, Bytes(Analyze(Program(), out reason), reason));
        Assert.NotEqual(bytes, File.ReadAllBytes(file));

        File.WriteAllBytes(file, bytes[..20]);
        Assert.Equal(expected, Bytes(Analyze(Program(), out reason), reason));
    }

    [Fact]
    public void ATrimCountsTheseEntriesToo()
    {
        Directory.CreateDirectory(_folder);
        var old = Path.Combine(_folder, "old" + ManualInterpolationCache.Extension);
        File.WriteAllBytes(old, new byte[100]);
        File.SetLastWriteTimeUtc(old, DateTime.UtcNow.AddDays(-2));
        File.SetLastAccessTimeUtc(old, DateTime.UtcNow.AddDays(-2));
        File.WriteAllBytes(Path.Combine(_folder, "new.graph"), new byte[100]);

        Assert.Equal(100, ScalarGraphDiskCache.Trim(_folder, 50, 200, 160));
        Assert.False(File.Exists(old));
    }
}
