// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Pipelines;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// The resolve memo's key: equal for equal registers and draw inputs, different for any word the resolution reads, and
// a miss told apart by the half that differs.
public sealed class GraphicsResolveMemoKeyTests
{
    private static readonly KeptGraphicsFlags Flags = new(PixelActive: true, DepthBound: false, DepthAspectBound: false,
        StencilAspectBound: false, TriangleList: true, StartInstanceUserData: -1);

    private static RegisterBanks Banks()
    {
        var banks = new RegisterBanks(static message => new InvalidOperationException(message));
        banks.Shader.Vertex.ExportAddress = 0x1000;
        banks.Shader.Pixel.Address = 0x2000;
        banks.Shader.Vertex.GeometryUserScalars.Set(0, 0x1234, UserScalarKind.Unknown);
        banks.Shader.Pixel.UserScalars.Set(0, 0x5678, UserScalarKind.Unknown);
        return banks;
    }

    private static bool Fill(GraphicsResolveMemo memo, RegisterBanks banks, KeptGraphicsFlags? flags = null) =>
        memo.Fill(banks, [ColorComponentMap.Identity], flags ?? Flags, new PixelOutputBlendBits(0));

    [Fact]
    public void EqualBanksFindTheStoredKeyAndAChangedWordDoesNot()
    {
        var memo = new GraphicsResolveMemo(ResolveMemoMode.Shadow, 64);
        var banks = Banks();
        Assert.True(Fill(memo, banks));
        Assert.Null(memo.Find());
        var stored = memo.Store();
        Assert.True(Fill(memo, Banks()));
        Assert.Same(stored, memo.Find());

        banks.Context.ColorTargets[3] = banks.Context.ColorTargets[3] with { Info = 1 };
        Assert.True(Fill(memo, banks));
        Assert.Null(memo.Find());
        Assert.Equal(ResolveMemoKeyMiss.RegistersOnly, memo.ClassifyMiss());

        Assert.True(Fill(memo, Banks(), Flags with { DepthBound = true }));
        Assert.Null(memo.Find());
    }

    [Fact]
    public void AUserDataWordOnlyMissIsToldApartAndAnUnreadWordIsNotInTheKey()
    {
        var memo = new GraphicsResolveMemo(ResolveMemoMode.Shadow, 64);
        Assert.True(Fill(memo, Banks()));
        memo.Store();

        var banks = Banks();
        banks.Shader.Pixel.UserScalars.Set(0, 0x9999, UserScalarKind.Unknown);
        Assert.True(Fill(memo, banks));
        Assert.Null(memo.Find());
        Assert.Equal(ResolveMemoKeyMiss.UserDataOnly, memo.ClassifyMiss());

        // A pixel stage the draw does not run is not part of its key.
        Assert.True(Fill(memo, Banks(), Flags with { PixelActive = false }));
        memo.Store();
        Assert.True(Fill(memo, banks, Flags with { PixelActive = false }));
        Assert.NotNull(memo.Find());

        // A user data count over the bank is refused (the full resolution stops on it).
        var over = Banks();
        over.Shader.Vertex.GeometryResource2 = over.Shader.Vertex.GeometryResource2 with { UserScalarCount = 40 };
        Assert.False(Fill(memo, over));
    }

    public static TheoryData<string> ShaderInterfaceFields =>
        [.. typeof(ShaderInterfaceRegisters).GetFields(BindingFlags.Instance | BindingFlags.Public).Select(static register => register.Name)];

    // The key holds the whole shader interface, so a register added to it has to come into the key as well. Alpha to mask was
    // missing: a depth-only cutout was drawn with the pixel program of the same draw without it, and wrote depth everywhere.
    [Theory]
    [MemberData(nameof(ShaderInterfaceFields))]
    public void EveryRegisterOfTheShaderInterfaceIsInTheKey(string name)
    {
        var memo = new GraphicsResolveMemo(ResolveMemoMode.Shadow, 64);
        Assert.True(Fill(memo, Banks()));
        var (key, registers) = (memo.Key.ToArray(), memo.RegisterKey.ToArray());
        var banks = Banks();
        var field = typeof(ShaderInterfaceRegisters).GetField(name)!;
        var target = banks.ShaderInterfaceForWrite;
        var value = field.GetValue(target)!;
        if (value is Array array)
        {
            array.SetValue(Changed(array.GetValue(array.Length - 1)!), array.Length - 1);
        }
        else
        {
            field.SetValue(target, Changed(value));
        }

        Assert.True(Fill(memo, banks));
        Assert.NotEqual(key, memo.Key.ToArray());
        Assert.NotEqual(registers, memo.RegisterKey.ToArray());
    }

    // The value with one bit of each of its fields turned.
    private static object Changed(object value)
    {
        switch (value)
        {
            case bool flag: return !flag;
            case byte number: return (byte)(number ^ 1);
            case uint number: return number ^ 1;
        }

        var type = value.GetType();
        Assert.True(type is { IsValueType: true, IsPrimitive: false }, $"{type} is not known to this test.");
        foreach (var field in type.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic))
        {
            field.SetValue(value, field.FieldType.IsEnum ? Enum.ToObject(field.FieldType, 1) : Changed(field.GetValue(value)!));
        }

        return value;
    }

    // One set (capacity = ways) keeps that many keys and replaces the least recently used one.
    [Fact]
    public void ASetKeepsItsWaysAndReplacesTheLeastRecentlyUsedKey()
    {
        var memo = new GraphicsResolveMemo(ResolveMemoMode.Shadow, GraphicsResolveMemo.Ways);
        var keys = Enumerable.Range(0, GraphicsResolveMemo.Ways + 1).Select(index =>
        {
            var banks = Banks();
            banks.Shader.Vertex.ExportAddress = 0x1000 + (ulong)index * 0x100;
            return banks;
        }).ToArray();
        foreach (var banks in keys[..^1])
        {
            Assert.True(Fill(memo, banks));
            memo.Store();
        }

        Assert.True(Fill(memo, keys[0]));
        Assert.NotNull(memo.Find());
        Assert.True(Fill(memo, keys[^1]));
        memo.Store();
        Assert.Equal(GraphicsResolveMemo.Ways, memo.Count);
        Assert.True(Fill(memo, keys[1]));
        Assert.Null(memo.Find());
        foreach (var banks in keys.Where((_, index) => index != 1))
        {
            Assert.True(Fill(memo, banks));
            Assert.NotNull(memo.Find());
        }
    }
}
