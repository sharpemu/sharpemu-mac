// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Tests.Resources;

public sealed class GeneratedMethodMemoryTests
{
    // An update of the runtime that renames these fields shows here, not as memory that stays.
    [Fact]
    public void ThisRuntimeHasTheFields() => Assert.True(GeneratedMethodMemory.Supported);

    [Fact]
    public void AReleasedMethodRunsThrowsThroughItsHandlersAndCallsItself()
    {
        var (function, generator) = Build();
        for (var round = 0; round < 3; round++)
        {
            GC.Collect();
            GC.WaitForPendingFinalizers();
        }

        Assert.False(generator.IsAlive);
        var cleanups = new int[1];
        Assert.Equal(15, function(5, cleanups));
        Assert.Equal(6, cleanups[0]);

        var thrown = Assert.Throws<DivideByZeroException>(() => function(-1, cleanups));
        Assert.Contains("Srt_test", thrown.ToString());
        Assert.Equal(7, cleanups[0]);
    }

    [Fact]
    public void AnExpressionsMethodIsReleasedAndStillRuns()
    {
        var value = System.Linq.Expressions.Expression.Parameter(typeof(int));
        var function = GeneratedMethodMemory.CompileAndRelease(System.Linq.Expressions.Expression.Lambda<Func<int, string>>(
            System.Linq.Expressions.Expression.Call(value, nameof(int.ToString), null,
                System.Linq.Expressions.Expression.Constant(System.Globalization.CultureInfo.InvariantCulture)), value).Compile());

        // The method of the delegate is the one whose generator is gone: another update of the runtime to notice here.
        var method = Assert.IsAssignableFrom<DynamicMethod>(function.Method);
        var generator = typeof(DynamicMethod).GetField("_ilGenerator", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        Assert.Null(generator!.GetValue(method));
        GC.Collect();
        Assert.Equal("42", function(42));
    }

    private delegate int Sum(int count, int[] cleanups);

    // int Sum(count, cleanups) { try { count < 0: 1 / 0; count == 0: 0; else count + Sum(count - 1) } finally { cleanups[0]++ } }
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static (Sum Function, WeakReference Generator) Build()
    {
        var method = new DynamicMethod("Srt_test", typeof(int), [typeof(int), typeof(int[])], typeof(GeneratedMethodMemory).Module, true);
        var il = method.GetILGenerator();
        var result = il.DeclareLocal(typeof(int));
        var positive = il.DefineLabel();
        var more = il.DefineLabel();
        var exit = il.DefineLabel();
        il.BeginExceptionBlock();
        il.Emit(OpCodes.Ldarg_0);
        il.Emit(OpCodes.Ldc_I4_0);
        il.Emit(OpCodes.Bge, positive);
        il.Emit(OpCodes.Ldc_I4_1);
        il.Emit(OpCodes.Ldc_I4_0);
        il.Emit(OpCodes.Div);
        il.Emit(OpCodes.Stloc, result);
        il.MarkLabel(positive);
        il.Emit(OpCodes.Ldarg_0);
        il.Emit(OpCodes.Brtrue, more);
        il.Emit(OpCodes.Leave, exit);
        il.MarkLabel(more);
        il.Emit(OpCodes.Ldarg_0);
        il.Emit(OpCodes.Ldarg_0);
        il.Emit(OpCodes.Ldc_I4_1);
        il.Emit(OpCodes.Sub);
        il.Emit(OpCodes.Ldarg_1);
        il.Emit(OpCodes.Call, method);
        il.Emit(OpCodes.Add);
        il.Emit(OpCodes.Stloc, result);
        il.Emit(OpCodes.Leave, exit);
        il.BeginFinallyBlock();
        il.Emit(OpCodes.Ldarg_1);
        il.Emit(OpCodes.Ldc_I4_0);
        il.Emit(OpCodes.Ldelema, typeof(int));
        il.Emit(OpCodes.Dup);
        il.Emit(OpCodes.Ldind_I4);
        il.Emit(OpCodes.Ldc_I4_1);
        il.Emit(OpCodes.Add);
        il.Emit(OpCodes.Stind_I4);
        il.EndExceptionBlock();
        il.MarkLabel(exit);
        il.Emit(OpCodes.Ldloc, result);
        il.Emit(OpCodes.Ret);
        var function = method.CreateDelegate<Sum>();
        RuntimeHelpers.PrepareDelegate(function);
        GeneratedMethodMemory.Release(method);
        return (function, new WeakReference(il));
    }
}
