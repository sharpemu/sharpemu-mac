// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using System.Reflection.Emit;

namespace SharpEmu.ShaderCompiler.Resources;

/// <summary>
/// Lets go of what the runtime keeps of a <see cref="DynamicMethod"/> after it is compiled: the IL generator with its
/// buffers, the token list and the IL. Nothing reads them once the machine code exists, yet they stay as long as the method
/// does; in a title with 15,500 of these methods they were 360 MB of the heap. The runtime has no call for it, so this
/// clears its private fields; <see cref="Supported"/> says whether this runtime has the ones known here, and a test
/// requires it.
/// </summary>
internal static class GeneratedMethodMemory
{
    private const BindingFlags Fields = BindingFlags.Instance | BindingFlags.NonPublic;

    private static readonly FieldInfo? Generator = Field(typeof(DynamicMethod), "_ilGenerator");
    private static readonly FieldInfo? Resolver = Field(typeof(DynamicMethod), "_resolver");
    private static readonly FieldInfo? Scope = Field(Resolver?.FieldType, "m_scope");
    private static readonly FieldInfo? Code = Field(Resolver?.FieldType, "m_code");

    internal static bool Supported => Generator is not null && Resolver is not null && Scope is not null && Code is not null;

    /// <summary>Call it only after the method was compiled (<c>RuntimeHelpers.PrepareDelegate</c>).</summary>
    public static void Release(DynamicMethod method)
    {
        // The resolver itself stays: its finalizer frees the machine code.
        if (!Supported || Resolver!.GetValue(method) is not { } resolver)
        {
            return;
        }

        Generator!.SetValue(method, null);
        Scope!.SetValue(resolver, null);
        Code!.SetValue(resolver, null);
    }

    /// <summary>Compiles what <c>Expression.Compile</c> made, which would otherwise wait for the first call, and releases it.</summary>
    public static T CompileAndRelease<T>(T function)
        where T : Delegate
    {
        System.Runtime.CompilerServices.RuntimeHelpers.PrepareDelegate(function);
        if (function.Method is DynamicMethod method)
        {
            Release(method);
        }

        return function;
    }

    private static FieldInfo? Field(Type? type, string name) => type?.GetField(name, Fields) is { FieldType.IsValueType: false } field ? field : null;
}
