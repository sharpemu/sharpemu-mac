// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.HLE.GuestMemory;

/// <summary>
/// Whose resources this thread reads from guest memory now: the shader and stage being resolved, or the stage whose kept
/// resources are compared. Every field is thread-static and set by the code that knows it, so a read costs nothing extra.
/// </summary>
public static class GuestReadContext
{
    [ThreadStatic] private static ulong t_shaderHash;
    [ThreadStatic] private static string? t_shaderStage;
    [ThreadStatic] private static string? t_keptStage;
    [ThreadStatic] private static bool t_lineFill;

    /// <summary>True while the read in progress fills a word line around the word asked for (it may cover more).</summary>
    public static bool LineFill => t_lineFill;

    public static ulong ShaderHash
    {
        get => t_shaderHash;
        set => t_shaderHash = value;
    }

    public static string? ShaderStage
    {
        get => t_shaderStage;
        set => t_shaderStage = value;
    }

    /// <summary>Names the shader whose resources the reads inside the scope serve; the previous one comes back at its end.</summary>
    public static Scope EnterShader(ulong hash, string? stage)
    {
        var scope = new Scope(Field.Shader, t_shaderStage, t_shaderHash);
        t_shaderHash = hash;
        t_shaderStage = stage;
        return scope;
    }

    /// <summary>
    /// The stage whose resources, kept from an earlier draw or dispatch, are being compared with memory (null: none). The
    /// words are those a resolution of it reads. ShaderHash stays zero: what goes by it is meant for a resolution.
    /// </summary>
    public static string? KeptStage => t_keptStage;

    /// <summary>The reads inside the scope compare the stage's kept resources; the previous stage comes back at its end.</summary>
    public static Scope EnterKeptStage(string stage)
    {
        var scope = new Scope(Field.KeptStage, t_keptStage);
        t_keptStage = stage;
        return scope;
    }

    /// <summary>The reads inside the scope fill a word line.</summary>
    public static Scope EnterLineFill()
    {
        var scope = new Scope(Field.LineFill, null, t_lineFill ? 1ul : 0);
        t_lineFill = true;
        return scope;
    }

    internal enum Field : byte
    {
        None,
        Shader,
        KeptStage,
        LineFill,
    }

    /// <summary>Restores the field it set when disposed; the default scope restores nothing.</summary>
    public readonly ref struct Scope
    {
        private readonly Field _field;
        private readonly string? _stage;
        private readonly ulong _hash;

        internal Scope(Field field, string? stage, ulong hash = 0)
        {
            _field = field;
            _stage = stage;
            _hash = hash;
        }

        public void Dispose()
        {
            switch (_field)
            {
                case Field.Shader:
                    t_shaderHash = _hash;
                    t_shaderStage = _stage;
                    break;
                case Field.KeptStage:
                    t_keptStage = _stage;
                    break;
                case Field.LineFill:
                    t_lineFill = _hash != 0;
                    break;
            }
        }
    }
}
