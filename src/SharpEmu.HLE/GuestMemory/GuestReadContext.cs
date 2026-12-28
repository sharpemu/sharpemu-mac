// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.HLE.GuestMemory;

/// <summary>
/// Who on this thread reads guest memory now, for the report of a read that fails (the split GPU process's
/// RemoteGuestAddressSpace): the reader kind, the shader whose resources are being read, and the work being resolved
/// (the packet the command-stream thread walked last, or the prefetch job a resolver thread resolves). Every field is
/// thread-static and set by the code that knows it, so a read costs nothing extra; only a failed read formats them.
/// </summary>
public static class GuestReadContext
{
    [ThreadStatic] private static string? t_reader;
    [ThreadStatic] private static bool t_nullBase;
    [ThreadStatic] private static bool t_lineFill;
    [ThreadStatic] private static bool t_released;
    [ThreadStatic] private static ulong t_shaderHash;
    [ThreadStatic] private static string? t_shaderStage;
    [ThreadStatic] private static string? t_keptStage;
    // Queue + 1 and job + 1: zero is "none".
    [ThreadStatic] private static int t_queue;
    [ThreadStatic] private static ulong t_submission;
    [ThreadStatic] private static ulong t_packet;
    [ThreadStatic] private static IGuestReadPacketSource? t_packetSource;
    [ThreadStatic] private static long t_job;
    // The last line fill on this thread that found no memory, for the word read that follows it (one report for both).
    [ThreadStatic] private static ulong t_lineMissAddress;
    [ThreadStatic] private static ulong t_lineMissSize;

    /// <summary>The reader kind set on this thread (null: none set).</summary>
    public static string? Reader => t_reader;

    /// <summary>
    /// True while the read in progress goes through a null base (a resource pointer of zero): every resource read is
    /// evaluated up front, including reads the shader skips at run time when the pointer is null, and such a read's
    /// value is zero whether or not memory answers (RuntimeValueEvaluator.ReadRawWord). Its miss is not a failed read.
    /// </summary>
    public static bool NullBase => t_nullBase;

    /// <summary>True while the read in progress fills a word line around the word asked for (it may cover more).</summary>
    public static bool LineFill => t_lineFill;

    /// <summary>
    /// True while the read in progress is of pages seen mapped just before, which the guest may release meanwhile: the
    /// reader looks at them again. Its miss is not a failed read.
    /// </summary>
    public static bool Released => t_released;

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

    /// <summary>Names the reader for the reads inside the scope; the previous reader comes back at its end.</summary>
    public static Scope EnterReader(string reader)
    {
        var scope = new Scope(Field.Reader, t_reader, false);
        t_reader = reader;
        return scope;
    }

    /// <summary>Names the shader whose resources the reads inside the scope serve; the previous one comes back at its end.</summary>
    public static Scope EnterShader(ulong hash, string? stage)
    {
        var scope = new Scope(Field.Shader, t_shaderStage, false, t_shaderHash);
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
        var scope = new Scope(Field.KeptStage, t_keptStage, false);
        t_keptStage = stage;
        return scope;
    }

    public static Scope EnterNullBase()
    {
        var scope = new Scope(Field.NullBase, null, t_nullBase);
        t_nullBase = true;
        return scope;
    }

    public static Scope EnterLineFill()
    {
        var scope = new Scope(Field.LineFill, null, t_lineFill);
        t_lineFill = true;
        return scope;
    }

    public static Scope EnterReleased()
    {
        var scope = new Scope(Field.Released, null, t_released);
        t_released = true;
        return scope;
    }

    /// <summary>The packet the command-stream thread walks now, as explicit values.</summary>
    public static void SetPacket(int queue, ulong submission, ulong packet)
    {
        t_packetSource = null;
        t_queue = queue + 1;
        t_submission = submission;
        t_packet = packet;
    }

    /// <summary>
    /// The walker whose current packet this thread's reads serve. Set once per walk, not per packet: the walker
    /// already keeps its packet address, and only a failed read asks for it.
    /// </summary>
    public static void SetPacketSource(IGuestReadPacketSource? source) => t_packetSource = source;

    /// <summary>The prefetch job this thread resolves now, or -1 for none.</summary>
    public static void SetJob(long job) => t_job = job + 1;

    /// <summary>A line fill found no memory (called by the address space that refused it).</summary>
    public static void NoteLineMiss(ulong address, ulong size)
    {
        t_lineMissAddress = address;
        t_lineMissSize = size;
    }

    /// <summary>
    /// The line fill miss this thread noted last, when it covers [address, address + size): taken, so it pairs with one
    /// word read only.
    /// </summary>
    public static bool TakeLineMiss(ulong address, ulong size, out ulong lineAddress, out ulong lineSize)
    {
        lineAddress = t_lineMissAddress;
        lineSize = t_lineMissSize;
        if (lineSize == 0 || address < lineAddress || address - lineAddress > lineSize || size > lineSize - (address - lineAddress))
        {
            return false;
        }

        t_lineMissAddress = 0;
        t_lineMissSize = 0;
        return true;
    }

    /// <summary>The context as report fields: reader, shader, stage, then queue/submit/packet or job, whichever is set.</summary>
    public static string Describe()
    {
        // A read made while a shader's resources are materialized needs no name of its own on the hot path.
        var text = $"reader={t_reader ?? (t_shaderHash != 0 ? "resource-read" : "unnamed")}";
        if (t_shaderHash != 0)
        {
            text += $" shader=0x{t_shaderHash:X16}";
        }

        if (t_shaderStage is { } stage)
        {
            text += $" stage={stage}";
        }

        if (t_job != 0)
        {
            text += $" prefetch_job={t_job - 1}";
        }
        else if (t_packetSource is { } source)
        {
            source.CurrentPacket(out var queue, out var submission, out var packet);
            text += $" queue={queue} submit={submission} packet=0x{packet:X16}";
        }
        else if (t_queue != 0)
        {
            text += $" queue={t_queue - 1} submit={t_submission} packet=0x{t_packet:X16}";
        }

        return text;
    }

    /// <summary>Test seam: every field of this thread back to none.</summary>
    public static void Reset()
    {
        t_reader = null;
        t_nullBase = t_lineFill = t_released = false;
        t_shaderHash = 0;
        t_shaderStage = null;
        t_keptStage = null;
        t_queue = 0;
        t_submission = t_packet = 0;
        t_packetSource = null;
        t_job = 0;
        t_lineMissAddress = t_lineMissSize = 0;
    }

    internal enum Field : byte
    {
        None,
        Reader,
        NullBase,
        LineFill,
        Released,
        Shader,
        KeptStage,
    }

    /// <summary>Restores the field it set when disposed; the default scope restores nothing.</summary>
    public readonly ref struct Scope
    {
        private readonly Field _field;
        private readonly string? _reader;
        private readonly bool _flag;
        private readonly ulong _hash;

        internal Scope(Field field, string? reader, bool flag, ulong hash = 0)
        {
            _field = field;
            _reader = reader;
            _flag = flag;
            _hash = hash;
        }

        public void Dispose()
        {
            switch (_field)
            {
                case Field.Reader:
                    t_reader = _reader;
                    break;
                case Field.NullBase:
                    t_nullBase = _flag;
                    break;
                case Field.LineFill:
                    t_lineFill = _flag;
                    break;
                case Field.Released:
                    t_released = _flag;
                    break;
                case Field.Shader:
                    t_shaderHash = _hash;
                    t_shaderStage = _reader;
                    break;
                case Field.KeptStage:
                    t_keptStage = _reader;
                    break;
            }
        }
    }
}

/// <summary>A command-stream walker that can say which packet it walks now (GuestReadContext.SetPacketSource).</summary>
public interface IGuestReadPacketSource
{
    void CurrentPacket(out int queue, out ulong submission, out ulong packet);
}
