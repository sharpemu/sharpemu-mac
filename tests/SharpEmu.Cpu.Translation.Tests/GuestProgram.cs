// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.InteropServices;

namespace SharpEmu.Cpu.Translation.Tests;

/// <summary>Registers, flags and memory before or after a guest program.</summary>
internal sealed class Machine
{
    public const int DataSize = 4096;
    public ulong[] Gpr { get; init; } = new ulong[16];
    public uint Flags { get; set; }
    public byte[] Data { get; init; } = new byte[DataSize];

    /// <summary>ymm0-ymm15, 32 bytes each.</summary>
    public byte[] Ymm { get; init; } = new byte[512];
    public uint Mxcsr { get; set; } = 0x1F80;
}

/// <summary>The fixed guest addresses the tests and x86-oracle.c share, mapped once per test process.</summary>
internal static unsafe partial class GuestMemory
{
    public const ulong Code = 0x2000_0000_0000;
    public const ulong Data = 0x2000_0010_0000;
    public const int CodeSize = 65536;

    /// <summary>Tests that run guest code share the two mappings, so they take turns.</summary>
    public static readonly Lock Gate = new();

    static GuestMemory()
    {
        Map(Code, CodeSize);
        Map(Data, 16384);
    }

    public static Span<byte> CodeBytes => new((void*)Code, CodeSize);

    public static Span<byte> DataBytes => new((void*)Data, Machine.DataSize);

    public static int Read(ulong address, Span<byte> destination)
    {
        if (address is < Code or >= Code + CodeSize)
        {
            return 0;
        }

        var length = (int)Math.Min((ulong)destination.Length, Code + CodeSize - address);
        new ReadOnlySpan<byte>((void*)address, length).CopyTo(destination);
        return length;
    }

    private static void Map(ulong address, nuint size)
    {
        // A hint, not MAP_FIXED: anything already there must fail the test instead of being replaced.
        var actual = mmap((void*)address, size, 3, 0x1002, -1, 0);
        if (actual != (void*)address)
        {
            throw new InvalidOperationException($"Guest address 0x{address:X} is taken in this process.");
        }
    }

    [LibraryImport("libSystem.B.dylib", SetLastError = true)]
    private static partial void* mmap(void* address, nuint length, int protection, int flags, int descriptor, long offset);
}

/// <summary>A runner with translations of its own.</summary>
internal sealed unsafe class SoleRunner(GuestCode code) : IDisposable
{
    private readonly GuestRunner _runner = new(code);

    public GuestCode Code => _runner.Code;

    public GuestState* State => _runner.State;

    public Func<ulong, bool, bool>? FaultResolver
    {
        get => _runner.FaultResolver;
        set => _runner.FaultResolver = value;
    }

    public void LimitSpinning(TimeSpan limit, TimeSpan gap) => _runner.LimitSpinning(limit, gap);

    public void BeginThread() => _runner.BeginThread();

    public GuestExit Run() => _runner.Run();

    public bool TryCapture(out GuestState copy, TimeSpan patience, out int managedThreadId) =>
        _runner.TryCapture(out copy, patience, out managedThreadId);

    public bool TryWrite(ulong address, ReadOnlySpan<byte> bytes) => _runner.TryWrite(address, bytes);

    public bool TryRead(ulong address, Span<byte> bytes) => _runner.TryRead(address, bytes);

    public void Dispose()
    {
        _runner.Dispose();
        Code.Dispose();
    }
}

/// <summary>Guest code that ends in "jmp [rip]" to <see cref="Stop"/>.</summary>
internal static unsafe class GuestProgram
{
    public const ulong Stop = 0x1234_5678_9000;

    /// <summary>A second address that ends a run, for tests with a function of the host.</summary>
    public const ulong Import = Stop + 16;

    public static readonly GuestRange Stops = new(Stop, Import + 1);

    /// <summary>
    /// Whether programs run in the CPU's alternate floating-point mode, which M1 to M3 do not have.
    /// SHARPEMU_TEST_ALTERNATE_FLOAT=0 runs the tests as those run them.
    /// </summary>
    public static readonly bool AlternateFloat =
        Environment.GetEnvironmentVariable("SHARPEMU_TEST_ALTERNATE_FLOAT") != "0" && CpuHasAlternateFloat();

    public static SoleRunner Runner(MemoryOrdering ordering, bool alternateFloat = true) =>
        new(new GuestCode(GuestMemory.Read, ordering, Stops, default, 8 << 20, alternateFloat && AlternateFloat));

    private static bool CpuHasAlternateFloat()
    {
        if (RuntimeInformation.ProcessArchitecture != Architecture.Arm64)
        {
            return false;
        }

        using var code = new GuestCode(GuestMemory.Read, MemoryOrdering.Hardware, Stops, default, 8 << 20, true);
        return code.AlternateFloat;
    }

    public static byte[] WithExit(ReadOnlySpan<byte> body)
    {
        var code = new byte[body.Length + 14];
        body.CopyTo(code);
        code[body.Length] = 0xFF;
        code[body.Length + 1] = 0x25;
        BitConverter.TryWriteBytes(code.AsSpan(body.Length + 6), Stop);
        return code;
    }

    /// <summary>Runs one program through a fresh translation. The caller holds <see cref="GuestMemory.Gate"/>.</summary>
    public static (Machine After, GuestExit Exit) Translate(byte[] code, Machine before, MemoryOrdering ordering,
        bool alternateFloat = true)
    {
        code.CopyTo(GuestMemory.CodeBytes);
        using var runner = Runner(ordering, alternateFloat);
        return Run(runner, before);
    }

    /// <summary>Runs the program at <see cref="GuestMemory.Code"/>, whose translation the runner may already have.</summary>
    public static (Machine After, GuestExit Exit) Run(SoleRunner runner, Machine before)
    {
        before.Data.CopyTo(GuestMemory.DataBytes);
        for (var i = 0; i < 16; i++)
        {
            runner.State->Gpr[i] = before.Gpr[i];
        }

        for (var i = 0; i < 16; i++)
        {
            for (var n = 0; n < 2; n++)
            {
                runner.State->Lower[(i * 2) + n] = BitConverter.ToUInt64(before.Ymm, (i * 32) + (n * 8));
                runner.State->Upper[(i * 2) + n] = BitConverter.ToUInt64(before.Ymm, (i * 32) + 16 + (n * 8));
            }
        }

        runner.State->Mxcsr = before.Mxcsr;
        runner.State->Flags = before.Flags;
        runner.State->Rip = GuestMemory.Code;
        var exit = runner.Run();
        var after = new Machine { Flags = runner.State->Flags, Data = GuestMemory.DataBytes.ToArray(), Mxcsr = runner.State->Mxcsr };
        for (var i = 0; i < 16; i++)
        {
            after.Gpr[i] = runner.State->Gpr[i];
            for (var n = 0; n < 2; n++)
            {
                BitConverter.TryWriteBytes(after.Ymm.AsSpan((i * 32) + (n * 8)), runner.State->Lower[(i * 2) + n]);
                BitConverter.TryWriteBytes(after.Ymm.AsSpan((i * 32) + 16 + (n * 8)), runner.State->Upper[(i * 2) + n]);
            }
        }

        return (after, exit);
    }
}

/// <summary>Runs programs on Rosetta's x86-64 implementation, the reference for the translator.</summary>
internal static class RosettaOracle
{
    /// <summary>Set to 1 where a test that cannot run must fail instead of skip, as on CI.</summary>
    private const string RequireVariable = "SHARPEMU_TEST_REQUIRE_ORACLE";

    private static readonly Lazy<(string? Path, string? Reason)> Binary = new(Build);

    public static bool IsRequired => Environment.GetEnvironmentVariable(RequireVariable) == "1";

    public static string? SkipReason => IsRequired ? null : Binary.Value.Reason;

    /// <summary>
    /// What Rosetta makes of each program. It does not always run one the same way: on CI machines an xchg that crosses
    /// sixteen bytes, and once a plain stosw, came back with PF and AF changed. So two processes run every program, and a
    /// third one settles those on which they differ. It runs only those, so an answer must not depend on the programs
    /// before it. A mistake of the translator still shows: no run agrees with it.
    /// </summary>
    public static List<Machine> Run(IReadOnlyList<(byte[] Code, Machine Before)> cases)
    {
        var results = new List<Machine>(cases.Count);
        var disputed = new List<(int Case, Machine Other)>();
        using (var one = new Conversation(cases))
        using (var other = new Conversation(cases))
        {
            for (var n = 0; n < cases.Count; n++)
            {
                results.Add(one.Next());
                var second = other.Next();
                if (!Same(results[n], second))
                {
                    disputed.Add((n, second));
                }
            }
        }

        if (disputed.Count != 0)
        {
            using var third = new Conversation([.. disputed.Select(d => cases[d.Case])]);
            foreach (var (n, second) in disputed)
            {
                results[n] = Majority(results[n], second, third.Next()) ??
                    throw new InvalidOperationException($"Rosetta gave three different answers for case {n}: {Convert.ToHexString(cases[n].Code)}");
            }
        }

        return results;
    }

    /// <summary>What two of the three answers agree on, or null.</summary>
    internal static Machine? Majority(Machine first, Machine second, Machine third) =>
        Same(first, second) || Same(first, third) ? first : Same(second, third) ? second : null;

    /// <summary>One process of x86-oracle.c that runs the programs in order.</summary>
    private sealed class Conversation : IDisposable
    {
        private readonly IReadOnlyList<(byte[] Code, Machine Before)> _cases;
        private readonly Process _process;
        private readonly Task _writer;
        private readonly BufferedStream _output;
        private readonly byte[] _word = new byte[8];
        private int _next;

        public Conversation(IReadOnlyList<(byte[] Code, Machine Before)> cases)
        {
            _cases = cases;
            _process = Process.Start(new ProcessStartInfo(Binary.Value.Path ?? throw new InvalidOperationException(Binary.Value.Reason))
            {
                RedirectStandardInput = true,
                RedirectStandardOutput = true,
            })!;
            _output = new BufferedStream(_process.StandardOutput.BaseStream, 1 << 20);
            _writer = Task.Run(Write);
        }

        public Machine Next()
        {
            var after = new Machine();
            try
            {
                _output.ReadExactly(MemoryMarshal.AsBytes(after.Gpr.AsSpan()));
                _output.ReadExactly(_word);
                after.Flags = BitConverter.ToUInt32(_word) & 0x8D5;
                _output.ReadExactly(after.Ymm);
                _output.ReadExactly(_word);
                after.Mxcsr = BitConverter.ToUInt32(_word);
                _output.ReadExactly(after.Data);
            }
            catch (EndOfStreamException)
            {
                _process.WaitForExit();
                throw new InvalidOperationException(
                    $"The oracle died in case {_next} (exit {_process.ExitCode}): {Convert.ToHexString(_cases[_next].Code)}");
            }

            // The process ends when its input does, which is after the last program.
            if (++_next == _cases.Count)
            {
                _writer.GetAwaiter().GetResult();
                _process.WaitForExit();
            }

            return after;
        }

        /// <summary>A conversation that was given up leaves a process that still waits for programs or for a reader.</summary>
        public void Dispose()
        {
            if (!_process.HasExited)
            {
                _process.Kill();
                _process.WaitForExit();
            }

            try
            {
                _writer.GetAwaiter().GetResult();
            }
            catch (IOException) when (_next < _cases.Count)
            {
                // The write that the end of the process cut off. Next has reported why it ended.
            }

            _process.Dispose();
        }

        private void Write()
        {
            using var input = new BufferedStream(_process.StandardInput.BaseStream, 1 << 20);
            foreach (var (code, before) in _cases)
            {
                input.Write(BitConverter.GetBytes(code.Length));
                input.Write(code);
                input.Write(MemoryMarshal.AsBytes<ulong>(before.Gpr));
                input.Write(BitConverter.GetBytes((ulong)before.Flags | 0x202));
                input.Write(before.Ymm);
                input.Write(BitConverter.GetBytes((ulong)before.Mxcsr));
                input.Write(before.Data);
            }
        }
    }

    internal static bool Same(Machine one, Machine other) =>
        one.Flags == other.Flags && one.Mxcsr == other.Mxcsr && one.Gpr.AsSpan().SequenceEqual(other.Gpr) &&
        one.Ymm.AsSpan().SequenceEqual(other.Ymm) && one.Data.AsSpan().SequenceEqual(other.Data);

    private static (string? Path, string? Reason) Build()
    {
        if (!OperatingSystem.IsMacOS() || RuntimeInformation.ProcessArchitecture != Architecture.Arm64)
        {
            return (null, "Needs a native arm64 macOS process.");
        }

        var source = Path.Combine(AppContext.BaseDirectory, "x86-oracle.c");
        var binary = Path.Combine(AppContext.BaseDirectory, "x86-oracle");
        // Under its own name first: another test process may be compiling it, or running it, at the same moment.
        var fresh = $"{binary}-{Environment.ProcessId}";
        var compile = Start("/usr/bin/clang", "-arch", "x86_64", "-O1", "-o", fresh, source);
        if (compile != 0)
        {
            return (null, $"clang -arch x86_64 failed with {compile}.");
        }

        File.Move(fresh, binary, overwrite: true);

        var translated = Start("/usr/bin/arch", "-x86_64", "/usr/bin/true");
        return translated == 0 ? (binary, null) : (null, "Rosetta is not installed.");
    }

    private static int Start(string file, params string[] arguments)
    {
        try
        {
            using var process = Process.Start(file, arguments);
            process.WaitForExit();
            return process.ExitCode;
        }
        catch (System.ComponentModel.Win32Exception)
        {
            return -1;
        }
    }
}

/// <summary>A test that compares with Rosetta.</summary>
[AttributeUsage(AttributeTargets.Method)]
internal sealed class OracleFactAttribute : Xunit.FactAttribute
{
    public OracleFactAttribute() => Skip = RosettaOracle.SkipReason;
}

/// <summary>A test that runs translated code.</summary>
[AttributeUsage(AttributeTargets.Method)]
internal sealed class NativeFactAttribute : Xunit.FactAttribute
{
    public NativeFactAttribute()
    {
        Skip = Reason;
    }

    public static string? Reason => !RosettaOracle.IsRequired &&
        (!OperatingSystem.IsMacOS() || RuntimeInformation.ProcessArchitecture != Architecture.Arm64)
        ? "Needs a native arm64 macOS process."
        : null;
}

/// <summary>The same with several inputs.</summary>
[AttributeUsage(AttributeTargets.Method)]
internal sealed class NativeTheoryAttribute : Xunit.TheoryAttribute
{
    public NativeTheoryAttribute() => Skip = NativeFactAttribute.Reason;
}
