// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>What it says of a shader that the compiler service went away on it (<see cref="MetalCompilerService"/>).</summary>
internal enum MetalCompilerLoss
{
    /// <summary>It did not, or the shader was built after all.</summary>
    None,

    /// <summary>
    /// It did each time, but the shader need not be why: macOS was short of memory, which it kills the service for, or
    /// a compile of the game's ran beside it.
    /// </summary>
    Unexplained,

    /// <summary>It did each time, also with nothing beside it and memory to spare: the shader crashes it.</summary>
    Crashes,
}

/// <summary>
/// macOS turns shader source into a library, and a function into a GPU binary, in a separate process,
/// MTLCompilerService, which runs all of this process's compiles side by side. When it goes away (it crashes on one
/// shader, or is killed under memory pressure), every compile in it fails with XPC_ERROR_CONNECTION_INTERRUPTED,
/// whichever shader was to blame, and Metal starts it again and tries each of them a few more times before it says so.
///
/// One small shader of an open-world title crashes it every time. A guess of the static precompile that nothing waited
/// for took two compute programs the game had asked for with it, attempt after attempt, because all of them were tried
/// again at the same moment, and both became empty kernels for the session although each compiles on its own.
///
/// So a compile that failed this way is tried again alone: with no other compile of a translated program under way. The
/// innocent ones then succeed, and the one to blame fails by itself. The gate is held around the
/// Metal call and nothing else: no lock may be taken inside it, because a thread that waits for the gate may hold that lock.
///
/// A compile nothing waits for (<see cref="Background"/>: the prewarm, guesses, the archive's writer) stands behind the
/// others in this. One archived pipeline that crashes the service took seven compiles down in a loading screen, among them
/// a compute pipeline the GPU worker waited for: the seven were made again one after another, 4 MB guesses first, and the
/// game stood still for 51 seconds.
/// </summary>
internal static class MetalCompilerService
{
    // Pauses before the attempts made alone. The second is for a service killed under memory pressure.
    private static readonly int[] AloneDelaysMs = [250, 3000];

    // Attempts of a background compile that do not count, because a compile of the game's ran beside them.
    private const int MaxDisturbedAttempts = 3;

    internal static readonly MetalCompileGate Gate = new();

    [ThreadStatic]
    private static int t_background;

    [ThreadStatic]
    private static Func<bool>? t_heldBack;

    /// <summary>Whether this thread's compiles are ones nothing waits for.</summary>
    internal static bool InBackground => t_background != 0;

    internal readonly ref struct BackgroundScope(Func<bool>? outer)
    {
        private readonly Func<bool>? _outer = outer;

        public void Dispose()
        {
            t_background--;
            t_heldBack = _outer;
        }
    }

    /// <summary>
    /// The compiles this thread makes until the scope ends are ones nothing waits for. The game may wait for one all the same
    /// (<see cref="MetalAwaitedCompile"/>): <paramref name="heldBack"/> is then asked, outside the gate, each time one has to
    /// stand behind the game's, and its true gives the compile up.
    /// </summary>
    internal static BackgroundScope Background(Func<bool>? heldBack = null)
    {
        var scope = new BackgroundScope(t_heldBack);
        t_background++;
        t_heldBack = heldBack;
        return scope;
    }

    /// <summary>One Metal compile: the object it made, or 0 with the NSError.</summary>
    internal delegate nint Compile(ref nint error);

    /// <summary>
    /// Runs <paramref name="compile"/> beside the others, and again alone while the compiler service keeps going away.
    /// 0 with <paramref name="error"/> when it failed, for that reason or another; 0 also when a background compile was given
    /// up to the game (<see cref="Background"/>).
    /// </summary>
    internal static nint Run(Compile compile, string what, ref nint error) => Run(compile, what, ref error, out _);

    /// <summary>As above, with what a service that went away each time says of the shader.</summary>
    internal static nint Run(Compile compile, string what, ref nint error, out MetalCompilerLoss loss)
    {
        var made = Run(Gate, compile, what, static error => MetalNative.DescribeError(error), AloneDelaysMs, MemoryNow, ref error, out loss);
        t_lastLoss = loss;
        return made;
    }

    [ThreadStatic]
    private static MetalCompilerLoss t_lastLoss;

    /// <summary>What this thread's last compile said of its shader, for a caller some calls above it.</summary>
    internal static MetalCompilerLoss LastLoss => t_lastLoss;

    // The level, and how often it has changed: a shortage may come and go within one compile.
    private static (MetalMemoryPressure Level, long Changes) MemoryNow() =>
        (MetalHostMemory.ReadPressureLevel(), MetalHostMemory.PressureEvents);

    /// <summary>
    /// As above, with the gate, how an error is described, the pauses, and the memory pressure and the number of its changes
    /// so far given.
    /// </summary>
    internal static nint Run(
        MetalCompileGate gate, Compile compile, string what, Func<nint, string> describe, ReadOnlySpan<int> aloneDelaysMs,
        Func<(MetalMemoryPressure Level, long Changes)> memory, ref nint error, out MetalCompilerLoss loss)
    {
        loss = MetalCompilerLoss.None;
        var background = InBackground;
        var heldBack = background ? t_heldBack : null;
        nint made;
        if (!gate.TryEnterBeside(background))
        {
            if (heldBack?.Invoke() == true)
            {
                return 0;
            }

            gate.EnterBeside(background);
        }

        try
        {
            made = compile(ref error);
        }
        finally
        {
            gate.Exit(alone: false, background);
        }

        var disturbed = 0;
        var explained = true;
        for (var attempt = 0; made == 0 && error != 0 && IsFailure(describe(error)); attempt++)
        {
            if (attempt == aloneDelaysMs.Length)
            {
                loss = explained ? MetalCompilerLoss.Crashes : MetalCompilerLoss.Unexplained;
                Console.Error.WriteLine(
                    $"[METAL-V2][WARN] The Metal compiler service keeps going away while it builds {what} " +
                    (explained ? "with nothing beside it." : "(macOS was short of memory, or the game compiled beside it)."));
                break;
            }

            if (heldBack?.Invoke() == true)
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][WARN] The Metal compiler service went away while building {what}; the game waits for it and builds it itself.");
                break;
            }

            Console.Error.WriteLine(
                $"[METAL-V2][WARN] The Metal compiler service went away while building {what}; trying again alone in " +
                $"{aloneDelaysMs[attempt]} ms (attempt {attempt + 2} of {aloneDelaysMs.Length + 1}).");
            gate.AskAlone(background);
            Thread.Sleep(aloneDelaysMs[attempt]);
            error = 0;
            var joined = false;
            gate.EnterAlone(background);
            var before = memory();
            try
            {
                made = compile(ref error);
            }
            finally
            {
                joined = gate.Exit(alone: true, background);
            }

            if (made != 0)
            {
                Console.Error.WriteLine($"[METAL-V2][INFO] {what} built alone, after the compiler service came back.");
            }
            else if (joined && disturbed++ < MaxDisturbedAttempts)
            {
                // A compile of the game's started beside this one, and either may be the one to blame.
                attempt--;
            }
            else
            {
                // Neither is the shader's doing for certain (MetalCompilerLoss.Unexplained).
                explained &= !joined && before.Level == MetalMemoryPressure.Normal && memory() == before;
            }
        }

        return made;
    }

    /// <summary>
    /// A library or a pipeline state of the backend's own small shaders, made as <see cref="Run(Compile, string, ref nint)"/>
    /// makes those of translated programs: most of these end the process when they fail, and they are made at first use, so a
    /// service that went away over some other program would take the game with it.
    /// </summary>
    internal static nint Send(nint device, nint selector, nint source, nint options, ref nint error) =>
        Run((ref nint next) => MetalNative.Send(device, selector, source, options, ref next), "a shader of the backend itself", ref error);

    /// <summary>As above, for a pipeline state made from a function or a descriptor.</summary>
    internal static nint Send(nint device, nint selector, nint from, ref nint error) =>
        Run((ref nint next) => MetalNative.Send(device, selector, from, ref next), "a pipeline of the backend itself", ref error);

    /// <summary>Whether a Metal error says the compiler service went away, rather than that the shader is invalid.</summary>
    internal static bool IsFailure(string? description) =>
        description is not null &&
        (description.Contains("XPC_ERROR_CONNECTION_INTERRUPTED", StringComparison.Ordinal) ||
            description.Contains("XPC_ERROR_CONNECTION_INVALID", StringComparison.Ordinal) ||
            description.Contains("interrupted connection", StringComparison.OrdinalIgnoreCase));
}
