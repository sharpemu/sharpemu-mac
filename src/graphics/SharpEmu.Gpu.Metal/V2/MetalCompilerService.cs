// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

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
/// innocent ones then succeed, and the one to blame fails by itself. Compiles hold <see cref="Together"/> around the
/// Metal call and nothing else: no lock may be taken inside either scope, because a thread that waits for one may hold it.
/// </summary>
internal static class MetalCompilerService
{
    // Pauses before the attempts made alone. The second is for a service killed under memory pressure.
    private static readonly int[] AloneDelaysMs = [250, 3000];

    private static readonly ReaderWriterLockSlim Gate = new(LockRecursionPolicy.NoRecursion);

    internal readonly ref struct Scope(bool alone)
    {
        public void Dispose()
        {
            if (alone)
            {
                Gate.ExitWriteLock();
            }
            else
            {
                Gate.ExitReadLock();
            }
        }
    }

    /// <summary>Held around one Metal compile call, beside any number of others.</summary>
    internal static Scope Together()
    {
        Gate.EnterReadLock();
        return new Scope(alone: false);
    }

    /// <summary>Held around one Metal compile call with no other under way.</summary>
    internal static Scope Alone()
    {
        Gate.EnterWriteLock();
        return new Scope(alone: true);
    }

    /// <summary>One Metal compile: the object it made, or 0 with the NSError.</summary>
    internal delegate nint Compile(ref nint error);

    /// <summary>
    /// Runs <paramref name="compile"/> beside the others, and again alone while the compiler service keeps going away.
    /// 0 with <paramref name="error"/> when it failed, for that reason or another.
    /// </summary>
    internal static nint Run(Compile compile, string what, ref nint error) =>
        Run(compile, what, static error => MetalNative.DescribeError(error), AloneDelaysMs, ref error);

    /// <summary>As above, with how an error is described and the pauses given.</summary>
    internal static nint Run(Compile compile, string what, Func<nint, string> describe, ReadOnlySpan<int> aloneDelaysMs, ref nint error)
    {
        nint made;
        using (Together())
        {
            made = compile(ref error);
        }

        for (var attempt = 0; made == 0 && error != 0 && IsFailure(describe(error)); attempt++)
        {
            if (attempt == aloneDelaysMs.Length)
            {
                Console.Error.WriteLine($"[METAL-V2][WARN] The Metal compiler service keeps going away while it builds {what} with nothing beside it.");
                break;
            }

            Console.Error.WriteLine(
                $"[METAL-V2][WARN] The Metal compiler service went away while building {what}; trying again alone in " +
                $"{aloneDelaysMs[attempt]} ms (attempt {attempt + 2} of {aloneDelaysMs.Length + 1}).");
            Thread.Sleep(aloneDelaysMs[attempt]);
            error = 0;
            using (Alone())
            {
                made = compile(ref error);
            }

            if (made != 0)
            {
                Console.Error.WriteLine($"[METAL-V2][INFO] {what} built alone, after the compiler service came back.");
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
