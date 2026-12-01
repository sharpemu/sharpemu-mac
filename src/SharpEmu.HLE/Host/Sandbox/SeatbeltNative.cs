// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.HLE.Host.Sandbox;

/// <summary>
/// The macOS sandbox (Seatbelt) calls: <c>sandbox_init_with_parameters</c> applies an SBPL profile to this process,
/// irrevocably and for every thread; <c>sandbox_check</c> tells whether a process runs under one. Both are exported by
/// libsystem_sandbox (re-exported by libSystem) in the arm64 and the x86_64 slice, so they work under Rosetta too.
/// </summary>
public static unsafe class SeatbeltNative
{
    private const string LibSystem = "/usr/lib/libSystem.B.dylib";

    /// <summary>
    /// Applies <paramref name="profile"/> (SBPL source) with its <c>(param "...")</c> values. Throws with the
    /// sandbox's own message when it is refused; there is no unconfined fallback.
    /// </summary>
    public static void Apply(string profile, IReadOnlyList<KeyValuePair<string, string>> parameters)
    {
        ArgumentNullException.ThrowIfNull(profile);
        if (!OperatingSystem.IsMacOS())
        {
            throw new PlatformNotSupportedException("The Seatbelt sandbox exists on macOS only.");
        }

        var strings = new List<nint>(parameters.Count * 2 + 2);
        try
        {
            var profileText = Marshal.StringToCoTaskMemUTF8(profile);
            strings.Add(profileText);
            var list = new nint[parameters.Count * 2 + 1];
            for (var index = 0; index < parameters.Count; index++)
            {
                list[index * 2] = Marshal.StringToCoTaskMemUTF8(parameters[index].Key);
                strings.Add(list[index * 2]);
                list[index * 2 + 1] = Marshal.StringToCoTaskMemUTF8(parameters[index].Value);
                strings.Add(list[index * 2 + 1]);
            }

            byte* error = null;
            int result;
            fixed (nint* parameterList = list)
            {
                result = sandbox_init_with_parameters((byte*)profileText, 0, parameterList, &error);
            }

            if (result != 0)
            {
                var message = error is null ? $"error {result}" : Marshal.PtrToStringUTF8((nint)error) ?? $"error {result}";
                if (error is not null)
                {
                    sandbox_free_error(error);
                }

                throw new InvalidOperationException($"sandbox_init_with_parameters refused the profile: {message.Trim()}");
            }
        }
        finally
        {
            foreach (var text in strings)
            {
                Marshal.FreeCoTaskMem(text);
            }
        }
    }

    /// <summary>True when this process runs under a Seatbelt profile (its own, or one it inherited).</summary>
    public static bool IsCurrentProcessSandboxed() =>
        OperatingSystem.IsMacOS() && sandbox_check(Environment.ProcessId, null, 0) == 1;

    /// <summary><c>realpath(3)</c>: the path with every link resolved, or null when it does not resolve.</summary>
    public static string? RealPath(string path)
    {
        if (!OperatingSystem.IsMacOS() && !OperatingSystem.IsLinux())
        {
            return null;
        }

        var resolved = realpath(path, 0);
        if (resolved == 0)
        {
            return null;
        }

        try
        {
            return Marshal.PtrToStringUTF8(resolved);
        }
        finally
        {
            free(resolved);
        }
    }

    [DllImport(LibSystem)]
    private static extern int sandbox_init_with_parameters(byte* profile, ulong flags, nint* parameters, byte** errorBuffer);

    [DllImport(LibSystem)]
    private static extern void sandbox_free_error(byte* errorBuffer);

    // Variadic in C; with SANDBOX_FILTER_NONE (0) no variadic argument is read, so the fixed form is exact on both ABIs.
    [DllImport(LibSystem)]
    private static extern int sandbox_check(int pid, byte* operation, int type);

    [DllImport("libc", CharSet = CharSet.Ansi, BestFitMapping = false)]
    private static extern nint realpath([MarshalAs(UnmanagedType.LPUTF8Str)] string path, nint resolved);

    [DllImport("libc")]
    private static extern void free(nint pointer);
}
