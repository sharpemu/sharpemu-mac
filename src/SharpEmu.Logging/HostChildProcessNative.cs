// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using System.Text;

namespace SharpEmu.Logging;

/// <summary>The macOS calls <see cref="HostChildProcess"/> makes.</summary>
internal static unsafe class HostChildProcessNative
{
    public const int O_RDONLY = 0x0000;
    public const int O_WRONLY = 0x0001;
    public const int O_TRUNC = 0x0400;
    public const int EINTR = 4;
    public const int ECHILD = 10;
    public const int SIGKILL = 9;
    public const int SIGSTOP = 17;
    public const int WNOHANG = 1;
    public const int NSIG = 32;
    public const int SIG_BLOCK = 1;
    public const nint SIG_DFL = 0;
    public const nint SIG_IGN = 1;
    public const short POSIX_SPAWN_SETPGROUP = 0x0002;
    public const short POSIX_SPAWN_SETSIGDEF = 0x0004;
    public const short POSIX_SPAWN_SETSIGMASK = 0x0008;
    public const short POSIX_SPAWN_CLOEXEC_DEFAULT = 0x4000;

    public static byte[] NullTerminated(string value)
    {
        var bytes = new byte[Encoding.UTF8.GetByteCount(value) + 1];
        Encoding.UTF8.GetBytes(value, bytes);
        return bytes;
    }

    [DllImport("libc", SetLastError = true)]
    public static extern int kill(int pid, int signal);

    [DllImport("libc", SetLastError = true)]
    public static extern int waitpid(int pid, int* status, int options);

    // posix_spawn returns the error number instead of setting errno.
    [DllImport("libc")]
    public static extern int posix_spawn(int* pid, byte* path, nint* fileActions, nint* attributes, byte** argv, byte** envp);

    [DllImport("libc")]
    public static extern int posix_spawnattr_init(nint* attributes);

    [DllImport("libc")]
    public static extern int posix_spawnattr_destroy(nint* attributes);

    [DllImport("libc")]
    public static extern int posix_spawnattr_setflags(nint* attributes, short flags);

    [DllImport("libc")]
    public static extern int posix_spawnattr_setsigmask(nint* attributes, uint* mask);

    [DllImport("libc")]
    public static extern int posix_spawnattr_setsigdefault(nint* attributes, uint* mask);

    [DllImport("libc")]
    public static extern int posix_spawn_file_actions_init(nint* actions);

    [DllImport("libc")]
    public static extern int posix_spawn_file_actions_destroy(nint* actions);

    [DllImport("libc")]
    public static extern int posix_spawn_file_actions_addinherit_np(nint* actions, int descriptor);

    [DllImport("libc")]
    public static extern int posix_spawnp(int* pid, byte* file, nint* fileActions, nint* attributes, byte** argv, byte** envp);

    [DllImport("libc")]
    public static extern int posix_spawnattr_setpgroup(nint* attributes, int processGroup);

    [DllImport("libc")]
    public static extern int posix_spawn_file_actions_addopen(nint* actions, int descriptor, byte* path, int flags, ushort mode);

    [DllImport("libc")]
    public static extern int posix_spawn_file_actions_adddup2(nint* actions, int descriptor, int newDescriptor);

    [DllImport("libc")]
    public static extern int posix_spawn_file_actions_addchdir_np(nint* actions, byte* path);

    [DllImport("libc", SetLastError = true)]
    public static extern int sigaction(int signal, SigAction* action, SigAction* previous);

    // Returns the error number instead of setting errno.
    [DllImport("libc")]
    public static extern int pthread_sigmask(int how, uint* set, uint* previous);

    /// <summary>macOS <c>struct sigaction</c> as sigaction(2) reports it: handler, mask, flags.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SigAction
    {
        public nint Handler;
        public uint Mask;
        public int Flags;
    }
}
