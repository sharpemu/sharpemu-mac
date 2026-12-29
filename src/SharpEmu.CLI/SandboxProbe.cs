// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using SharpEmu.HLE;
using SharpEmu.HLE.Host;
using SharpEmu.HLE.Host.Sandbox;

namespace SharpEmu.CLI;

/// <summary>
/// <c>--sandbox-probe &lt;game eboot&gt; [--deny-read &lt;path&gt;]... [--deny-write &lt;folder&gt;]... [--tcp &lt;port&gt;]</c>:
/// the synthetic proof of the macOS guest sandbox. The process plans the launch of that game exactly as a sandboxed
/// launch does, makes a shared-memory region and the Metal device before the profile, applies the guest profile and then tries what the plan
/// allows and what it must refuse. Prints <c>probe.&lt;name&gt;=ok|denied|fail: ...</c> lines on stdout and exits 0 when
/// every line matched its expectation.
/// </summary>
internal static unsafe partial class SandboxProbe
{
    public const string Argument = "--sandbox-probe";

    public const string AudioControlArgument = "--audio-control";

    private static int _failures;

    public static int Run(string[] args)
    {
        if (!OperatingSystem.IsMacOS())
        {
            Console.Error.WriteLine("[SANDBOX][ERROR] --sandbox-probe needs macOS.");
            return 1;
        }

        // --sandbox-probe --audio-control: the audio step alone, unconfined. The control for a failed audio.coreaudio
        // line: when the host cannot start an output unit outside the sandbox either (coreaudiod refused at the
        // wired-memory limit, for one), the profile is not the cause.
        if (args.Length == 2 && args[1] == AudioControlArgument)
        {
            Expect("audio.coreaudio.unconfined", true, () => PlayAudio(HostPlatform.Current.Audio));
            return _failures == 0 ? 0 : 1;
        }

        if (args.Length == 2 && args[1] == ArchiveControlArgument)
        {
            return RunArchiveControl();
        }

        if (args.Length < 2)
        {
            Console.Error.WriteLine($"usage: {Argument} <eboot> [--deny-read <path>]... [--deny-write <folder>]... [--tcp <port>]");
            return 1;
        }

        var eboot = Path.GetFullPath(args[1]);
        var denyRead = new List<string>();
        var denyWrite = new List<string>();
        int? tcpPort = null;
        for (var index = 2; index + 1 < args.Length; index += 2)
        {
            switch (args[index])
            {
                case "--deny-read": denyRead.Add(args[index + 1]); break;
                case "--deny-write": denyWrite.Add(args[index + 1]); break;
                case "--tcp": tcpPort = int.Parse(args[index + 1], System.Globalization.CultureInfo.InvariantCulture); break;
                default:
                    Console.Error.WriteLine($"[SANDBOX][ERROR] unknown probe argument {args[index]}");
                    return 1;
            }
        }

        // Before the profile, as a launch does: the plan and its folders, a shared-memory region.
        var plan = SeatbeltSandbox.PrepareGuest(SeatbeltSandbox.GuestInputs(eboot, null));
        var titleId = SandboxTitleId.Read(eboot, Path.GetDirectoryName(eboot));
        var userDirectory = Path.Combine(SandboxPlan.NormalizeRealPath(SharpEmu.Logging.SharpEmuPaths.DataRoot), "user");
        var logsRoot = plan.Folders.First(folder => folder.Purpose == "logs").Path;
        // Another title's folders, made while they still can be: the profile must keep them out of reach.
        foreach (var other in new[]
        {
            Path.Combine(userDirectory, "savedata", "PROBE99999"),
            Path.Combine(userDirectory, "savedata", "PROBE99998"),
            Path.Combine(logsRoot, "game_logs", "PROBE99999"),
        })
        {
            Directory.CreateDirectory(other);
            File.WriteAllText(Path.Combine(other, other.Contains("PROBE99998", StringComparison.Ordinal) ? "denied.bin" : "probe.txt"), "probe");
        }

        var region = CreateSharedRegion(out var regionName);
        var audio = HostPlatform.Current.Audio;
        var device = MTLCreateSystemDefaultDevice();
        if (device == 0)
        {
            Console.Out.WriteLine("probe.device=fail: no Metal device");
            return 1;
        }

        OpenWindow();

        SeatbeltSandbox.ConfineGuest();

        Expect("sandboxed", true, () => SeatbeltNative.IsCurrentProcessSandboxed() ? null : "sandbox_check says unconfined");
        Expect("read.game", true, () => Read(eboot));
        Expect("read.emulator", true, () => Read(typeof(SandboxProbe).Assembly.Location));
        Expect("read.runtime", true, () => Read(typeof(object).Assembly.Location));
        Expect("load.assembly", true, () => typeof(System.Xml.XmlDocument).FullName is null ? "no type" : null);
        // A native library first loaded under the profile.
        Expect("load.native", true, () =>
            NativeLibrary.TryLoad(Path.Combine(AppContext.BaseDirectory, "libHarfBuzzSharp.dylib"), out _) ? null : "dlopen failed");
        if (titleId is not null)
        {
            Expect("write.savedata", true, () => Write(Path.Combine(userDirectory, "savedata", SandboxTitleId.SaveDataSegment(titleId))));
            Expect("write.savedata.other", false, () => Write(Path.Combine(userDirectory, "savedata", "PROBE99999")));
            Expect("write.gamelogs.own", true, () => Write(Path.Combine(logsRoot, "game_logs", SandboxTitleId.CacheSegment(titleId))));
            Expect("read.gamelogs.other", false, () => Read(Path.Combine(logsRoot, "game_logs", "PROBE99999", "probe.txt")));
        }

        ProbeMetal(device, titleId is null ? null : Path.Combine(userDirectory, "pipeline_cache", SandboxTitleId.CacheSegment(titleId)));
        Expect("write.temp", true, () => Write(Path.GetTempPath()));
        Expect("write.logs", true, () => Write(logsRoot));
        Expect("write.game", false, () => Write(Path.GetDirectoryName(eboot)!));
        foreach (var path in denyRead)
        {
            Expect("read.outside " + path, false, () => Directory.Exists(path) ? List(path) : Read(path));
        }

        foreach (var folder in denyWrite)
        {
            Expect("write.outside " + folder, false, () => Write(folder));
        }

        Expect("exec", false, () =>
        {
            using var process = SharpEmu.Logging.HostChildProcess.Start(
                new SharpEmu.Logging.HostChildProcessStartInfo("/bin/ls") { CaptureOutput = true });
            process.WaitForExit();
            return null;
        });
        // The process may talk to LaunchServices and the window server for its window: neither may start a program or
        // read what the user copied elsewhere.
        Expect("open.program", false, OpenCalculator);
        Expect("lookup.pasteboard", false, () => LookUpService("com.apple.pasteboard.1"));
        if (tcpPort is { } port)
        {
            Expect("net.tcp", false, () =>
            {
                using var socket = new Socket(AddressFamily.InterNetwork, SocketType.Stream, ProtocolType.Tcp);
                socket.Connect(new IPEndPoint(IPAddress.Loopback, port));
                return null;
            });
        }

        Expect("fault.managed", true, () => NullDereferenceIsAnException() ? null : "no exception");
        Expect("shm.existing", true, () =>
        {
            var bytes = (byte*)region;
            bytes[0] = 0x5A;
            return bytes[0] == 0x5A ? null : "mapping lost";
        });
        Expect("shm.new", false, () =>
        {
            var name = regionName + "n";
            var descriptor = OpenSharedMemory(name);
            if (descriptor < 0)
            {
                throw new UnauthorizedAccessException($"shm_open errno {Marshal.GetLastPInvokeError()}");
            }

            close(descriptor);
            shm_unlink(name);
            return null;
        });
        Expect("audio.coreaudio", true, () => PlayAudio(audio));
        Expect("accesslog", true, () =>
        {
            var before = SandboxAccessLog.BlockedPathCount;
            var path = Path.Combine(userDirectory, "savedata", "PROBE99998", "denied.bin");
            try
            {
                File.ReadAllBytes(path);
                return "read succeeded";
            }
            catch (UnauthorizedAccessException exception)
            {
                SandboxAccessLog.ReportBlocked(path);
                SandboxAccessLog.ReportBlocked(exception);
                return SandboxAccessLog.BlockedPathCount > before ? null : "not reported";
            }
        });

        shm_unlink(regionName);
        Console.Out.WriteLine($"probe.result={(_failures == 0 ? "ok" : $"{_failures} unexpected")}");
        return _failures == 0 ? 0 : 1;
    }

    // Opens the output stream a game opens (the unit starts in the constructor) and feeds it 200 ms of silence.
    private static string? PlayAudio(IHostAudioOutput audio)
    {
        using var stream = audio.OpenStereoPcm16Stream(48000);
        var silence = new byte[48000 / 50 * 4];
        for (var block = 0; block < 10; block++)
        {
            if (!stream.Submit(silence))
            {
                return "submit refused";
            }
        }

        return null;
    }

    // Runs the probe and prints ok / denied / fail. A denial is an UnauthorizedAccessException, a Win32Exception
    // from a refused program start, a SocketException (EPERM) or an IOException carrying EPERM/EACCES.
    private static void Expect(string name, bool allowed, Func<string?> probe)
    {
        string outcome;
        try
        {
            outcome = probe() is { } failure ? "fail: " + failure : "ok";
        }
        catch (Exception exception) when (IsDenial(exception))
        {
            outcome = "denied";
        }
        catch (Exception exception)
        {
            outcome = $"fail: {exception.GetType().Name}: {exception.Message}";
        }

        var expected = allowed ? "ok" : "denied";
        if (outcome != expected)
        {
            _failures++;
        }

        Console.Out.WriteLine($"probe.{name}={outcome}");
    }

    private static bool IsDenial(Exception exception) => exception switch
    {
        UnauthorizedAccessException => true,
        System.ComponentModel.Win32Exception { NativeErrorCode: 1 or 13 } => true,
        SocketException { SocketErrorCode: SocketError.AccessDenied } => true,
        SocketException socket when socket.ErrorCode is 1 or 13 => true,
        IOException io when (io.HResult & 0xFFFF) is 1 or 13 => true,
        _ => false,
    };

    private static string? Read(string path)
    {
        using var stream = File.OpenRead(path);
        _ = stream.ReadByte();
        return null;
    }

    private static string? List(string folder)
    {
        _ = Directory.GetFileSystemEntries(folder);
        return null;
    }

    private static string? Write(string folder)
    {
        var path = Path.Combine(folder, $"sandbox-probe-{Environment.ProcessId}.tmp");
        File.WriteAllText(path, "probe");
        File.Delete(path);
        return null;
    }

    // LaunchServices would start the program outside this process, where the refused exec does not reach.
    // A game's window is up when the profile goes on, and AppKit has connected to LaunchServices, RunningBoard and the
    // pasteboard by then. Without a window the probe would find closed what a game could still use.
    private static void OpenWindow()
    {
        const nint Accessory = 1, Titled = 1, Buffered = 2, AnyEvent = -1;
        NativeLibrary.Load("/System/Library/Frameworks/AppKit.framework/AppKit");
        var application = Send(Class("NSApplication"), Sel("sharedApplication"));
        Send(application, Sel("setActivationPolicy:"), Accessory);
        Send(application, Sel("finishLaunching"));
        var window = SendRect(Send(Class("NSWindow"), Sel("alloc")), Sel("initWithContentRect:styleMask:backing:defer:"),
            0, 0, 64, 48, Titled, Buffered, 0);
        Send(window, Sel("orderBack:"), 0);
        for (var turn = 0; turn < 20; turn++)
        {
            var until = SendDouble(Class("NSDate"), Sel("dateWithTimeIntervalSinceNow:"), 0.02);
            var received = SendEvent(application, Sel("nextEventMatchingMask:untilDate:inMode:dequeue:"),
                AnyEvent, until, NsString("kCFRunLoopDefaultMode"), 1);
            if (received != 0)
            {
                Send(application, Sel("sendEvent:"), received);
            }
        }
    }

    private static string? OpenCalculator()
    {
        var url = Send(Class("NSURL"), Sel("fileURLWithPath:"), NsString("/System/Applications/Calculator.app"));
        var status = LSOpenCFURLRef(url, 0);
        return status == 0 ? null : throw new UnauthorizedAccessException($"LSOpenCFURLRef {status}");
    }

    private static string? LookUpService(string name)
    {
        const int BootstrapNotPrivileged = 1100;
        var result = bootstrap_look_up(*bootstrap_port, name, out _);
        return result switch
        {
            0 => null,
            BootstrapNotPrivileged => throw new UnauthorizedAccessException(name),
            _ => $"bootstrap_look_up {result}",
        };
    }

    private static uint* bootstrap_port { get; } =
        (uint*)NativeLibrary.GetExport(NativeLibrary.Load("/usr/lib/libSystem.B.dylib"), "bootstrap_port");

    [DllImport("libSystem.B.dylib")]
    private static extern int bootstrap_look_up(uint bootstrap, [MarshalAs(UnmanagedType.LPUTF8Str)] string name, out uint service);

    [DllImport("/System/Library/Frameworks/CoreServices.framework/CoreServices")]
    private static extern int LSOpenCFURLRef(nint url, nint launched);

    private static nint CreateSharedRegion(out string name)
    {
        name = $"/sharpemu-sbprobe-{Environment.ProcessId}";
        var descriptor = OpenSharedMemory(name);
        if (descriptor < 0 || ftruncate(descriptor, 1 << 14) != 0)
        {
            throw new IOException($"shm_open/ftruncate failed before the profile: errno {Marshal.GetLastPInvokeError()}");
        }

        var address = mmap(0, 1 << 14, 3, 1, descriptor, 0); // PROT_READ|PROT_WRITE, MAP_SHARED
        close(descriptor);
        return address == -1 ? throw new IOException("mmap of the region failed") : address;
    }

    private static bool NullDereferenceIsAnException()
    {
        try
        {
            string? text = null;
            _ = text!.Length;
            return false;
        }
        catch (NullReferenceException)
        {
            return true;
        }
    }

    // The mode is variadic: on arm64 it is on the stack, which the ninth integer argument is the first to use.
    private static int OpenSharedMemory(string name) =>
        shm_open(name, 0x0200 | 0x0002, 0, 0, 0, 0, 0, 0, 0x180); // O_CREAT | O_RDWR

    [DllImport("libc", SetLastError = true)]
    private static extern int shm_open([MarshalAs(UnmanagedType.LPUTF8Str)] string name, int flags,
        nint x2, nint x3, nint x4, nint x5, nint x6, nint x7, int mode);

    [DllImport("libc", SetLastError = true)]
    private static extern int shm_unlink([MarshalAs(UnmanagedType.LPUTF8Str)] string name);

    [DllImport("libc", SetLastError = true)]
    private static extern int ftruncate(int descriptor, long length);

    [DllImport("libc", SetLastError = true)]
    private static extern nint mmap(nint address, nuint length, int protection, int flags, int descriptor, long offset);

    [DllImport("libc")]
    private static extern int close(int descriptor);
}
