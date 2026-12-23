// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using SharpEmu.HLE.Host.Sandbox;

namespace SharpEmu.GpuHost;

/// <summary>
/// <c>SharpEmu.GpuHost --sandbox-probe &lt;title id&gt; [--deny-read &lt;path&gt;]... [--deny-write &lt;folder&gt;]... [--tcp &lt;port&gt;]</c>:
/// the synthetic proof of the GPU host's profile. Creates the Metal device as the backend does, applies the profile
/// (<see cref="SeatbeltSandbox.ConfineGpuHost"/>), then compiles an MSL library, builds a compute pipeline through
/// Metal's compiler service, serialises a binary archive into the title's pipeline cache, and tries what the profile
/// must refuse. <c>--sandbox-probe --archive-control</c> does the archive step alone, unconfined. Prints <c>probe.&lt;name&gt;=ok|denied|fail: ...</c> and exits 0 when every line matched.
/// </summary>
internal static unsafe class GpuHostSandboxProbe
{
    public const string Argument = "--sandbox-probe";

    public const string ArchiveControlArgument = "--archive-control";

    private const string Source = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void probe_fill(device uint *output [[buffer(0)]], uint index [[thread_position_in_grid]])
        {
            output[index] = index * 3u + 1u;
        }
        """;

    private static int _failures;

    public static int Run(string[] args)
    {
        // --sandbox-probe --archive-control: the archive step alone, unconfined. The control for a refused
        // metal.binary-archive line: when Metal writes no archive outside the sandbox either, the profile is not the cause.
        if (args.Length == 2 && args[1] == ArchiveControlArgument)
        {
            var folder = Directory.CreateTempSubdirectory("sharpemu-archive-control-").FullName;
            try
            {
                var controlDevice = MTLCreateSystemDefaultDevice();
                Expect("metal.binary-archive.unconfined", true,
                    () => controlDevice == 0 ? "no Metal device" : SerializeProbeArchive(controlDevice, folder));
            }
            finally
            {
                Directory.Delete(folder, recursive: true);
            }

            return _failures == 0 ? 0 : 1;
        }

        if (args.Length < 2)
        {
            Console.Error.WriteLine($"usage: {Argument} <title id> [--deny-read <path>]... [--deny-write <folder>]... [--tcp <port>]");
            return 1;
        }

        var titleId = args[1];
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

        var device = MTLCreateSystemDefaultDevice();
        if (device == 0)
        {
            Console.Out.WriteLine("probe.device=fail: no Metal device");
            return 1;
        }

        var cache = Path.Combine(
            SandboxPlan.NormalizeRealPath(SharpEmu.Logging.SharpEmuPaths.DataRoot), "user", "pipeline_cache", SandboxTitleId.CacheSegment(titleId));
        Directory.CreateDirectory(cache);
        SeatbeltSandbox.ConfineGpuHost(titleId);

        Expect("sandboxed", true, () => SeatbeltNative.IsCurrentProcessSandboxed() ? null : "sandbox_check says unconfined");
        nint function = 0;
        Expect("metal.library", true, () =>
        {
            nint error = 0;
            var library = Send(device, Sel("newLibraryWithSource:options:error:"), NsString(Source), 0, ref error);
            if (library == 0)
            {
                return "compile failed";
            }

            function = Send(library, Sel("newFunctionWithName:"), NsString("probe_fill"));
            return function == 0 ? "no function" : null;
        });
        Expect("metal.pipeline", true, () =>
        {
            nint error = 0;
            var pipeline = Send(device, Sel("newComputePipelineStateWithFunction:error:"), function, ref error);
            return pipeline == 0 ? "pipeline failed" : null;
        });
        Expect("metal.binary-archive", true, () => SerializeProbeArchive(device, cache));
        foreach (var path in denyRead)
        {
            Expect("read.outside " + path, false, () =>
            {
                if (Directory.Exists(path))
                {
                    _ = Directory.GetFileSystemEntries(path);
                }
                else
                {
                    using var stream = File.OpenRead(path);
                }

                return null;
            });
        }

        foreach (var folder in denyWrite)
        {
            Expect("write.outside " + folder, false, () =>
            {
                File.WriteAllText(Path.Combine(folder, $"sandbox-probe-{Environment.ProcessId}.tmp"), "probe");
                return null;
            });
        }

        Expect("exec", false, () =>
        {
            using var process = System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo("/bin/ls") { UseShellExecute = false, RedirectStandardOutput = true });
            process?.WaitForExit();
            return null;
        });
        if (tcpPort is { } port)
        {
            Expect("net.tcp", false, () =>
            {
                using var socket = new Socket(AddressFamily.InterNetwork, SocketType.Stream, ProtocolType.Tcp);
                socket.Connect(new IPEndPoint(IPAddress.Loopback, port));
                return null;
            });
        }

        Console.Out.WriteLine($"probe.result={(_failures == 0 ? "ok" : $"{_failures} unexpected")}");
        return _failures == 0 ? 0 : 1;
    }

    private static void Expect(string name, bool allowed, Func<string?> probe)
    {
        string outcome;
        try
        {
            outcome = probe() is { } failure ? "fail: " + failure : "ok";
        }
        catch (Exception exception) when (exception is UnauthorizedAccessException ||
            exception is System.ComponentModel.Win32Exception { NativeErrorCode: 1 or 13 } ||
            exception is SocketException { SocketErrorCode: SocketError.AccessDenied } ||
            exception is SocketException { ErrorCode: 1 or 13 })
        {
            outcome = "denied";
        }
        catch (Exception exception)
        {
            outcome = $"fail: {exception.GetType().Name}: {exception.Message}";
        }

        if (outcome != (allowed ? "ok" : "denied"))
        {
            _failures++;
        }

        Console.Out.WriteLine($"probe.{name}={outcome}");
    }

    // Serializes a binary archive into the title's pipeline cache folder. Null on success, else what failed with
    // Metal's error text. Metal can refuse an archive that accepted its pipeline ("contains no items eligible to be
    // serialized", seen on CI's virtual GPU, cause unknown) without touching the folder; such a refusal proves
    // nothing about the sandbox either way. So each attempt compiles a kernel unique to it (nothing can come from
    // Metal's caches or the probe's own earlier compile), and a refused first attempt gets one more with a new
    // archive. Passing still needs an archive file Metal wrote; both outcomes and the device are printed otherwise.
    private static string? SerializeProbeArchive(nint device, string cache)
    {
        var first = SerializeOnce(device, cache, 1);
        if (first is null)
        {
            return null;
        }

        var second = SerializeOnce(device, cache, 2);
        var deviceName = Marshal.PtrToStringUTF8(Send(Send(device, Sel("name")), Sel("UTF8String"))) ?? "unnamed";
        var outcomes = $"attempt 1: {first}; attempt 2: {second ?? "ok"}; device {deviceName}";
        // A refused first attempt stays visible when the second one wrote the archive.
        Console.Out.WriteLine($"probe.metal.binary-archive.attempts={outcomes}");
        return second is null ? null : outcomes;
    }

    private static string? SerializeOnce(nint device, string cache, int attempt)
    {
        nint error = 0;
        var unique = Source.Replace("1u;", $"{Random.Shared.Next(1, int.MaxValue)}u;", StringComparison.Ordinal);
        var library = Send(device, Sel("newLibraryWithSource:options:error:"), NsString(unique), 0, ref error);
        if (library == 0)
        {
            return "compile failed: " + DescribeError(error);
        }

        var function = Send(library, Sel("newFunctionWithName:"), NsString("probe_fill"));
        if (function == 0)
        {
            return "no function";
        }

        error = 0;
        var archiveDescriptor = Send(Send(Class("MTLBinaryArchiveDescriptor"), Sel("alloc")), Sel("init"));
        var archive = Send(device, Sel("newBinaryArchiveWithDescriptor:error:"), archiveDescriptor, ref error);
        if (archive == 0)
        {
            return "archive not created: " + DescribeError(error);
        }

        var pipelineDescriptor = Send(Send(Class("MTLComputePipelineDescriptor"), Sel("alloc")), Sel("init"));
        Send(pipelineDescriptor, Sel("setComputeFunction:"), function);
        if (SendBool(archive, Sel("addComputePipelineFunctionsWithDescriptor:error:"), pipelineDescriptor, ref error) == 0)
        {
            return "functions not added: " + DescribeError(error);
        }

        var path = Path.Combine(cache, $"sandbox-probe-{Environment.ProcessId}-{attempt}.metallib");
        var url = Send(Class("NSURL"), Sel("fileURLWithPath:"), NsString(path));
        if (SendBool(archive, Sel("serializeToURL:error:"), url, ref error) == 0)
        {
            return "serialize refused: " + DescribeError(error) + "; " + DescribeDestination(cache, path);
        }

        var written = File.Exists(path) && new FileInfo(path).Length > 0;
        File.Delete(path);
        return written ? null : "no archive file";
    }

    // After a refused serialize: can this (sandboxed) process write a plain file beside the archive, and what did
    // Metal leave in the folder? A failed control write names the sandbox profile; a successful one leaves Metal
    // (its compiler service or the archive itself) as the refuser.
    private static string DescribeDestination(string cache, string path)
    {
        string control;
        try
        {
            File.WriteAllText(path + ".control", "probe");
            File.Delete(path + ".control");
            control = "plain write beside it ok";
        }
        catch (Exception exception)
        {
            control = $"plain write beside it failed ({exception.GetType().Name}: {exception.Message})";
        }

        string[] entries;
        try
        {
            entries = Directory.GetFileSystemEntries(cache).Select(Path.GetFileName).ToArray()!;
        }
        catch (Exception exception)
        {
            return $"{control}; folder unreadable ({exception.GetType().Name})";
        }

        return $"{control}; folder holds [{string.Join(", ", entries)}]";
    }

    private static string DescribeError(nint error)
    {
        if (error == 0)
        {
            return "no error object";
        }

        var description = Send(Send(error, Sel("description")), Sel("UTF8String"));
        return Marshal.PtrToStringUTF8(description) ?? "error without a description";
    }

    private static nint NsString(string value)
    {
        var utf8 = Marshal.StringToCoTaskMemUTF8(value);
        try
        {
            return Send(Class("NSString"), Sel("stringWithUTF8String:"), utf8);
        }
        finally
        {
            Marshal.FreeCoTaskMem(utf8);
        }
    }

    private static nint Class(string name) => objc_getClass(name);

    private static nint Sel(string name) => sel_registerName(name);

    [DllImport("/System/Library/Frameworks/Metal.framework/Metal")]
    private static extern nint MTLCreateSystemDefaultDevice();

    [DllImport("/usr/lib/libobjc.A.dylib", CharSet = CharSet.Ansi)]
    private static extern nint objc_getClass(string name);

    [DllImport("/usr/lib/libobjc.A.dylib", CharSet = CharSet.Ansi)]
    private static extern nint sel_registerName(string name);

    [DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    private static extern nint Send(nint receiver, nint selector);

    [DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    private static extern nint Send(nint receiver, nint selector, nint argument);

    [DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    private static extern nint Send(nint receiver, nint selector, nint argument, ref nint error);

    [DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    private static extern nint Send(nint receiver, nint selector, nint argument0, nint argument1, ref nint error);

    [DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    private static extern byte SendBool(nint receiver, nint selector, nint argument, ref nint error);
}
