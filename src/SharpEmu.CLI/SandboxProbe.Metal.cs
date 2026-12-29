// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.CLI;

/// <summary>
/// The Metal part of the sandbox probe: an MSL library and a compute pipeline through Metal's compiler service, and a
/// binary archive in the title's pipeline cache. <c>--sandbox-probe --archive-control</c> does the archive step alone,
/// unconfined.
/// </summary>
internal static unsafe partial class SandboxProbe
{
    public const string ArchiveControlArgument = "--archive-control";

    private const string Source = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void probe_fill(device uint *output [[buffer(0)]], uint index [[thread_position_in_grid]])
        {
            output[index] = index * 3u + 1u;
        }
        """;

    // The control for a refused metal.binary-archive line: when Metal writes no archive outside the sandbox either, the
    // profile is not the cause.
    private static int RunArchiveControl()
    {
        var folder = Directory.CreateTempSubdirectory("sharpemu-archive-control-").FullName;
        try
        {
            var device = MTLCreateSystemDefaultDevice();
            Expect("metal.binary-archive.unconfined", true,
                () => device == 0 ? "no Metal device" : SerializeProbeArchive(device, folder));
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }

        return _failures == 0 ? 0 : 1;
    }

    private static void ProbeMetal(nint device, string? cache)
    {
        nint function = 0;
        Expect("metal.library", true, () =>
        {
            nint error = 0;
            var library = Send(device, Sel("newLibraryWithSource:options:error:"), NsString(Source), 0, ref error);
            if (library == 0)
            {
                return "compile failed: " + DescribeError(error);
            }

            function = Send(library, Sel("newFunctionWithName:"), NsString("probe_fill"));
            return function == 0 ? "no function" : null;
        });
        Expect("metal.pipeline", true, () =>
        {
            nint error = 0;
            var pipeline = Send(device, Sel("newComputePipelineStateWithFunction:error:"), function, ref error);
            return pipeline == 0 ? "pipeline failed: " + DescribeError(error) : null;
        });
        Expect("metal.queue", true, () => Send(Send(device, Sel("newCommandQueue")), Sel("commandBuffer")) == 0 ? "no command buffer" : null);
        if (cache is not null)
        {
            Expect("metal.binary-archive", true, () => SerializeProbeArchive(device, cache));
        }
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
    private static extern nint SendDouble(nint receiver, nint selector, double argument);

    [DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    private static extern nint SendRect(
        nint receiver, nint selector, double x, double y, double width, double height, nint style, nint backing, byte defer);

    [DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    private static extern nint SendEvent(nint receiver, nint selector, nint mask, nint until, nint mode, byte dequeue);

    [DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    private static extern byte SendBool(nint receiver, nint selector, nint argument, ref nint error);
}
