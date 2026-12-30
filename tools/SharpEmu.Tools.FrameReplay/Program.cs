// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using SharpEmu.HLE;
using SharpEmu.HLE.Host;
using SharpEmu.Host.MacOS;

[assembly: SupportedOSPlatform("macos")]

namespace SharpEmu.FrameReplay;

/// <summary><c>SharpEmu.FrameReplay &lt;recording&gt; [option ...]</c>: the GPU side of a game without the game (docs/macos/frame-replay.md).</summary>
internal static class Program
{
    private const int ExitUsage = 2;
    private const int ExitFailed = 5;

    // The report of a stall takes locks, and the shutdown waits for a GPU side that may stand for good behind a store that never comes.
    // A process that stays keeps the GPU from whoever is next.
    private static readonly TimeSpan EndPatience = TimeSpan.FromSeconds(15);

    private static int Main(string[] args)
    {
        if (args is ["--record-synthetic", var into])
        {
            return RecordSynthetic(Path.GetFullPath(into));
        }

        if (!TryParse(args, out var folder, out var options, out var problem))
        {
            Console.Error.WriteLine($"[FRAME-REPLAY][ERROR] {problem}");
            Console.Error.WriteLine("usage: SharpEmu.FrameReplay --record-synthetic <folder>, or");
            Console.Error.WriteLine("       SharpEmu.FrameReplay <recording> [--loops n] [--warm-up n] [--pictures folder] [--dump 0xA:0xN] [--keep-busy] [--switch NAME=a,b] [--hash | --hash-pages file]");
            return ExitUsage;
        }

        try
        {
            FrameReplayer.AdoptSettings(folder);
        }
        catch (Exception exception) when (exception is IOException or InvalidDataException or System.Text.Json.JsonException)
        {
            Console.Error.WriteLine($"[FRAME-REPLAY][ERROR] {exception.Message}");
            return ExitFailed;
        }

        FrameReplayer? replayer = null;
        return Host(() =>
        {
            SharpEmu.HLE.Diagnostics.LiveAb.Start("replay");
            replayer = new FrameReplayer(folder, options);
            _ = replayer.Run();
        }, () => replayer?.Stop());
    }

    // Frames of a guest made here, with the recorder of the game process: what proves the recorder without a game.
    private static int RecordSynthetic(string folder)
    {
        Environment.SetEnvironmentVariable(SharpEmu.Libs.Gpu.FrameState.FrameRecorder.FolderVariable, folder);
        return Host(() => SyntheticGuest.Record(folder), static () => { });
    }

    private static int Host(Action work, Action stop)
    {
        Compose();
        HostMainThread.Enable();
        var exitCode = ExitFailed;
        var player = new Thread(() =>
        {
            try
            {
                work();
                exitCode = 0;
            }
            catch (Exception exception)
            {
                Console.Error.WriteLine($"[FRAME-REPLAY][ERROR] {(exception is InvalidOperationException or IOException or InvalidDataException ? exception.Message : exception)}");
                EndWithin(EndPatience, () => exitCode);
                _ = SharpEmu.Libs.Gpu.GuestGpu.Current.ReportStall();
            }
            finally
            {
                EndWithin(EndPatience, () => exitCode);
                stop();
                HostMainThread.Shutdown();
            }
        }, 32 * 1024 * 1024)
        {
            IsBackground = true,
            Name = "SharpEmu replay guest",
        };
        player.Start();
        HostMainThread.Pump();
        _ = player.Join(TimeSpan.FromSeconds(5));
        // Not taken down: the backend still holds guest memory, and nothing is left to be saved.
        Console.Error.Flush();
        _exit(exitCode);
        return exitCode;
    }

    // As the app composes itself for a game (HostComposition, GpuComposition and Program of SharpEmu.CLI), without a CPU backend.
    private static void Compose()
    {
        HostProcessScheduling.Configure("game");
        HostMemoryAuthority.Initialize(MacOSHost.CreateMemory);
        HostPlatform.Initialize(static () => MacOSHost.Create());
        HostViewMemory.Initialize(MacOSHost.CreateViewMemory);
        SharpEmu.Platform.MacOS.MacPlatform.Register();
        SharpEmu.Gpu.Metal.MetalGpuBackend.Register();
        SharpEmu.Logging.ConsoleLineQueue.Install();
        MacOSHost.PrepareGuestAddresses();
    }

    private static bool TryParse(string[] args, out string folder, out FrameReplayOptions options, out string problem)
    {
        folder = "";
        problem = "";
        options = new FrameReplayOptions();
        for (var index = 0; index < args.Length; index++)
        {
            var value = index + 1 < args.Length ? args[index + 1] : null;
            var number = int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out var parsed) ? parsed : -1;
            switch (args[index])
            {
                case "--loops" when number > 0:
                    options = options with { Loops = number };
                    index++;
                    break;
                case "--warm-up" when number >= 0:
                    options = options with { WarmUp = number };
                    index++;
                    break;
                case "--pictures" when value is not null:
                    options = options with { Pictures = Path.GetFullPath(value) };
                    index++;
                    break;
                case "--dump" when value is not null && TryParseRange(value, out var range):
                    options = options with { Dumps = [.. options.Dumps, range] };
                    index++;
                    break;
                case "--keep-busy":
                    options = options with { KeepsGpuBusy = true };
                    break;
                case "--switch" when value is not null:
                    if (FrameReplaySwitch.Parse(value, out problem) is not { } turns)
                    {
                        return false;
                    }

                    options = options with { Switch = turns };
                    index++;
                    break;
                case "--hash-pages" when value is not null:
                    options = options with { HashMemory = true, PageHashes = Path.GetFullPath(value) };
                    index++;
                    break;
                case "--hash":
                    options = options with { HashMemory = true };
                    break;
                case var other when folder.Length == 0 && !other.StartsWith('-'):
                    folder = Path.GetFullPath(other);
                    break;
                default:
                    problem = $"unexpected argument '{args[index]}'";
                    return false;
            }
        }

        if (folder.Length == 0)
        {
            problem = "no recording is named";
            return false;
        }

        if (options.Dumps.Count != 0 && options.Pictures is null)
        {
            problem = "--dump needs --pictures, the folder it writes to";
            return false;
        }

        return true;
    }

    // 0x<address>:0x<bytes>
    private static bool TryParseRange(string text, out (ulong Address, ulong Bytes) range)
    {
        range = default;
        var parts = text.Split(':');
        if (parts.Length != 2 || !TryParseHex(parts[0], out var address) || !TryParseHex(parts[1], out var bytes) || bytes == 0)
        {
            return false;
        }

        range = (address, bytes);
        return true;

        static bool TryParseHex(string text, out ulong value)
        {
            value = 0;
            return text.StartsWith("0x", StringComparison.OrdinalIgnoreCase) &&
                ulong.TryParse(text.AsSpan(2), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out value);
        }
    }

    [DllImport("libc")]
    private static extern void _exit(int status);

    internal static void EndNow() => EndWithin(TimeSpan.Zero, static () => ExitFailed);

    private static void EndWithin(TimeSpan patience, Func<int> exitCode) => new Thread(() =>
    {
        Thread.Sleep(patience);
        Console.Error.WriteLine($"[FRAME-REPLAY][ERROR] the process did not end within {patience.TotalSeconds:F0} s of the last frame; it is ended now");
        Console.Error.Flush();
        _exit(exitCode());
    }) { IsBackground = true, Name = "SharpEmu replay end" }.Start();
}
