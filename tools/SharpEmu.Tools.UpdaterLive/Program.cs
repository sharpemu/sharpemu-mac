// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Application;
using SharpEmu.GpuRemote;

namespace SharpEmu.Tools.UpdaterLive;

/// <summary>
/// Manual check of the macOS in-place updater against the published nightlies (see docs/macos/testing.md). It calls
/// the same classes the update dialog calls, on a throwaway copy of a bundle, and never touches /Applications.
/// <code>
/// catalog &lt;installed-sha&gt;                     list the live nightlies and what a build of that commit is offered
/// update  &lt;bundle.app&gt; &lt;tag&gt; [options]        download, verify and stage that nightly, hand over to the helper
/// --sharpemu-apply-update bundle ...          the helper (started by update; swaps, relaunches, rolls back)
/// </code>
/// update options: <c>--local-archive &lt;zip&gt;</c> installs that file instead of the download (digest check skipped,
/// everything after it is the real path); <c>--flip-byte</c> flips one byte of the downloaded archive before it is
/// staged; <c>--wrong-digest</c> expects a different digest than the API reported. The helper honours
/// <c>UPDATERLIVE_FAIL_LAUNCH=1</c> (the new bundle "does not start": the swap must roll back).
/// Run it from a copy under <c>Some.app/Contents/MacOS</c> so the app-bundle stream is chosen, as in the real app.
/// </summary>
internal static class Program
{
    private static async Task<int> Main(string[] args)
    {
        if (args.Length > 0 && args[0] == Updater.ApplyArgument)
        {
            return RunHelper(args);
        }

        try
        {
            return args switch
            {
                ["catalog", var sha] => await Catalog(sha),
                ["update", var bundle, var tag, .. var options] => await Update(Path.GetFullPath(bundle), tag, options),
                _ => Usage(),
            };
        }
        catch (Exception exception)
        {
            Console.WriteLine($"RESULT failed {exception.GetType().Name}: {exception.Message}");
            return 1;
        }
    }

    private static int Usage()
    {
        Console.Error.WriteLine("usage: catalog <installed-sha> | update <bundle.app> <tag> [--local-archive <zip>] [--flip-byte] [--wrong-digest]");
        return 2;
    }

    private static async Task<int> Catalog(string sha)
    {
        var nightlies = await Updater.GetNightliesAsync();
        var inBundle = MacAppBundleUpdater.FindBundleRoot(AppContext.BaseDirectory) is not null;
        var platform = Updater.SelectPlatform(true, false, false, System.Runtime.InteropServices.Architecture.Arm64, inBundle)!;
        Console.WriteLine($"stream {platform.Rid}{platform.Extension} (in bundle: {inBundle})");
        foreach (var entry in nightlies)
        {
            Console.WriteLine($"nightly {entry.Title} {entry.Sha} {entry.Date:O} {entry.Asset.DownloadUrl} sha256={entry.Asset.Sha256} size={entry.Asset.Size}");
        }

        var offered = await Updater.FindNewestUpdateAsync(sha, includeNightly: true);
        Console.WriteLine($"offered-to-{sha} {(offered is null ? "nothing" : offered.Title)}");
        return 0;
    }

    private static async Task<int> Update(string bundle, string tag, string[] options)
    {
        var entry = (await Updater.GetNightliesAsync()).FirstOrDefault(candidate => candidate.Title == tag || candidate.Asset.TagName == tag)
            ?? throw new InvalidOperationException($"No nightly {tag} in the live catalog.");
        var asset = entry.Asset;
        if (options.Contains("--wrong-digest"))
        {
            asset = asset with { Sha256 = new string(asset.Sha256![0] == '0' ? '1' : '0', 1) + asset.Sha256[1..] };
        }

        var local = options.SkipWhile(option => option != "--local-archive").Skip(1).FirstOrDefault();
        var flip = options.Contains("--flip-byte");
        var errorLog = Path.Combine(Path.GetDirectoryName(bundle)!, "update-error.log");
        var harness = Environment.ProcessPath!;
        var dll = Path.Combine(AppContext.BaseDirectory, "SharpEmu.Tools.UpdaterLive.dll");

        await MacAppBundleUpdater.StageAndStartHelperAsync(
            bundle,
            asset.Size * 6,
            async archive =>
            {
                if (local is not null)
                {
                    File.Copy(local, archive);
                }
                else
                {
                    var last = -1;
                    await Updater.DownloadVerifiedAsync(asset, archive, new Progress<int>(percent =>
                    {
                        if (percent / 25 != last / 25)
                        {
                            Console.WriteLine($"download {percent}%");
                        }

                        last = percent;
                    }), CancellationToken.None);
                    Console.WriteLine($"download verified: {new FileInfo(archive).Length} bytes, sha256 matched {asset.Sha256}");
                }

                if (flip)
                {
                    using var stream = new FileStream(archive, FileMode.Open, FileAccess.ReadWrite);
                    stream.Position = stream.Length / 3;
                    var value = stream.ReadByte();
                    stream.Position = stream.Length / 3;
                    stream.WriteByte((byte)(value ^ 0x40));
                    Console.WriteLine($"flipped one byte at offset {stream.Length / 3}");
                }
            },
            startInfo =>
            {
                // The cloned installed bundle predates the updater, so the helper runs this build's code instead,
                // started the way the GUI starts it (posix_spawn, same process group and working directory).
                var arguments = new List<string>();
                if (string.Equals(Path.GetFileNameWithoutExtension(harness), "dotnet", StringComparison.OrdinalIgnoreCase))
                {
                    arguments.Add(dll);
                }

                arguments.AddRange(startInfo.Arguments);
                return HostChildProcess.Start(new HostChildProcessStartInfo(harness, arguments)
                {
                    WorkingDirectory = startInfo.WorkingDirectory,
                    OwnProcessGroup = startInfo.OwnProcessGroup,
                });
            },
            errorLog,
            MacAppBundleUpdater.RealVolumeProbe.Instance,
            MacAppBundleUpdater.CodesignVerifier.Instance,
            CancellationToken.None);
        Console.WriteLine("RESULT helper-ready; this process exits like the GUI would, the helper swaps next");
        return 0;
    }

    private static int RunHelper(string[] args)
    {
        if (Environment.GetEnvironmentVariable("UPDATERLIVE_FAIL_LAUNCH") != "1")
        {
            return MacAppBundleUpdater.RunHelper(args);
        }

        return MacAppBundleUpdater.RunHelper(args, MacAppBundleUpdater.RealFileOperations.Instance, new FailingLaunch(),
            MacAppBundleUpdater.CodesignVerifier.Instance);
    }

    /// <summary>The real process queries; the first launch (of the new bundle) fails, the rollback's launch works.</summary>
    private sealed class FailingLaunch : IBundleProcessOperations
    {
        private readonly IBundleProcessOperations _real = MacAppBundleUpdater.RealProcessOperations.Instance;
        private bool _failed;

        public IReadOnlyList<int> ProcessesUnder(string bundlePath) => _real.ProcessesUnder(bundlePath);

        public bool Launch(string bundlePath, out string? error)
        {
            if (!_failed)
            {
                _failed = true;
                error = "injected: the new bundle does not start";
                return false;
            }

            error = null; // the rollback's relaunch of the old bundle is not performed: no app is started
            return true;
        }

        public void Sleep(TimeSpan duration) => _real.Sleep(duration);
    }
}
