// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Text;
using System.ComponentModel;
using System.Text.RegularExpressions;
using SharpEmu.GpuRemote;
using SharpEmu.Logging;

namespace SharpEmu.Application;

/// <summary>Why an update cannot be installed in place; the dialog shows <see cref="Key"/> and offers the download page.</summary>
public enum UpdateRefusal
{
    MissingDigest,
    UntrustedUrl,
    Translocated,
    ReadOnlyVolume,
    DiskImage,
    NotWritable,
    NotLooseInstall,
    InsufficientSpace,
    HostileArchive,
    SignatureMismatch,
    HelperFailed,
    InstalledSignatureInvalid,
}

/// <summary>An update that was refused before anything was replaced. The message says why.</summary>
public sealed class UpdateRefusedException(UpdateRefusal reason, string message, Exception? inner = null)
    : Exception(message, inner)
{
    public UpdateRefusal Reason { get; } = reason;

    public string Key => $"Updater.Refused.{Reason}";
}

/// <summary>The checks <see cref="MacAppBundleUpdater.CheckInstallable"/> asks of the file system; tests inject them.</summary>
public interface IMacVolumeProbe
{
    /// <summary>0 when the directory is writable by this user, else the errno of access(2) (EROFS, EACCES…).</summary>
    int WriteAccessError(string directory);

    /// <summary>True when the path lies on a mounted disk image.</summary>
    bool IsOnDiskImage(string path);

    long AvailableBytes(string directory);

    /// <summary>Null when the installed bundle passes <c>codesign --verify --deep --strict</c>, else codesign's message.</summary>
    string? InstalledSignatureError(string bundle);
}

/// <summary>Code-signature checks of a staged bundle; the real one runs codesign(1).</summary>
public interface IBundleSignatureVerifier
{
    /// <summary>Throws <see cref="UpdateRefusedException"/> unless <paramref name="candidate"/> verifies with
    /// <c>codesign --verify --deep --strict</c> and carries the same signing identity as <paramref name="installed"/>.</summary>
    void VerifySameIdentity(string installed, string candidate);
}

/// <summary>Directory moves the swap is built from; tests wrap the real one to inject failures.</summary>
public interface IBundleFileOperations
{
    /// <summary>Atomically exchanges two directories (renamex_np RENAME_SWAP). False with the errno when the volume
    /// cannot exchange; throws for any other failure.</summary>
    bool TryExchange(string first, string second, out int errno);

    void Move(string from, string to);

    void DeleteTree(string path);
}

/// <summary>Process queries and the relaunch; tests fake them so no app is started.</summary>
public interface IBundleProcessOperations
{
    /// <summary>The processes whose executable lies inside <paramref name="bundlePath"/>.</summary>
    IReadOnlyList<int> ProcessesUnder(string bundlePath);

    /// <summary>Starts the bundle through LaunchServices (open(1), never launchctl submit). False with a reason.</summary>
    bool Launch(string bundlePath, out string? error);

    void Sleep(TimeSpan duration);
}

public enum BundleSwapOutcome
{
    Installed,
    Aborted,
    RolledBack,
}

/// <param name="KeepStaging">True when the staging directory still holds the only copy of the old bundle.</param>
public sealed record BundleSwapResult(BundleSwapOutcome Outcome, string Message, bool KeepStaging = false);

/// <summary>
/// In-place update of a macOS <c>.app</c> bundle. The GUI downloads the app archive next to the installed bundle,
/// checks its SHA-256 against the GitHub API's digest, unpacks it with entry and symlink checks, verifies the code
/// signature and the signing identity, and starts a helper from a clone of the running bundle. The helper waits for
/// every process of the bundle (GUI, emulator, GPU host) to exit, exchanges the bundles atomically, starts the new one
/// and deletes the old one only after the new one has stayed up; otherwise it puts the old one back.
/// </summary>
public static class MacAppBundleUpdater
{
    public const string HelperMode = "bundle";
    public const string ReadyFileName = "helper.ready";
    public const string LogFileName = "update.log";
    public const string StagingMarker = ".update-";
    public const string OwnerFileName = "owner.pid";
    public const string KeepFileName = "KEEP-old-bundle-inside.txt";
    private const string QuarantineAttribute = "com.apple.quarantine";
    private const int RenameSwap = 0x2;
    private const int Enotsup = 45;
    private const int Einval = 22;
    private const int Enotty = 25;
    private const int Enoattr = 93;

    public static TimeSpan HelperReadyTimeout { get; set; } = TimeSpan.FromSeconds(60);

    /// <summary>The <c>.app</c> directory that contains <paramref name="baseDirectory"/>, or null.</summary>
    public static string? FindBundleRoot(string baseDirectory)
    {
        for (var directory = new DirectoryInfo(Path.GetFullPath(baseDirectory)); directory is not null; directory = directory.Parent)
        {
            if (directory.Name.Equals("Contents", StringComparison.Ordinal) &&
                directory.Parent is { } parent &&
                parent.Name.EndsWith(".app", StringComparison.OrdinalIgnoreCase))
            {
                return parent.FullName.TrimEnd('/');
            }
        }

        return null;
    }

    /// <summary>
    /// Null when the bundle at <paramref name="bundlePath"/> can be replaced in place; otherwise why not. App
    /// Translocation runs a quarantined app from a randomised read-only mount, so an update there would vanish.
    /// </summary>
    public static UpdateRefusedException? CheckInstallable(string bundlePath, IMacVolumeProbe probe, long requiredBytes = 0)
    {
        var full = Path.GetFullPath(bundlePath).TrimEnd('/');
        if (full.Contains("/AppTranslocation/", StringComparison.Ordinal))
        {
            return new UpdateRefusedException(UpdateRefusal.Translocated,
                $"SharpEmu runs under App Translocation ({full}); move SharpEmu.app to /Applications and open it from there.");
        }

        if (probe.IsOnDiskImage(full))
        {
            return new UpdateRefusedException(UpdateRefusal.DiskImage,
                $"SharpEmu runs from a disk image ({full}); copy SharpEmu.app to /Applications first.");
        }

        var parent = Path.GetDirectoryName(full)!;
        foreach (var directory in new[] { parent, full, Path.Combine(full, "Contents"), Path.Combine(full, "Contents", "MacOS") })
        {
            var error = probe.WriteAccessError(directory);
            if (error == 30) // EROFS
            {
                return new UpdateRefusedException(UpdateRefusal.ReadOnlyVolume,
                    $"{directory} is on a read-only volume.");
            }

            if (error != 0)
            {
                return new UpdateRefusedException(UpdateRefusal.NotWritable,
                    $"{directory} is not writable by this user (errno {error}).");
            }
        }

        if (probe.InstalledSignatureError(full) is { } signatureError)
        {
            return new UpdateRefusedException(UpdateRefusal.InstalledSignatureInvalid,
                $"The installed bundle does not pass codesign --verify --deep --strict: {signatureError}");
        }

        if (requiredBytes > 0 && probe.AvailableBytes(parent) < requiredBytes)
        {
            return new UpdateRefusedException(UpdateRefusal.InsufficientSpace,
                $"{parent} has less than {requiredBytes / (1024 * 1024)} MiB free for the update.");
        }

        return null;
    }

    /// <summary>
    /// Downloads, verifies and stages the update, then starts the helper. Returns once the helper is waiting for
    /// this process to exit; the caller then closes the application.
    /// </summary>
    public static Task StartAsync(Updater.UpdateInfo update, IProgress<int>? progress, CancellationToken cancellationToken)
    {
        var bundle = FindBundleRoot(AppContext.BaseDirectory)
            ?? throw new InvalidOperationException("SharpEmu is not running from an app bundle.");
        return StageAndStartHelperAsync(
            bundle,
            update.Size * 6, // zip + unpacked bundle + a full copy for the helper where clonefile is unavailable
            archive => Updater.DownloadVerifiedAsync(update, archive, progress, cancellationToken),
            HostChildProcess.Start,
            SharpEmuPaths.UserPath("update-error.log"),
            RealVolumeProbe.Instance,
            CodesignVerifier.Instance,
            cancellationToken);
    }

    /// <summary>
    /// The GUI half: stage the update next to <paramref name="bundle"/>, clone the running bundle, start the helper
    /// and wait until it reports ready. Everything is removed again if any step fails; the helper is killed if it
    /// started but never reported ready.
    /// </summary>
    public static async Task StageAndStartHelperAsync(
        string bundle,
        long requiredBytes,
        Func<string, Task> download,
        Func<HostChildProcessStartInfo, HostChildProcess> startHelper,
        string errorLog,
        IMacVolumeProbe probe,
        IBundleSignatureVerifier verifier,
        CancellationToken cancellationToken)
    {
        if (CheckInstallable(bundle, probe, requiredBytes) is { } refusal)
        {
            throw refusal;
        }

        var parent = Path.GetDirectoryName(bundle)!;
        RemoveStaleStaging(parent, Path.GetFileName(bundle));
        var staging = Path.Combine(parent, $".{Path.GetFileName(bundle)}{StagingMarker}{Guid.NewGuid():N}");
        var started = false;
        HostChildProcess? helper = null;
        try
        {
            Directory.CreateDirectory(staging);
            File.WriteAllText(Path.Combine(staging, OwnerFileName), Environment.ProcessId.ToString(System.Globalization.CultureInfo.InvariantCulture));
            var archive = Path.Combine(staging, "update.zip");
            await download(archive);
            cancellationToken.ThrowIfCancellationRequested();
            StageBundle(archive, staging, bundle, verifier);
            File.Delete(archive);

            var helperBundle = Path.Combine(staging, "helper", Path.GetFileName(bundle));
            CloneRunningBundle(bundle, helperBundle);
            var helperExecutable = Path.Combine(helperBundle, "Contents", "MacOS", "SharpEmu");
            if (!File.Exists(helperExecutable))
            {
                throw new UpdateRefusedException(UpdateRefusal.HelperFailed,
                    "The installed bundle has no Contents/MacOS/SharpEmu to run the update helper from.");
            }

            // posix_spawn on macOS (HostChildProcess): the GUI may be the x86-64 process, where a fork under Rosetta
            // makes a GC stall likelier. Same process group, stdio and working directory as Process.Start gave.
            var start = new HostChildProcessStartInfo(helperExecutable,
                HelperArguments(Environment.ProcessId, staging, bundle, errorLog))
            {
                WorkingDirectory = staging,
                OwnProcessGroup = false,
            };

            helper = startHelper(start);
            var ready = Path.Combine(staging, ReadyFileName);
            var deadline = DateTime.UtcNow + HelperReadyTimeout;
            while (!File.Exists(ready))
            {
                if (helper.HasExited || DateTime.UtcNow > deadline)
                {
                    var log = Path.Combine(staging, LogFileName);
                    throw new UpdateRefusedException(UpdateRefusal.HelperFailed,
                        "The update helper did not start: " +
                        (File.Exists(log) ? File.ReadAllText(log).Trim() : helper.HasExited ? $"exit code {helper.ExitCode}" : "timed out"));
                }

                await Task.Delay(100, cancellationToken);
            }

            started = true;
        }
        finally
        {
            if (!started)
            {
                try
                {
                    if (helper is { HasExited: false })
                    {
                        helper.Kill(); // never leave a helper that could still swap after the staging is gone; reaps it
                        helper.WaitForExit(TimeSpan.FromSeconds(5));
                    }
                }
                catch (Exception exception) when (exception is InvalidOperationException or Win32Exception)
                {
                }

                TryDeleteTree(staging);
            }

            helper?.Dispose();
        }
    }

    public static IReadOnlyList<string> HelperArguments(int pid, string staging, string installPath, string errorLog) =>
        [Updater.ApplyArgument, HelperMode, pid.ToString(System.Globalization.CultureInfo.InvariantCulture), staging, installPath, errorLog];

    /// <summary>
    /// Unpacks <paramref name="archive"/> into <c>staging/new</c> and returns the staged bundle. Refuses archives with
    /// entries or symlinks that leave the bundle, any second top-level item, a broken signature or another signing
    /// identity. Quarantine is removed from the staged copy only after every check passed.
    /// </summary>
    public static string StageBundle(string archive, string staging, string installedBundle, IBundleSignatureVerifier verifier)
    {
        var topLevel = ValidateArchive(archive);
        var extractRoot = Path.Combine(staging, "new");
        Directory.CreateDirectory(extractRoot);
        var (exit, _, error) = RunTool("/usr/bin/ditto", "-x", "-k", archive, extractRoot);
        if (exit != 0)
        {
            // Usually space or permissions; a hostile entry was already refused by ValidateArchive.
            throw new IOException($"ditto could not unpack the update: {error.Trim()}");
        }

        var staged = ValidateExtractedTree(extractRoot, topLevel);
        verifier.VerifySameIdentity(installedBundle, staged);
        RemoveQuarantine(staged);
        return staged;
    }

    /// <summary>Checks every entry name and symlink of a zip before anything is unpacked; returns the bundle name.</summary>
    public static string ValidateArchive(string archive)
    {
        using var zip = ZipFile.OpenRead(archive);
        // ditto stores extended attributes as AppleDouble "._name" entries next to each item; the bundle's own would be
        // "._<Name>.app" beside it, which ditto -x applies instead of writing a file.
        var top = zip.Entries.Select(entry => entry.FullName.Split('/')[0]).FirstOrDefault(name => !name.StartsWith("._", StringComparison.Ordinal));
        foreach (var entry in zip.Entries)
        {
            var name = entry.FullName;
            if (name.Length == 0 || name.Contains('\0') || name.Contains('\\') || name.StartsWith('/'))
            {
                throw Hostile($"entry '{name}' has an absolute or malformed path");
            }

            var segments = name.TrimEnd('/').Split('/');
            if (segments.Any(segment => segment is "" or "." or ".."))
            {
                throw Hostile($"entry '{name}' leaves its directory");
            }

            var type = (entry.ExternalAttributes >> 16) & 0xF000;
            if (segments.Length == 1 && top is not null && segments[0] == "._" + top && type is 0 or 0x8000)
            {
                continue;
            }

            if (!string.Equals(top, segments[0], StringComparison.Ordinal) || top is null ||
                !top.EndsWith(".app", StringComparison.OrdinalIgnoreCase))
            {
                throw Hostile($"entry '{name}' is outside the single top-level .app bundle '{top}'");
            }

            if (type == 0xA000)
            {
                using var stream = entry.Open();
                using var reader = new StreamReader(stream, Encoding.UTF8);
                var target = reader.ReadToEnd();
                if (!LinkStaysInside(segments[..^1], target))
                {
                    throw Hostile($"symlink '{name}' points outside the bundle ('{target}')");
                }
            }
            else if (type is not (0 or 0x8000 or 0x4000))
            {
                throw Hostile($"entry '{name}' is a device, socket or pipe (mode {type:x})");
            }
        }

        return top ?? throw Hostile("the archive is empty");
    }

    /// <summary>Re-checks the unpacked tree: one real .app directory, every symlink resolving inside it.</summary>
    public static string ValidateExtractedTree(string extractRoot, string expectedTopLevel)
    {
        var entries = new DirectoryInfo(extractRoot).GetFileSystemInfos("*", new EnumerationOptions { AttributesToSkip = 0 });
        if (entries.Length != 1 || entries[0].Name != expectedTopLevel || entries[0] is not DirectoryInfo bundle || bundle.LinkTarget is not null)
        {
            throw Hostile($"the archive did not unpack to exactly one {expectedTopLevel} directory");
        }

        var root = bundle.FullName.TrimEnd('/');
        var pending = new Stack<DirectoryInfo>([bundle]);
        while (pending.Count > 0)
        {
            foreach (var item in pending.Pop().GetFileSystemInfos("*", new EnumerationOptions { AttributesToSkip = 0 }))
            {
                if (item.LinkTarget is { } target)
                {
                    var resolved = Path.GetFullPath(target, Path.GetDirectoryName(item.FullName)!);
                    if (Path.IsPathRooted(target) || !resolved.StartsWith(root + "/", StringComparison.Ordinal) ||
                        RealPath(item.FullName) is not { } real || !real.StartsWith(RealPath(root) + "/", StringComparison.Ordinal))
                    {
                        // The text check misses chains like "up/../.." through another link; realpath(3) resolves them
                        // (and refuses dangling links).
                        throw Hostile($"symlink '{item.FullName}' points outside the bundle ('{target}')");
                    }
                }
                else if (item is DirectoryInfo directory)
                {
                    pending.Push(directory);
                }
            }
        }

        if (!File.Exists(Path.Combine(root, "Contents", "Info.plist")))
        {
            throw Hostile($"{expectedTopLevel} has no Contents/Info.plist");
        }

        return root;
    }

    /// <summary>
    /// The helper's work, run from the clone after the GUI started it. Waits for the bundle's processes to exit,
    /// swaps, relaunches, and rolls back on failure. Never leaves a partial bundle at <paramref name="installPath"/>.
    /// </summary>
    public static BundleSwapResult Swap(
        string installPath,
        string stagedBundle,
        string backupDirectory,
        IBundleFileOperations files,
        IBundleProcessOperations processes,
        Action<string> log,
        Action? beforeSwap = null,
        TimeSpan? exitTimeout = null,
        TimeSpan? startTimeout = null,
        TimeSpan? stableTime = null)
    {
        var poll = TimeSpan.FromMilliseconds(250);
        if (!WaitUntil(() => processes.ProcessesUnder(installPath).Count == 0, exitTimeout ?? TimeSpan.FromSeconds(120), poll, processes))
        {
            var left = string.Join(", ", processes.ProcessesUnder(installPath));
            return new(BundleSwapOutcome.Aborted, $"SharpEmu processes are still running from {installPath} (pid {left}); nothing was changed.");
        }

        try
        {
            beforeSwap?.Invoke();
        }
        catch (Exception exception)
        {
            return new(BundleSwapOutcome.Aborted, $"The staged update failed its final check; nothing was changed: {exception.Message}");
        }

        string backup;
        var exchanged = false;
        try
        {
            if (files.TryExchange(stagedBundle, installPath, out var errno))
            {
                exchanged = true;
                backup = stagedBundle;
                log($"Exchanged {installPath} with the staged bundle; the old bundle is kept at {backup}.");
            }
            else if (errno is Enotsup or Einval or Enotty)
            {
                // The volume cannot exchange (not APFS/HFS+). Two renames: the install path is briefly absent but
                // never holds a partial bundle.
                log($"The volume cannot exchange directories atomically (errno {errno}); moving the bundles one at a time.");
                Directory.CreateDirectory(backupDirectory);
                backup = Path.Combine(backupDirectory, Path.GetFileName(installPath));
                files.Move(installPath, backup);
                try
                {
                    files.Move(stagedBundle, installPath);
                }
                catch (Exception moveError)
                {
                    try
                    {
                        files.Move(backup, installPath);
                    }
                    catch (Exception restoreError)
                    {
                        return new(BundleSwapOutcome.RolledBack,
                            $"Installing the new bundle failed ({moveError.Message}) and restoring the old one failed: {restoreError.Message}. The old bundle is at {backup}.",
                            KeepStaging: true);
                    }

                    return new(BundleSwapOutcome.RolledBack, $"Installing the new bundle failed and the old one was restored: {moveError.Message}");
                }
            }
            else
            {
                return new(BundleSwapOutcome.Aborted, $"The bundles could not be exchanged (errno {errno}); nothing was changed.");
            }
        }
        catch (Exception exception)
        {
            return new(BundleSwapOutcome.Aborted, $"The bundles could not be exchanged; nothing was changed: {exception.Message}");
        }

        if (StartedAndStayedUp(installPath, processes, startTimeout ?? TimeSpan.FromSeconds(30), stableTime ?? TimeSpan.FromSeconds(5), poll, out var reason))
        {
            try
            {
                files.DeleteTree(backup);
            }
            catch (Exception exception)
            {
                log($"The new version runs, but the old bundle at {backup} could not be deleted: {exception.Message}");
            }

            return new(BundleSwapOutcome.Installed, $"Updated {installPath}.");
        }

        log($"The new version did not start: {reason}. Restoring the old bundle.");
        WaitUntil(() => processes.ProcessesUnder(installPath).Count == 0, TimeSpan.FromSeconds(30), poll, processes);
        try
        {
            if (exchanged)
            {
                if (!files.TryExchange(backup, installPath, out var errno))
                {
                    throw new IOException($"exchange back failed with errno {errno}");
                }

                files.DeleteTree(backup);
            }
            else
            {
                var failed = backup + ".failed";
                files.Move(installPath, failed);
                files.Move(backup, installPath);
                files.DeleteTree(failed);
            }
        }
        catch (Exception exception)
        {
            return new(BundleSwapOutcome.RolledBack,
                $"The new version did not start ({reason}) and restoring the old bundle failed: {exception.Message}. The old bundle is at {backup}.",
                KeepStaging: true);
        }

        processes.Launch(installPath, out _);
        return new(BundleSwapOutcome.RolledBack, $"The new version did not start ({reason}); the previous version was restored.");
    }

    /// <summary>Entry point of the helper: <c>--sharpemu-apply-update bundle &lt;pid&gt; &lt;staging&gt; &lt;install&gt; &lt;error log&gt;</c>.</summary>
    public static int RunHelper(string[] args) =>
        RunHelper(args, RealFileOperations.Instance, RealProcessOperations.Instance, CodesignVerifier.Instance);

    /// <summary><see cref="RunHelper(string[])"/> with injected operations, for the end-to-end test.</summary>
    public static int RunHelper(string[] args, IBundleFileOperations files, IBundleProcessOperations processes,
        IBundleSignatureVerifier verifier, TimeSpan? stableTime = null)
    {
        if (args.Length != 6 || !int.TryParse(args[2], out var guiPid))
        {
            return 2;
        }

        var staging = Path.GetFullPath(args[3]).TrimEnd('/');
        var install = Path.GetFullPath(args[4]).TrimEnd('/');
        var errorLog = args[5];
        var logPath = Path.Combine(staging, LogFileName);
        void Log(string line)
        {
            if (!Directory.Exists(staging))
            {
                return;
            }

            try
            {
                File.AppendAllText(logPath, $"{DateTimeOffset.Now:O} {line}{Environment.NewLine}");
            }
            catch (IOException)
            {
            }
        }

        string message;
        var exitCode = 1;
        // Until the arguments name a sibling update directory, nothing in them is deleted.
        var keepStaging = true;
        try
        {
            var expectedPrefix = $".{Path.GetFileName(install)}{StagingMarker}";
            if (!string.Equals(Path.GetDirectoryName(staging), Path.GetDirectoryName(install), StringComparison.Ordinal) ||
                !Path.GetFileName(staging).StartsWith(expectedPrefix, StringComparison.Ordinal))
            {
                throw new InvalidOperationException($"Staging directory {staging} is not a sibling update directory of {install}.");
            }

            keepStaging = false;
            if (!install.EndsWith(".app", StringComparison.OrdinalIgnoreCase) ||
                new DirectoryInfo(install).LinkTarget is not null ||
                !File.Exists(Path.Combine(install, "Contents", "Info.plist")))
            {
                throw new InvalidOperationException($"{install} is not an app bundle.");
            }

            var staged = Directory.GetDirectories(Path.Combine(staging, "new"), "*.app").SingleOrDefault()
                ?? throw new InvalidOperationException("The staging directory holds no staged bundle.");
            if (new DirectoryInfo(staged).LinkTarget is not null)
            {
                throw new InvalidOperationException($"The staged bundle {staged} is a symlink.");
            }
            File.WriteAllText(Path.Combine(staging, ReadyFileName), Environment.ProcessId.ToString(System.Globalization.CultureInfo.InvariantCulture));
            Log($"Helper {Environment.ProcessId} waiting for pid {guiPid} and every process of {install} to exit.");

            WaitUntil(() => !RealProcessOperations.IsAlive(guiPid), TimeSpan.FromSeconds(120), TimeSpan.FromMilliseconds(250), processes);
            var result = Swap(install, staged, Path.Combine(staging, "old"), files, processes, Log,
                beforeSwap: () => verifier.VerifySameIdentity(install, staged), stableTime: stableTime);
            message = result.Message;
            keepStaging = result.KeepStaging;
            exitCode = result.Outcome == BundleSwapOutcome.Installed ? 0 : 1;
        }
        catch (Exception exception)
        {
            message = $"The update helper failed; nothing was changed: {exception.Message}";
        }

        Log(message);
        if (exitCode != 0)
        {
            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(errorLog)!);
                File.WriteAllText(errorLog, message);
            }
            catch (Exception)
            {
                // The staging log keeps the message too.
            }
        }

        if (!keepStaging)
        {
            TryDeleteTree(staging);
        }
        else if (Directory.Exists(staging) && Path.GetFileName(staging).Contains(StagingMarker, StringComparison.Ordinal))
        {
            try
            {
                File.WriteAllText(Path.Combine(staging, KeepFileName), message);
            }
            catch (IOException)
            {
            }
        }

        return exitCode;
    }

    private static bool StartedAndStayedUp(string installPath, IBundleProcessOperations processes, TimeSpan startTimeout,
        TimeSpan stableTime, TimeSpan poll, out string reason)
    {
        if (!processes.Launch(installPath, out var error))
        {
            reason = $"open failed: {error}";
            return false;
        }

        if (!WaitUntil(() => processes.ProcessesUnder(installPath).Count > 0, startTimeout, poll, processes))
        {
            reason = $"no process of the new version appeared within {startTimeout.TotalSeconds:0} s";
            return false;
        }

        processes.Sleep(stableTime);
        if (processes.ProcessesUnder(installPath).Count == 0)
        {
            reason = $"the new version exited within {stableTime.TotalSeconds:0} s of starting";
            return false;
        }

        reason = string.Empty;
        return true;
    }

    private static bool WaitUntil(Func<bool> condition, TimeSpan timeout, TimeSpan poll, IBundleProcessOperations processes)
    {
        var waited = TimeSpan.Zero;
        while (!condition())
        {
            if (waited >= timeout)
            {
                return false;
            }

            processes.Sleep(poll);
            waited += poll;
        }

        return true;
    }

    private static bool LinkStaysInside(string[] linkDirectory, string target)
    {
        if (target.Length == 0 || target.StartsWith('/') || target.Contains('\0'))
        {
            return false;
        }

        var stack = new List<string>(linkDirectory);
        foreach (var segment in target.Split('/'))
        {
            if (segment is "" or ".")
            {
                continue;
            }

            if (segment == "..")
            {
                if (stack.Count <= 1)
                {
                    return false; // would leave the top-level bundle directory
                }

                stack.RemoveAt(stack.Count - 1);
            }
            else
            {
                stack.Add(segment);
            }
        }

        return stack.Count >= 1;
    }

    private static UpdateRefusedException Hostile(string detail) =>
        new(UpdateRefusal.HostileArchive, $"The update archive was refused: {detail}.");

    /// <summary>A copy-on-write clone (APFS), else a full ditto copy, of the running bundle to run the helper from.</summary>
    public static void CloneRunningBundle(string bundle, string destination)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(destination)!);
        if (clonefile(bundle, destination, 0) != 0)
        {
            var errno = Marshal.GetLastPInvokeError();
            Console.Error.WriteLine($"[UPDATER][INFO] clonefile failed (errno {errno}); copying the bundle for the update helper instead.");
            var (exit, _, error) = RunTool("/usr/bin/ditto", bundle, destination);
            if (exit != 0)
            {
                throw new UpdateRefusedException(UpdateRefusal.HelperFailed, $"The update helper could not be prepared: {error.Trim()}");
            }
        }

        // The clone is the code that is running now; its quarantine flag only matters for a first launch, which the
        // user has already approved. Verify it before clearing it so a tampered copy is never released.
        var (verifyExit, _, verifyError) = RunTool("/usr/bin/codesign", "--verify", "--deep", "--strict", destination);
        if (verifyExit != 0)
        {
            throw new UpdateRefusedException(UpdateRefusal.InstalledSignatureInvalid,
                $"The copy of the installed bundle does not verify: {verifyError.Trim()}");
        }

        RemoveQuarantine(destination);
    }

    /// <summary>Clears com.apple.quarantine from a tree. Only called on trees whose digest and signature were verified.</summary>
    public static void RemoveQuarantine(string root)
    {
        void Clear(string path)
        {
            if (removexattr(path, QuarantineAttribute, 1 /* XATTR_NOFOLLOW */) != 0)
            {
                var errno = Marshal.GetLastPInvokeError();
                if (errno != Enoattr)
                {
                    throw new IOException($"Could not clear the quarantine attribute of {path} (errno {errno}).");
                }
            }
        }

        Clear(root);
        foreach (var path in Directory.EnumerateFileSystemEntries(root, "*",
            new EnumerationOptions { RecurseSubdirectories = true, AttributesToSkip = 0 }))
        {
            Clear(path);
        }
    }

    /// <summary>
    /// Deletes update directories next to the bundle that no live GUI or helper owns. A directory marked as holding
    /// the only copy of an old bundle (a failed restore) is kept and reported.
    /// </summary>
    public static void RemoveStaleStaging(string parent, string bundleName)
    {
        foreach (var directory in Directory.EnumerateDirectories(parent, $".{bundleName}{StagingMarker}*",
            new EnumerationOptions { AttributesToSkip = 0 }))
        {
            if (File.Exists(Path.Combine(directory, KeepFileName)))
            {
                Console.Error.WriteLine($"[UPDATER][WARN] {directory} holds the previous bundle from a failed restore; left in place.");
                continue;
            }

            if (OwnedByLiveProcess(Path.Combine(directory, ReadyFileName)) || OwnedByLiveProcess(Path.Combine(directory, OwnerFileName)))
            {
                continue; // a GUI is still downloading there, or a helper is still working
            }

            Console.Error.WriteLine($"[UPDATER][INFO] Removing the leftover update directory {directory}.");
            TryDeleteTree(directory);
        }
    }

    private static bool OwnedByLiveProcess(string pidFile)
    {
        try
        {
            return File.Exists(pidFile) && int.TryParse(File.ReadAllText(pidFile), out var pid) &&
                   pid != Environment.ProcessId && RealProcessOperations.IsAlive(pid);
        }
        catch (IOException)
        {
            return true;
        }
    }

    private static string? RealPath(string path)
    {
        var result = realpath(path, IntPtr.Zero);
        if (result == IntPtr.Zero)
        {
            return null;
        }

        try
        {
            return Marshal.PtrToStringUTF8(result);
        }
        finally
        {
            free(result);
        }
    }

    /// <summary>How long <see cref="RunTool(string, string[])"/> lets a tool run.</summary>
    private static readonly TimeSpan ToolTimeout = TimeSpan.FromMinutes(5);

    /// <summary>
    /// Runs <paramref name="file"/> to completion (five minutes at most) and returns its exit code, stdout and stderr. On
    /// macOS through <see cref="HostChildProcess"/> (posix_spawn): the update helper is the x86-64 binary, where a
    /// fork under Rosetta makes a GC stall likelier, and a stall mid-swap could leave a half-installed app.
    /// </summary>
    public static (int ExitCode, string Output, string Error) RunTool(string file, params string[] arguments) =>
        RunTool(ToolTimeout, file, arguments);

    /// <summary>
    /// As <see cref="RunTool(string, string[])"/>, killing the tool after <paramref name="timeout"/>: a per-call
    /// deadline (tests shorten it) rather than a shared setting other callers would see.
    /// </summary>
    public static (int ExitCode, string Output, string Error) RunTool(TimeSpan timeout, string file, params string[] arguments)
    {
        if (OperatingSystem.IsMacOS())
        {
            using var child = HostChildProcess.Start(new HostChildProcessStartInfo(file, arguments)
            {
                CaptureOutput = true,
                SeparateStandardError = true,
                OwnProcessGroup = false,
            });
            if (!child.WaitForExit(timeout))
            {
                child.Kill();
                throw new TimeoutException($"{file} did not finish within {timeout.TotalMinutes:0.#} minutes.");
            }

            return (child.ExitCode, child.ReadOutput(), child.ReadError());
        }

        var start = new ProcessStartInfo(file)
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        foreach (var argument in arguments)
        {
            start.ArgumentList.Add(argument);
        }

        using var process = Process.Start(start) ?? throw new InvalidOperationException($"{file} could not be started.");
        var output = process.StandardOutput.ReadToEndAsync();
        var error = process.StandardError.ReadToEndAsync();
        if (!process.WaitForExit(timeout))
        {
            process.Kill();
            throw new TimeoutException($"{file} did not finish within {timeout.TotalMinutes:0.#} minutes.");
        }

        return (process.ExitCode, output.Result, error.Result);
    }

    private static void TryDeleteTree(string path)
    {
        try
        {
            if (Directory.Exists(path))
            {
                Directory.Delete(path, recursive: true);
            }
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine($"[UPDATER][WARN] Could not delete {path}: {exception.Message}");
        }
    }

    [DllImport("libSystem.dylib", SetLastError = true)]
    private static extern int clonefile(string source, string destination, uint flags);

    [DllImport("libSystem.dylib", SetLastError = true)]
    private static extern int renamex_np(string from, string to, uint flags);

    [DllImport("libSystem.dylib", SetLastError = true)]
    private static extern int removexattr(string path, string name, int options);

    [DllImport("libSystem.dylib", SetLastError = true)]
    private static extern int access(string path, int mode);

    [DllImport("libSystem.dylib", SetLastError = true)]
    private static extern int proc_listallpids(int[]? buffer, int bufferSize);

    [DllImport("libSystem.dylib", SetLastError = true)]
    private static extern int proc_pidpath(int pid, byte[] buffer, uint bufferSize);

    [DllImport("libSystem.dylib", SetLastError = true)]
    private static extern int kill(int pid, int signal);

    [DllImport("libSystem.dylib", SetLastError = true)]
    private static extern IntPtr realpath(string path, IntPtr resolved);

    [DllImport("libSystem.dylib")]
    private static extern void free(IntPtr pointer);

    public sealed class RealVolumeProbe : IMacVolumeProbe
    {
        public static readonly RealVolumeProbe Instance = new();

        private static readonly Regex MountPointPattern =
            new(@"<key>mount-point</key>\s*<string>([^<]+)</string>", RegexOptions.CultureInvariant);

        public int WriteAccessError(string directory) =>
            access(directory, 2 /* W_OK */) == 0 ? 0 : Marshal.GetLastPInvokeError();

        public bool IsOnDiskImage(string path)
        {
            var (exit, output, error) = RunTool("/usr/bin/hdiutil", "info", "-plist");
            if (exit != 0)
            {
                throw new UpdateRefusedException(UpdateRefusal.DiskImage,
                    $"Could not tell whether SharpEmu runs from a disk image (hdiutil info failed: {error.Trim()}).");
            }

            return MountPointPattern.Matches(output)
                .Select(match => System.Net.WebUtility.HtmlDecode(match.Groups[1].Value).TrimEnd('/'))
                .Any(mount => path.StartsWith(mount + "/", StringComparison.Ordinal));
        }

        public long AvailableBytes(string directory) => new DriveInfo(directory).AvailableFreeSpace;

        public string? InstalledSignatureError(string bundle)
        {
            var (exit, _, error) = RunTool("/usr/bin/codesign", "--verify", "--deep", "--strict", bundle);
            return exit == 0 ? null : error.Trim();
        }
    }

    public sealed class RealFileOperations : IBundleFileOperations
    {
        public static readonly RealFileOperations Instance = new();

        public bool TryExchange(string first, string second, out int errno)
        {
            if (renamex_np(first, second, RenameSwap) == 0)
            {
                errno = 0;
                return true;
            }

            errno = Marshal.GetLastPInvokeError();
            return false;
        }

        public void Move(string from, string to) => Directory.Move(from, to);

        public void DeleteTree(string path)
        {
            if (Directory.Exists(path))
            {
                Directory.Delete(path, recursive: true);
            }
        }
    }

    public sealed class RealProcessOperations : IBundleProcessOperations
    {
        public static readonly RealProcessOperations Instance = new();

        public static bool IsAlive(int pid) => kill(pid, 0) == 0 || Marshal.GetLastPInvokeError() == 1 /* EPERM */;

        public IReadOnlyList<int> ProcessesUnder(string bundlePath)
        {
            var prefix = Path.GetFullPath(bundlePath).TrimEnd('/') + "/";
            var count = proc_listallpids(null, 0);
            var pids = new int[Math.Max(count, 0) * 2 + 256];
            count = proc_listallpids(pids, pids.Length * sizeof(int));
            if (count <= 0 || count >= pids.Length)
            {
                // Not knowing what runs must never read as "nothing runs": that would swap under a live process.
                throw new IOException($"proc_listallpids failed (returned {count}, errno {Marshal.GetLastPInvokeError()}).");
            }

            var path = new byte[4096];
            var result = new List<int>();
            for (var i = 0; i < count; i++)
            {
                if (pids[i] <= 0 || pids[i] == Environment.ProcessId)
                {
                    continue;
                }

                var length = proc_pidpath(pids[i], path, (uint)path.Length);
                if (length > 0 && Encoding.UTF8.GetString(path, 0, length).StartsWith(prefix, StringComparison.Ordinal))
                {
                    result.Add(pids[i]);
                }
            }

            return result;
        }

        public bool Launch(string bundlePath, out string? error)
        {
            var (exit, _, stderr) = RunTool("/usr/bin/open", bundlePath);
            error = exit == 0 ? null : stderr.Trim();
            return exit == 0;
        }

        public void Sleep(TimeSpan duration) => Thread.Sleep(duration);
    }

    /// <summary>
    /// codesign(1) checks. A Developer ID build must satisfy the installed bundle's designated requirement (same Team
    /// ID). An ad-hoc build (what CI produces today) can only be matched by "also ad-hoc, same identifier": the
    /// signature then proves the bundle is intact and sealed, not who built it; the SHA-256 from the GitHub API over
    /// HTTPS is what ties it to this repository's release.
    /// </summary>
    public sealed class CodesignVerifier : IBundleSignatureVerifier
    {
        public static readonly CodesignVerifier Instance = new();

        public void VerifySameIdentity(string installed, string candidate)
        {
            var (verifyExit, _, verifyError) = RunTool("/usr/bin/codesign", "--verify", "--deep", "--strict", candidate);
            if (verifyExit != 0)
            {
                throw Mismatch($"the new bundle's signature does not verify: {verifyError.Trim()}");
            }

            var current = ReadIdentity(installed);
            var next = ReadIdentity(candidate);
            if (current.TeamId is not null)
            {
                if (current.Requirement is null)
                {
                    throw Mismatch($"the installed bundle's designated requirement could not be read");
                }

                var (exit, _, error) = RunTool("/usr/bin/codesign", "--verify", "--deep", "--strict",
                    $"-R={current.Requirement}", candidate);
                if (exit != 0 || next.TeamId != current.TeamId)
                {
                    throw Mismatch($"the new bundle is not signed by team {current.TeamId} ({error.Trim()})");
                }

                return;
            }

            if (!current.AdHoc)
            {
                throw Mismatch("the installed bundle has neither a team identity nor an ad-hoc signature");
            }

            if (!next.AdHoc || next.TeamId is not null || !string.Equals(next.Identifier, current.Identifier, StringComparison.Ordinal))
            {
                throw Mismatch($"the new bundle is signed as '{next.Identifier}' (ad-hoc: {next.AdHoc}, team: {next.TeamId ?? "none"}), " +
                    $"the installed one as '{current.Identifier}' (ad-hoc)");
            }
        }

        /// <param name="Requirement">The designated requirement text, as codesign -d -r- prints it after "designated => ".</param>
        public sealed record SigningIdentity(string? Identifier, string? TeamId, bool AdHoc, string? Requirement);

        /// <summary>True when <paramref name="candidate"/> satisfies <paramref name="requirement"/>. codesign reads
        /// "-R=&lt;text&gt;" as the requirement text "&lt;text&gt;" (an option value starting with "=" is source, not a file).</summary>
        public static bool Satisfies(string candidate, string requirement) =>
            RunTool("/usr/bin/codesign", "--verify", "--strict", $"-R={requirement}", candidate).ExitCode == 0;

        public static SigningIdentity ReadIdentity(string bundle)
        {
            var (exit, _, details) = RunTool("/usr/bin/codesign", "-d", "--verbose=2", bundle);
            if (exit != 0)
            {
                throw Mismatch($"{bundle} is not signed: {details.Trim()}");
            }

            string? Field(string name) => details.Split('\n')
                .Select(line => line.Trim())
                .FirstOrDefault(line => line.StartsWith(name + "=", StringComparison.Ordinal))?[(name.Length + 1)..];

            var team = Field("TeamIdentifier");
            var (_, requirementText, _) = RunTool("/usr/bin/codesign", "-d", "-r-", bundle);
            // An implicit requirement (what most signers produce, and every ad-hoc signature) prints commented out.
            var requirement = requirementText.Split('\n')
                .Select(line => line.Trim().TrimStart('#').TrimStart())
                .FirstOrDefault(line => line.StartsWith("designated => ", StringComparison.Ordinal))?["designated => ".Length..];
            return new SigningIdentity(
                Field("Identifier"),
                team is null or "not set" ? null : team,
                string.Equals(Field("Signature"), "adhoc", StringComparison.Ordinal),
                requirement);
        }

        private static UpdateRefusedException Mismatch(string detail) =>
            new(UpdateRefusal.SignatureMismatch, $"The update was refused: {detail}.");
    }
}
