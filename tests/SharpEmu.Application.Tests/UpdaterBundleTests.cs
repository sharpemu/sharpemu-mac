// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Formats.Tar;
using System.IO.Compression;
using System.Net;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using SharpEmu.GpuRemote;
using Xunit;

namespace SharpEmu.Application.Tests;

/// <summary>
/// The macOS in-place update: refusals, archive checks, signature identity, the swap with injected failures, the
/// download's digest and host pinning, and an end-to-end update of a throwaway bundle from a local archive.
/// Bundles here are real: /usr/bin/true as the executable, ad-hoc signed with codesign, packed with ditto.
/// </summary>
public sealed class UpdaterBundleTests : IDisposable
{
    private const string BundleId = "io.github.sharpemu.updatetest";
    private readonly string _root = Path.Combine(Path.GetTempPath(), "sharpemu-update-tests", Guid.NewGuid().ToString("N"));

    public UpdaterBundleTests() => Directory.CreateDirectory(_root);

    public void Dispose()
    {
        try
        {
            Directory.Delete(_root, recursive: true);
        }
        catch (IOException)
        {
        }
    }

    // ---- stream choice -------------------------------------------------------------------------------------------

    [Theory]
    [InlineData(true, Architecture.Arm64, "osx-x64-app", ".zip")]   // bundle: GUI host runs as arm64
    [InlineData(true, Architecture.X64, "osx-x64-app", ".zip")]
    [InlineData(false, Architecture.Arm64, "osx-x64", ".tar.gz")]  // loose tarball install
    public void MacStreamFollowsHowTheAppRuns(bool inBundle, Architecture architecture, string rid, string extension)
    {
        var platform = Updater.SelectPlatform(isMacOS: true, isWindows: false, isLinux: false, architecture, inBundle);

        Assert.NotNull(platform);
        Assert.Equal(rid, platform.Rid);
        Assert.Equal(extension, platform.Extension);
        Assert.Equal(inBundle, platform.AppBundle);
    }

    /// <summary>It must never replace itself with the build that needs Rosetta.</summary>
    [Theory]
    [InlineData(true, "osx-arm64-app", ".zip")]
    [InlineData(false, "osx-arm64", ".tar.gz")]
    public void TheNativeEmulatorHasStreamsOfItsOwn(bool inBundle, string rid, string extension)
    {
        var platform = Updater.SelectPlatform(true, false, false, Architecture.Arm64, inBundle, translatesGuestCode: true);

        Assert.Equal((rid, extension, inBundle), (platform!.Rid, platform.Extension, platform.AppBundle));
    }

    [Fact]
    public void OtherPlatformsStillNeedAnX64Process()
    {
        Assert.Null(Updater.SelectPlatform(false, true, false, Architecture.Arm64, inAppBundle: false));
        Assert.Equal("win-x64", Updater.SelectPlatform(false, true, false, Architecture.X64, false)!.Rid);
        Assert.Equal("linux-x64", Updater.SelectPlatform(false, false, true, Architecture.X64, false)!.Rid);
    }

    // ---- refusals ------------------------------------------------------------------------------------------------

    [Fact]
    public void TranslocatedBundleIsRefused()
    {
        var refusal = MacAppBundleUpdater.CheckInstallable(
            "/private/var/folders/xy/abc/T/AppTranslocation/0A1B2C/d/SharpEmu.app", new FakeProbe());

        Assert.Equal(UpdateRefusal.Translocated, refusal?.Reason);
    }

    [Theory]
    [InlineData(30, UpdateRefusal.ReadOnlyVolume)]
    [InlineData(13, UpdateRefusal.NotWritable)]
    [InlineData(1, UpdateRefusal.NotWritable)]
    public void UnwritableOrReadOnlyBundleIsRefused(int errno, UpdateRefusal expected)
    {
        var refusal = MacAppBundleUpdater.CheckInstallable("/Applications/SharpEmu.app", new FakeProbe { WriteError = errno });

        Assert.Equal(expected, refusal?.Reason);
        Assert.Contains("/Applications", refusal!.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void DiskImageAndLowSpaceAreRefused()
    {
        Assert.Equal(UpdateRefusal.DiskImage,
            MacAppBundleUpdater.CheckInstallable("/Volumes/SharpEmu/SharpEmu.app", new FakeProbe { DiskImage = true })?.Reason);
        Assert.Equal(UpdateRefusal.InsufficientSpace,
            MacAppBundleUpdater.CheckInstallable("/Applications/SharpEmu.app", new FakeProbe { Available = 10 }, requiredBytes: 100)?.Reason);
        Assert.Null(MacAppBundleUpdater.CheckInstallable("/Applications/SharpEmu.app", new FakeProbe(), requiredBytes: 100));
    }

    [Fact]
    public void RealProbeSeesAWritableTempDirectoryAndNoDiskImage()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var probe = MacAppBundleUpdater.RealVolumeProbe.Instance;
        Assert.Equal(0, probe.WriteAccessError(_root));
        Assert.False(probe.IsOnDiskImage(Path.Combine(_root, "SharpEmu.app")));
        Assert.NotEqual(0, probe.WriteAccessError("/System/Library"));
    }

    [Fact]
    public void FindBundleRootWalksUpFromTheArm64GuiHost()
    {
        Assert.Equal("/Applications/SharpEmu.app",
            MacAppBundleUpdater.FindBundleRoot("/Applications/SharpEmu.app/Contents/MacOS/arm64/"));
        Assert.Null(MacAppBundleUpdater.FindBundleRoot("/Users/me/sharpemu-osx-x64/"));
    }

    [Fact]
    public void InstalledBundleWithABrokenSignatureIsRefusedBeforeDownloading()
    {
        var refusal = MacAppBundleUpdater.CheckInstallable("/Applications/SharpEmu.app",
            new FakeProbe { SignatureError = "a sealed resource is missing or invalid" });

        Assert.Equal(UpdateRefusal.InstalledSignatureInvalid, refusal?.Reason);
    }

    [Fact]
    public void RequirementTextIsPassedToCodesignInAWorkingForm()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var first = CreateBundle(Path.Combine(_root, "a"), "1");
        var second = CreateBundle(Path.Combine(_root, "b"), "2");
        var requirement = MacAppBundleUpdater.CodesignVerifier.ReadIdentity(first).Requirement;

        Assert.NotNull(requirement);
        Assert.True(MacAppBundleUpdater.CodesignVerifier.Satisfies(first, requirement));
        Assert.False(MacAppBundleUpdater.CodesignVerifier.Satisfies(second, requirement)); // ad-hoc DR is the cdhash
        Assert.True(MacAppBundleUpdater.CodesignVerifier.Satisfies(second, $"identifier \"{BundleId}\""));
        Assert.False(MacAppBundleUpdater.CodesignVerifier.Satisfies(second, "identifier \"com.example.other\""));
    }

    [Fact]
    public void StaleStagingIsRemovedButLiveOrKeptOnesStay()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var parent = Directory.CreateDirectory(Path.Combine(_root, "Applications")).FullName;
        string Staging(string name, string? file, string content)
        {
            var directory = Directory.CreateDirectory(Path.Combine(parent, $".SharpEmu.app.update-{name}")).FullName;
            if (file is not null)
            {
                File.WriteAllText(Path.Combine(directory, file), content);
            }

            return directory;
        }

        using var live = Process.Start("/bin/sleep", "30")!;
        try
        {
            var dead = Staging("dead", MacAppBundleUpdater.OwnerFileName, ExitedPid().ToString());
            var orphan = Staging("orphan", null, "");
            var downloading = Staging("live", MacAppBundleUpdater.OwnerFileName, live.Id.ToString());
            var kept = Staging("kept", MacAppBundleUpdater.KeepFileName, "restore failed");

            MacAppBundleUpdater.RemoveStaleStaging(parent, "SharpEmu.app");

            Assert.False(Directory.Exists(dead));
            Assert.False(Directory.Exists(orphan));
            Assert.True(Directory.Exists(downloading));
            Assert.True(Directory.Exists(kept));
        }
        finally
        {
            live.Kill();
        }
    }

    [Fact]
    public void HelperCloneIsVerifiedAndOnlyTheCloneLosesQuarantine()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var installed = CreateBundle(Path.Combine(_root, "Applications"), "1");
        var marker = Path.Combine(installed, "Contents", "Resources", "version.txt");
        Assert.Equal(0, MacAppBundleUpdater.RunTool("/usr/bin/xattr", "-w", "com.apple.quarantine", "0083;00000000;Test;", marker).ExitCode);
        var clone = Path.Combine(_root, "Applications", ".SharpEmu.app.update-c", "helper", "SharpEmu.app");

        MacAppBundleUpdater.CloneRunningBundle(installed, clone);

        Assert.Equal(0, MacAppBundleUpdater.RunTool("/usr/bin/codesign", "--verify", "--deep", "--strict", clone).ExitCode);
        Assert.False(HasQuarantine(Path.Combine(clone, "Contents", "Resources", "version.txt")));
        Assert.True(HasQuarantine(marker));
    }

    [Fact]
    public async Task GuiHalfStagesClonesAndHandsOverToTheHelper()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var installed = CreateBundle(Path.Combine(_root, "Applications"), "1");
        var archive = PackBundle(CreateBundle(Path.Combine(_root, "build"), "2"));
        HostChildProcessStartInfo? started = null;

        await MacAppBundleUpdater.StageAndStartHelperAsync(installed, 0,
            destination => { File.Copy(archive, destination); return Task.CompletedTask; },
            start =>
            {
                started = start;
                File.WriteAllText(Path.Combine(start.WorkingDirectory!, MacAppBundleUpdater.ReadyFileName), "1");
                return HostChildProcess.Start(new HostChildProcessStartInfo("/usr/bin/true"));
            },
            Path.Combine(_root, "update-error.log"), MacAppBundleUpdater.RealVolumeProbe.Instance,
            MacAppBundleUpdater.CodesignVerifier.Instance, CancellationToken.None);

        var staging = started!.WorkingDirectory!;
        Assert.Equal(Path.GetDirectoryName(installed), Path.GetDirectoryName(staging));
        Assert.Equal("2", Version(Path.Combine(staging, "new", "SharpEmu.app")));
        Assert.Equal(Path.Combine(staging, "helper", "SharpEmu.app", "Contents", "MacOS", "SharpEmu"), started.FileName);
        Assert.Equal(["--sharpemu-apply-update", "bundle"], started.Arguments.Take(2));
        Assert.False(started.OwnProcessGroup); // as Process.Start: the helper stays in the GUI's process group
        Assert.False(File.Exists(Path.Combine(staging, "update.zip")));
    }

    [Fact]
    public void RunToolReturnsTheExitCodeAndKeepsStdoutAndStderrApart()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var (exit, output, error) = MacAppBundleUpdater.RunTool("/bin/sh", "-c", "echo out; echo err >&2; exit 3");
        Assert.Equal(3, exit);
        Assert.Equal("out\n", output);
        Assert.Equal("err\n", error);
        Assert.Throws<System.ComponentModel.Win32Exception>(() => MacAppBundleUpdater.RunTool("/nonexistent/tool"));
    }

    // The non-bundle update path (installer and restarted SharpEmu): on macOS a posix_spawn child in the given
    // directory with the given arguments, reaped once it exits, and a missing directory named as such.
    [Fact]
    public void AReplacementStartsInItsDirectoryAndIsReapedWhenItExits()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var marker = Path.Combine(_root, "replacement.txt");
        Updater.StartReplacement("/bin/sh", ["-c", "echo \"$$ $(pwd -P) $1\" > replacement.tmp; mv replacement.tmp replacement.txt", "sh", "arg one"],
            _root, "could not start");
        var clock = Stopwatch.StartNew();
        while (!File.Exists(marker) && clock.Elapsed < TimeSpan.FromSeconds(60))
        {
            Thread.Sleep(20);
        }

        var fields = File.ReadAllText(marker).Trim().Split(' ', 2);
        var root = _root.StartsWith("/var/", StringComparison.Ordinal) ? "/private" + _root : _root;
        Assert.Equal($"{root} arg one", fields[1]);
        var pid = int.Parse(fields[0], System.Globalization.CultureInfo.InvariantCulture);
        while (IsListed(pid) && clock.Elapsed < TimeSpan.FromSeconds(60))
        {
            Thread.Sleep(20);
        }

        // Gone from the process table: a zombie left unreaped would still be found.
        Assert.False(IsListed(pid), "the replacement was left unreaped");
        Assert.Throws<DirectoryNotFoundException>(() =>
            Updater.StartReplacement("/usr/bin/true", [], Path.Combine(_root, "missing"), "could not start"));
    }

    private static bool IsListed(int pid)
    {
        try
        {
            using var process = Process.GetProcessById(pid);
            return true;
        }
        catch (ArgumentException)
        {
            return false;
        }
    }

    [Fact]
    public void RunToolKillsAToolThatRunsPastItsTimeout()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var marker = Path.Combine(_root, "tool.pid");
        Directory.CreateDirectory(_root);
        // Ten seconds leave room for /bin/sh to start under Rosetta on a loaded machine. The timeout is this call's
        // own: no other test running meanwhile sees a shortened one.
        Assert.Throws<TimeoutException>(() =>
            MacAppBundleUpdater.RunTool(TimeSpan.FromSeconds(10), "/bin/sh", "-c", $"echo $$ > '{marker}'; exec /bin/sleep 60"));

        // Killed and reaped: the pid is gone (a zombie would still be found).
        var pid = int.Parse(File.ReadAllText(marker).Trim(), System.Globalization.CultureInfo.InvariantCulture);
        Assert.Throws<ArgumentException>(() => Process.GetProcessById(pid));
    }

    [Fact]
    public async Task GuiHalfKillsAHelperThatNeverReportsReadyAndCleansUp()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var installed = CreateBundle(Path.Combine(_root, "Applications"), "1");
        var archive = PackBundle(CreateBundle(Path.Combine(_root, "build"), "2"));
        var helperPid = 0;
        var timeout = MacAppBundleUpdater.HelperReadyTimeout;
        MacAppBundleUpdater.HelperReadyTimeout = TimeSpan.FromSeconds(1);
        try
        {
            var refusal = await Assert.ThrowsAsync<UpdateRefusedException>(() => MacAppBundleUpdater.StageAndStartHelperAsync(
                installed, 0,
                destination => { File.Copy(archive, destination); return Task.CompletedTask; },
                _ =>
                {
                    var helper = HostChildProcess.Start(new HostChildProcessStartInfo("/bin/sleep", ["30"]));
                    helperPid = helper.Id;
                    return helper;
                },
                Path.Combine(_root, "update-error.log"), MacAppBundleUpdater.RealVolumeProbe.Instance,
                MacAppBundleUpdater.CodesignVerifier.Instance, CancellationToken.None));

            Assert.Equal(UpdateRefusal.HelperFailed, refusal.Reason);
            Assert.Equal(["SharpEmu.app"], Directory.GetFileSystemEntries(Path.GetDirectoryName(installed)!).Select(Path.GetFileName));
            Assert.Throws<ArgumentException>(() => Process.GetProcessById(helperPid)); // killed and reaped
        }
        finally
        {
            MacAppBundleUpdater.HelperReadyTimeout = timeout;
        }
    }

    [Fact]
    public void UnpackedDanglingSymlinkIsRefused()
    {
        var extract = Path.Combine(_root, "new");
        var contents = Directory.CreateDirectory(Path.Combine(extract, "SharpEmu.app", "Contents")).FullName;
        File.WriteAllText(Path.Combine(contents, "Info.plist"), "<plist/>");
        File.CreateSymbolicLink(Path.Combine(contents, "dangling"), "MacOS/missing");

        Assert.Throws<UpdateRefusedException>(() => MacAppBundleUpdater.ValidateExtractedTree(extract, "SharpEmu.app"));
    }

    [Fact]
    public void HelperRefusesAnInstallPathThatIsNotABundle()
    {
        var documents = Directory.CreateDirectory(Path.Combine(_root, "Documents")).FullName;
        var staging = Directory.CreateDirectory(Path.Combine(_root, ".Documents.update-x", "new", "x.app")).Parent!.Parent!.FullName;
        var errorLog = Path.Combine(_root, "update-error.log");

        var exitCode = MacAppBundleUpdater.RunHelper(
            MacAppBundleUpdater.HelperArguments(ExitedPid(), staging, documents, errorLog).ToArray(),
            MacAppBundleUpdater.RealFileOperations.Instance, new FakeProcesses(), new RefuseVerifier());

        Assert.Equal(1, exitCode);
        Assert.Contains("is not an app bundle", File.ReadAllText(errorLog), StringComparison.Ordinal);
        Assert.True(Directory.Exists(documents));
    }

    // ---- hostile archives ----------------------------------------------------------------------------------------

    [Theory]
    [InlineData("SharpEmu.app/../../evil", null)]
    [InlineData("/etc/evil", null)]
    [InlineData("SharpEmu.app/Contents/..\\..\\evil", null)]
    [InlineData("Other.app/Contents/x", null)]                       // a second top-level item
    [InlineData("._Other.app", null)]                                // AppleDouble of something else
    [InlineData("SharpEmu.app/x", "..")]                               // symlink to the folder holding the bundle
    [InlineData("SharpEmu.app/x", "../..")]
    [InlineData("SharpEmu.app/Contents/link", "../../outside")]       // symlink leaving the bundle
    [InlineData("SharpEmu.app/Contents/link", "/etc/passwd")]         // absolute symlink
    public void HostileArchiveIsRefusedBeforeUnpacking(string entryName, string? linkTarget)
    {
        var archive = Path.Combine(_root, "hostile.zip");
        using (var zip = ZipFile.Open(archive, ZipArchiveMode.Create))
        {
            zip.CreateEntry("SharpEmu.app/Contents/Info.plist");
            var entry = zip.CreateEntry(entryName);
            if (linkTarget is not null)
            {
                entry.ExternalAttributes = unchecked((int)(0xA1EDu << 16));
                using var writer = new StreamWriter(entry.Open());
                writer.Write(linkTarget);
            }
        }

        var refusal = Assert.Throws<UpdateRefusedException>(() => MacAppBundleUpdater.ValidateArchive(archive));
        Assert.Equal(UpdateRefusal.HostileArchive, refusal.Reason);
    }

    [Fact]
    public void ArchiveWithInternalSymlinkIsAccepted()
    {
        var archive = Path.Combine(_root, "fine.zip");
        using (var zip = ZipFile.Open(archive, ZipArchiveMode.Create))
        {
            zip.CreateEntry("SharpEmu.app/Contents/Info.plist");
            zip.CreateEntry("._SharpEmu.app"); // ditto's AppleDouble for the bundle directory itself
            var entry = zip.CreateEntry("SharpEmu.app/Contents/MacOS/current");
            entry.ExternalAttributes = unchecked((int)(0xA1EDu << 16));
            using var writer = new StreamWriter(entry.Open());
            writer.Write("../Resources");
        }

        Assert.Equal("SharpEmu.app", MacAppBundleUpdater.ValidateArchive(archive));
    }

    [Fact]
    public void UnpackedSymlinkLeavingTheBundleIsRefused()
    {
        var extract = Path.Combine(_root, "new");
        var contents = Directory.CreateDirectory(Path.Combine(extract, "SharpEmu.app", "Contents")).FullName;
        File.WriteAllText(Path.Combine(contents, "Info.plist"), "<plist/>");
        File.CreateSymbolicLink(Path.Combine(contents, ".hidden-link"), "../../../outside");

        var refusal = Assert.Throws<UpdateRefusedException>(() => MacAppBundleUpdater.ValidateExtractedTree(extract, "SharpEmu.app"));
        Assert.Contains(".hidden-link", refusal.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void HostileTarballIsRefusedByTheLooseInstallPath()
    {
        var archive = Path.Combine(_root, "hostile.tar.gz");
        using (var file = File.Create(archive))
        using (var gzip = new GZipStream(file, CompressionLevel.Fastest))
        using (var tar = new TarWriter(gzip))
        {
            tar.WriteEntry(new PaxTarEntry(TarEntryType.SymbolicLink, "SharpEmu") { LinkName = "../../outside" });
        }

        Assert.ThrowsAny<IOException>(() =>
            Updater.ExtractUpdateArchive(archive, Path.Combine(_root, "payload"), ".tar.gz", "SharpEmu"));
        Assert.False(File.Exists(Path.Combine(_root, "outside")));
    }

    // ---- signature identity and quarantine ----------------------------------------------------------------------

    [Fact]
    public void StagingAcceptsTheSameAdHocIdentityAndClearsQuarantineOnlyAfterVerifying()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var installed = CreateBundle(Path.Combine(_root, "Applications"), "1");
        var archive = PackBundle(CreateBundle(Path.Combine(_root, "build"), "2"), quarantine: true);
        var staging = Directory.CreateDirectory(Path.Combine(_root, "Applications", ".SharpEmu.app.update-test")).FullName;

        var staged = MacAppBundleUpdater.StageBundle(archive, staging, installed, MacAppBundleUpdater.CodesignVerifier.Instance);

        Assert.Equal("2", File.ReadAllText(Path.Combine(staged, "Contents", "Resources", "version.txt")));
        Assert.False(HasQuarantine(Path.Combine(staged, "Contents", "Resources", "version.txt")));
    }

    [Fact]
    public void StagingRefusesAnotherIdentityAndLeavesItQuarantined()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var installed = CreateBundle(Path.Combine(_root, "Applications"), "1");
        var archive = PackBundle(CreateBundle(Path.Combine(_root, "build"), "2", bundleId: "com.example.other"), quarantine: true);
        var staging = Directory.CreateDirectory(Path.Combine(_root, "Applications", ".SharpEmu.app.update-test")).FullName;

        var refusal = Assert.Throws<UpdateRefusedException>(() =>
            MacAppBundleUpdater.StageBundle(archive, staging, installed, MacAppBundleUpdater.CodesignVerifier.Instance));

        Assert.Equal(UpdateRefusal.SignatureMismatch, refusal.Reason);
        Assert.True(HasQuarantine(Path.Combine(staging, "new", "SharpEmu.app", "Contents", "Resources", "version.txt")));
    }

    [Fact]
    public void StagingRefusesATamperedBundle()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var installed = CreateBundle(Path.Combine(_root, "Applications"), "1");
        var build = CreateBundle(Path.Combine(_root, "build"), "2");
        File.WriteAllText(Path.Combine(build, "Contents", "Resources", "version.txt"), "evil");
        var staging = Directory.CreateDirectory(Path.Combine(_root, "Applications", ".SharpEmu.app.update-test")).FullName;

        var refusal = Assert.Throws<UpdateRefusedException>(() =>
            MacAppBundleUpdater.StageBundle(PackBundle(build), staging, installed, MacAppBundleUpdater.CodesignVerifier.Instance));

        Assert.Equal(UpdateRefusal.SignatureMismatch, refusal.Reason);
    }

    // ---- swap, rollback, failure injection ----------------------------------------------------------------------

    [Fact]
    public void SwapInstallsAndDeletesTheBackupOnceTheNewVersionStays()
    {
        var (install, staged, backupDir) = PlainBundles();
        var processes = new FakeProcesses();

        var result = MacAppBundleUpdater.Swap(install, staged, backupDir, MacAppBundleUpdater.RealFileOperations.Instance,
            processes, _ => { });

        Assert.Equal(BundleSwapOutcome.Installed, result.Outcome);
        Assert.Equal("2", Version(install));
        Assert.False(Directory.Exists(staged));
        Assert.Equal([install], processes.Launched);
    }

    [Fact]
    public void SwapRollsBackWhenTheNewVersionDoesNotStart()
    {
        var (install, staged, backupDir) = PlainBundles();
        var processes = new FakeProcesses { NewVersionStarts = false };

        var result = MacAppBundleUpdater.Swap(install, staged, backupDir, MacAppBundleUpdater.RealFileOperations.Instance,
            processes, _ => { });

        Assert.Equal(BundleSwapOutcome.RolledBack, result.Outcome);
        Assert.Equal("1", Version(install));
        Assert.False(Directory.Exists(staged));
        Assert.Equal([install, install], processes.Launched); // new attempt, then the restored old one
    }

    [Fact]
    public void SwapFailingHalfwayOnAVolumeWithoutExchangeRestoresTheOldBundle()
    {
        var (install, staged, backupDir) = PlainBundles();
        var files = new FailingFiles { ExchangeErrno = 45, FailMoveNumber = 2 };

        var result = MacAppBundleUpdater.Swap(install, staged, backupDir, files, new FakeProcesses(), _ => { });

        Assert.Equal(BundleSwapOutcome.RolledBack, result.Outcome);
        Assert.Equal("1", Version(install));          // old bundle back in place, never a partial one
        Assert.Equal("2", Version(staged));           // staged one untouched
        Assert.Equal(3, files.Moves);                 // install->backup, (failed) staged->install, backup->install
    }

    [Fact]
    public void SwapThatCannotExchangeChangesNothing()
    {
        var (install, staged, backupDir) = PlainBundles();

        var result = MacAppBundleUpdater.Swap(install, staged, backupDir, new FailingFiles { ExchangeThrows = true },
            new FakeProcesses(), _ => { });

        Assert.Equal(BundleSwapOutcome.Aborted, result.Outcome);
        Assert.Equal("1", Version(install));
        Assert.Equal("2", Version(staged));
    }

    [Fact]
    public void SwapWaitsForEveryBundleProcessAndAbortsIfOneStays()
    {
        var (install, staged, backupDir) = PlainBundles();
        var processes = new FakeProcesses { Lingering = [4242] }; // e.g. a GPU host that never exits

        var result = MacAppBundleUpdater.Swap(install, staged, backupDir, MacAppBundleUpdater.RealFileOperations.Instance,
            processes, _ => { }, exitTimeout: TimeSpan.FromSeconds(1));

        Assert.Equal(BundleSwapOutcome.Aborted, result.Outcome);
        Assert.Contains("4242", result.Message, StringComparison.Ordinal);
        Assert.Equal("1", Version(install));
        Assert.Empty(processes.Launched);
    }

    [Fact]
    public void SwapDoesNotRunWhenTheFinalCheckFails()
    {
        var (install, staged, backupDir) = PlainBundles();

        var result = MacAppBundleUpdater.Swap(install, staged, backupDir, MacAppBundleUpdater.RealFileOperations.Instance,
            new FakeProcesses(), _ => { }, beforeSwap: () => throw new InvalidOperationException("signature changed"));

        Assert.Equal(BundleSwapOutcome.Aborted, result.Outcome);
        Assert.Equal("1", Version(install));
    }

    // ---- download: digest and host pinning ----------------------------------------------------------------------

    [Fact]
    public async Task DownloadWithAWrongDigestIsRejectedAndDeleted()
    {
        var payload = Encoding.UTF8.GetBytes("not the release");
        var update = Asset(payload.Length, new string('0', 64));
        var destination = Path.Combine(_root, "update.zip");

        await Assert.ThrowsAsync<InvalidDataException>(() =>
            Updater.DownloadVerifiedAsync(update, destination, null, CancellationToken.None, Serve(payload)));
        Assert.False(File.Exists(destination));
    }

    [Fact]
    public async Task DownloadWithoutADigestIsRefusedLoudly()
    {
        var refusal = await Assert.ThrowsAsync<UpdateRefusedException>(() =>
            Updater.DownloadVerifiedAsync(Asset(1, null), Path.Combine(_root, "u.zip"), null, CancellationToken.None, Serve([1])));

        Assert.Equal(UpdateRefusal.MissingDigest, refusal.Reason);
    }

    [Theory]
    [InlineData("http://objects.githubusercontent.com/x")]
    [InlineData("https://evil.example/x")]
    [InlineData("https://github.com.evil.example/x")]
    public async Task DownloadRefusesRedirectsOffGitHub(string location)
    {
        var refusal = await Assert.ThrowsAsync<UpdateRefusedException>(() => Updater.DownloadVerifiedAsync(
            Asset(1, new string('0', 64)), Path.Combine(_root, "u.zip"), null, CancellationToken.None,
            Serve([1], redirect: location)));

        Assert.Equal(UpdateRefusal.UntrustedUrl, refusal.Reason);
    }

    [Fact]
    public async Task DownloadFollowsTheGitHubCdnAndVerifies()
    {
        var payload = Encoding.UTF8.GetBytes("the release");
        var destination = Path.Combine(_root, "update.zip");

        await Updater.DownloadVerifiedAsync(Asset(payload.Length, Convert.ToHexString(SHA256.HashData(payload))),
            destination, null, CancellationToken.None,
            Serve(payload, redirect: "https://release-assets.githubusercontent.com/github-production-release-asset/1"));

        Assert.Equal(payload, File.ReadAllBytes(destination));
    }

    // ---- end to end ---------------------------------------------------------------------------------------------

    /// <summary>
    /// A fake installed bundle is updated from a local archive through the helper's own entry point: staging next to
    /// the install, ditto unpack, codesign identity check, atomic exchange, relaunch (faked), backup and staging gone.
    /// </summary>
    [Fact]
    public void EndToEndUpdateOfAFakeBundleFromALocalArchive()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var applications = Path.Combine(_root, "Applications");
        var installed = CreateBundle(applications, "1");
        var archive = PackBundle(CreateBundle(Path.Combine(_root, "build"), "2"));
        var staging = Directory.CreateDirectory(Path.Combine(applications, ".SharpEmu.app.update-e2e")).FullName;
        MacAppBundleUpdater.StageBundle(archive, staging, installed, MacAppBundleUpdater.CodesignVerifier.Instance);
        var errorLog = Path.Combine(_root, "user", "update-error.log");
        var processes = new FakeProcesses();

        var exitCode = MacAppBundleUpdater.RunHelper(
            MacAppBundleUpdater.HelperArguments(ExitedPid(), staging, installed, errorLog).ToArray(),
            MacAppBundleUpdater.RealFileOperations.Instance, processes, MacAppBundleUpdater.CodesignVerifier.Instance,
            stableTime: TimeSpan.Zero);

        Assert.Equal(0, exitCode);
        Assert.Equal("2", Version(installed));
        Assert.Equal(0, MacAppBundleUpdater.RunTool("/usr/bin/codesign", "--verify", "--deep", "--strict", installed).ExitCode);
        Assert.False(Directory.Exists(staging));                       // backup, staged copy and log removed
        Assert.Equal(["SharpEmu.app"], Directory.GetFileSystemEntries(applications).Select(Path.GetFileName));
        Assert.False(File.Exists(errorLog));
        Assert.Equal([installed], processes.Launched);
    }

    [Fact]
    public void EndToEndRollbackLeavesTheOldBundleAndAnErrorForTheDialog()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var applications = Path.Combine(_root, "Applications");
        var installed = CreateBundle(applications, "1");
        var staging = Directory.CreateDirectory(Path.Combine(applications, ".SharpEmu.app.update-e2e")).FullName;
        MacAppBundleUpdater.StageBundle(PackBundle(CreateBundle(Path.Combine(_root, "build"), "2")), staging, installed,
            MacAppBundleUpdater.CodesignVerifier.Instance);
        var errorLog = Path.Combine(_root, "user", "update-error.log");

        var exitCode = MacAppBundleUpdater.RunHelper(
            MacAppBundleUpdater.HelperArguments(ExitedPid(), staging, installed, errorLog).ToArray(),
            MacAppBundleUpdater.RealFileOperations.Instance, new FakeProcesses { NewVersionStarts = false },
            MacAppBundleUpdater.CodesignVerifier.Instance, stableTime: TimeSpan.Zero);

        Assert.Equal(1, exitCode);
        Assert.Equal("1", Version(installed));
        Assert.False(Directory.Exists(staging));
        Assert.Contains("previous version was restored", File.ReadAllText(errorLog), StringComparison.Ordinal);
    }

    /// <summary>
    /// Opt-in check against a real build: SHARPEMU_UPDATE_TEST_APP=&lt;SharpEmu.app&gt; and SHARPEMU_UPDATE_TEST_ZIP=&lt;its
    /// build-app.sh zip&gt;. Stages the real archive next to a clone of the real bundle (entry checks, ditto, deep
    /// codesign verify, ad-hoc identity) without running anything.
    /// </summary>
    [Fact]
    public void RealBuildArchiveStagesAgainstARealBundle()
    {
        var app = Environment.GetEnvironmentVariable("SHARPEMU_UPDATE_TEST_APP");
        var zip = Environment.GetEnvironmentVariable("SHARPEMU_UPDATE_TEST_ZIP");
        if (!OperatingSystem.IsMacOS() || string.IsNullOrEmpty(app) || string.IsNullOrEmpty(zip))
        {
            return;
        }

        var applications = Directory.CreateDirectory(Path.Combine(_root, "Applications")).FullName;
        var installed = Path.Combine(applications, "SharpEmu.app");
        Assert.Equal(0, MacAppBundleUpdater.RunTool("/bin/cp", "-Rc", app, installed).ExitCode);
        var staging = Directory.CreateDirectory(Path.Combine(applications, ".SharpEmu.app.update-real")).FullName;

        var staged = MacAppBundleUpdater.StageBundle(zip, staging, installed, MacAppBundleUpdater.CodesignVerifier.Instance);

        Assert.True(File.Exists(Path.Combine(staged, "Contents", "MacOS", "demo", "IV0000-SEMU00001_00-SHARPEMUDEMO0000.pkg")));
        Assert.Null(MacAppBundleUpdater.CheckInstallable(installed, MacAppBundleUpdater.RealVolumeProbe.Instance));
    }

    /// <summary>Opt-in: SHARPEMU_UPDATE_TEST_DMG_APP=&lt;a SharpEmu.app inside a mounted read-only disk image&gt;.</summary>
    [Fact]
    public void RealDiskImageIsRefused()
    {
        var app = Environment.GetEnvironmentVariable("SHARPEMU_UPDATE_TEST_DMG_APP");
        if (!OperatingSystem.IsMacOS() || string.IsNullOrEmpty(app))
        {
            return;
        }

        Assert.Equal(UpdateRefusal.DiskImage,
            MacAppBundleUpdater.CheckInstallable(app, MacAppBundleUpdater.RealVolumeProbe.Instance)?.Reason);
        Assert.Equal(30, MacAppBundleUpdater.RealVolumeProbe.Instance.WriteAccessError(app)); // EROFS
    }

    [Fact]
    public void HelperRefusesAStagingDirectoryThatIsNotASiblingUpdateDirectory()
    {
        var installed = Directory.CreateDirectory(Path.Combine(_root, "Applications", "SharpEmu.app")).FullName;
        var elsewhere = Directory.CreateDirectory(Path.Combine(_root, "elsewhere")).FullName;
        var errorLog = Path.Combine(_root, "update-error.log");

        var exitCode = MacAppBundleUpdater.RunHelper(
            MacAppBundleUpdater.HelperArguments(ExitedPid(), elsewhere, installed, errorLog).ToArray(),
            new FailingFiles { ExchangeThrows = true }, new FakeProcesses(), new RefuseVerifier());

        Assert.Equal(1, exitCode);
        Assert.Contains("not a sibling update directory", File.ReadAllText(errorLog), StringComparison.Ordinal);
        Assert.True(Directory.Exists(installed));
        Assert.True(Directory.Exists(elsewhere)); // an unvalidated path is never deleted
    }

    // ---- helpers ------------------------------------------------------------------------------------------------

    private (string Install, string Staged, string BackupDirectory) PlainBundles()
    {
        var install = PlainBundle(Path.Combine(_root, "Applications"), "1");
        var staging = Path.Combine(_root, "Applications", ".SharpEmu.app.update-x");
        var staged = PlainBundle(Path.Combine(staging, "new"), "2");
        return (install, staged, Path.Combine(staging, "old"));
    }

    private static string PlainBundle(string parent, string version)
    {
        var bundle = Path.Combine(parent, "SharpEmu.app");
        Directory.CreateDirectory(Path.Combine(bundle, "Contents", "Resources"));
        File.WriteAllText(Path.Combine(bundle, "Contents", "Resources", "version.txt"), version);
        return bundle;
    }

    private static string Version(string bundle) =>
        File.ReadAllText(Path.Combine(bundle, "Contents", "Resources", "version.txt"));

    private static string CreateBundle(string parent, string version, string bundleId = BundleId)
    {
        var bundle = PlainBundle(parent, version);
        Directory.CreateDirectory(Path.Combine(bundle, "Contents", "MacOS"));
        File.Copy("/usr/bin/true", Path.Combine(bundle, "Contents", "MacOS", "SharpEmu"));
        File.WriteAllText(Path.Combine(bundle, "Contents", "Info.plist"), $"""
            <?xml version="1.0" encoding="UTF-8"?>
            <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
            <plist version="1.0"><dict>
              <key>CFBundleIdentifier</key><string>{bundleId}</string>
              <key>CFBundleExecutable</key><string>SharpEmu</string>
              <key>CFBundlePackageType</key><string>APPL</string>
              <key>CFBundleShortVersionString</key><string>{version}.0</string>
            </dict></plist>
            """);
        var (exit, _, error) = MacAppBundleUpdater.RunTool("/usr/bin/codesign", "--force", "--deep", "--sign", "-", bundle);
        Assert.True(exit == 0, error);
        return bundle;
    }

    private string PackBundle(string bundle, bool quarantine = false)
    {
        if (quarantine)
        {
            Assert.Equal(0, MacAppBundleUpdater.RunTool("/usr/bin/xattr", "-w", "com.apple.quarantine",
                "0083;00000000;Test;", Path.Combine(bundle, "Contents", "Resources", "version.txt")).ExitCode);
        }

        var archive = Path.Combine(_root, $"update-{Guid.NewGuid():N}.zip");
        var (exit, _, error) = MacAppBundleUpdater.RunTool("/usr/bin/ditto", "-c", "-k", "--keepParent", bundle, archive);
        Assert.True(exit == 0, error);
        return archive;
    }

    private static bool HasQuarantine(string path) =>
        MacAppBundleUpdater.RunTool("/usr/bin/xattr", "-p", "com.apple.quarantine", path).ExitCode == 0;

    private static int ExitedPid()
    {
        using var process = Process.Start("/usr/bin/true")!;
        process.WaitForExit();
        return process.Id;
    }

    private static Updater.UpdateInfo Asset(long size, string? sha256) => new(
        new string('a', 40), "sharpemu-osx-x64-app-5af2e46.zip",
        "https://github.com/sharpemu/sharpemu-nightly/releases/download/osx-x64-app-5af2e46/sharpemu-osx-x64-app-5af2e46.zip",
        size, sha256, "osx-x64-app-5af2e46");

    private static HttpMessageInvoker Serve(byte[] payload, string? redirect = null) => new(new FakeHandler(payload, redirect));

    private sealed class FakeHandler(byte[] payload, string? redirect) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            if (redirect is not null && request.RequestUri!.Host == "github.com")
            {
                var response = new HttpResponseMessage(HttpStatusCode.Found);
                response.Headers.Location = new Uri(redirect);
                return Task.FromResult(response);
            }

            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(payload) });
        }
    }

    private sealed class FakeProbe : IMacVolumeProbe
    {
        public int WriteError { get; init; }

        public bool DiskImage { get; init; }

        public long Available { get; init; } = long.MaxValue;

        public int WriteAccessError(string directory) => WriteError;

        public bool IsOnDiskImage(string path) => DiskImage;

        public long AvailableBytes(string directory) => Available;

        public string? SignatureError { get; init; }

        public string? InstalledSignatureError(string bundle) => SignatureError;
    }

    private sealed class FakeProcesses : IBundleProcessOperations
    {
        private bool _running;

        public bool NewVersionStarts { get; init; } = true;

        public IReadOnlyList<int> Lingering { get; init; } = [];

        public List<string> Launched { get; } = [];

        public IReadOnlyList<int> ProcessesUnder(string bundlePath) => Lingering.Count > 0 ? Lingering : _running ? [1234] : [];

        public bool Launch(string bundlePath, out string? error)
        {
            Launched.Add(bundlePath);
            _running = NewVersionStarts && Launched.Count == 1;
            error = null;
            return true;
        }

        public void Sleep(TimeSpan duration)
        {
        }
    }

    private sealed class FailingFiles : IBundleFileOperations
    {
        public int ExchangeErrno { get; init; }

        public bool ExchangeThrows { get; init; }

        public int FailMoveNumber { get; init; } = -1;

        public int Moves { get; private set; }

        public bool TryExchange(string first, string second, out int errno)
        {
            if (ExchangeThrows)
            {
                throw new IOException("injected exchange failure");
            }

            errno = ExchangeErrno;
            return false;
        }

        public void Move(string from, string to)
        {
            if (++Moves == FailMoveNumber)
            {
                throw new IOException("injected move failure");
            }

            Directory.Move(from, to);
        }

        public void DeleteTree(string path) => Directory.Delete(path, recursive: true);
    }

    private sealed class RefuseVerifier : IBundleSignatureVerifier
    {
        public void VerifySameIdentity(string installed, string candidate) =>
            throw new UpdateRefusedException(UpdateRefusal.SignatureMismatch, "test");
    }
}
