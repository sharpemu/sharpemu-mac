// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.Formats.Tar;
using System.IO.Compression;
using System.Net;
using System.Net.Http.Headers;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.RegularExpressions;
using SharpEmu.GpuRemote;
using SharpEmu.Logging;

namespace SharpEmu.Application;

/// <summary>Self-contained updater; the emulator layers do not depend on it.</summary>
public static class Updater
{
    public const string ApplyArgument = "--sharpemu-apply-update";
    private static readonly TimeSpan CheckTimeout = TimeSpan.FromSeconds(10);
    private static readonly HttpClient Http = CreateHttpClient();
    private static readonly HttpMessageInvoker DownloadHttp = new(new SocketsHttpHandler { AllowAutoRedirect = false });
    private const int MaxRedirects = 5;
    private static readonly TimeSpan DownloadStallTimeout = TimeSpan.FromSeconds(60);

    /// <summary>Hosts a release asset download may be served from: github.com, then its release CDN.</summary>
    public static readonly IReadOnlySet<string> TrustedDownloadHosts = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
    {
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "github-releases.githubusercontent.com",
    };

    private const int NightlyLimit = 30;
    private const int NightlyPageLimit = 3;
    private const int NightlyPageSize = 100;
    private static readonly Regex BodyFieldPattern = new(@"^([A-Za-z]+):[ \t]*(\S.*?)[ \t]*\r?$", RegexOptions.CultureInvariant | RegexOptions.Multiline);
    private static readonly Regex FullShaPattern = new("^[0-9a-f]{40}$", RegexOptions.CultureInvariant);

    /// <param name="Sha256">The asset digest the GitHub release API reports; null when it reports none, in which case the
    /// entry is listed but installing it is refused (<see cref="UpdateRefusal.MissingDigest"/>).</param>
    public sealed record UpdateInfo(string Sha, string Name, string DownloadUrl, long Size, string? Sha256, string TagName);

    public sealed record UpdateEntry(BuildChannel Channel, string Title, string Sha, DateTimeOffset Date, UpdateInfo Asset);

    public sealed record UpdateCommit(string Sha, string Subject, string Author, DateTimeOffset Date, string Url);

    public sealed record UpdateComparison(
        string Status,
        int AheadBy,
        int BehindBy,
        int TotalCommits,
        IReadOnlyList<UpdateCommit> Commits,
        string HtmlUrl);

    public sealed class RateLimitedException() : Exception("The GitHub API request limit was reached.");

    public static bool IsSupported =>
        BuildInfo.Channel != BuildChannel.Unofficial &&
        BuildInfo.CommitSha is not null &&
        TryGetPlatform(out _);

    /// <summary>
    /// Null when this installation can replace itself; otherwise the reason it cannot, which the dialog shows next
    /// to the download-page button. A macOS .app bundle updates as a whole bundle (<see cref="MacAppBundleUpdater"/>);
    /// a loose macOS install updates like Windows/Linux, but only when this process is the SharpEmu executable of a
    /// writable directory (the arm64 GUI host of a build tree is not, and would be overwritten by x64 files).
    /// </summary>
    public static UpdateRefusedException? CheckInstallable()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return null;
        }

        if (MacAppBundleUpdater.FindBundleRoot(AppContext.BaseDirectory) is { } bundle)
        {
            try
            {
                return MacAppBundleUpdater.CheckInstallable(bundle, MacAppBundleUpdater.RealVolumeProbe.Instance);
            }
            catch (UpdateRefusedException refusal)
            {
                return refusal;
            }
        }

        var executable = Path.Combine(AppContext.BaseDirectory, "SharpEmu");
        if (!string.Equals(Environment.ProcessPath, executable, StringComparison.Ordinal))
        {
            return new UpdateRefusedException(UpdateRefusal.NotLooseInstall,
                $"This process ({Environment.ProcessPath}) is not the SharpEmu executable of {AppContext.BaseDirectory}.");
        }

        var error = MacAppBundleUpdater.RealVolumeProbe.Instance.WriteAccessError(AppContext.BaseDirectory);
        return error switch
        {
            0 => null,
            30 => new UpdateRefusedException(UpdateRefusal.ReadOnlyVolume, $"{AppContext.BaseDirectory} is on a read-only volume."),
            _ => new UpdateRefusedException(UpdateRefusal.NotWritable, $"{AppContext.BaseDirectory} is not writable (errno {error})."),
        };
    }

    /// <summary>
    /// The GitHub page an entry is downloaded from by hand where <see cref="CheckInstallable"/> refuses: the
    /// release's page in this repository, or the nightly build's page in the nightly repository. Both list the macOS
    /// app bundle (.zip) next to the archive the entry was matched by.
    /// </summary>
    public static string DownloadPageUrl(UpdateEntry entry) => entry.Channel == BuildChannel.Nightly
        ? ProjectLinks.NightlyReleaseTagUrl(entry.Asset.TagName)
        : ProjectLinks.ReleaseTagUrl(entry.Asset.TagName);

    public static bool IsInstalled(UpdateEntry entry, string? currentSha) =>
        currentSha is not null && entry.Sha.StartsWith(currentSha, StringComparison.OrdinalIgnoreCase);

    public static async Task<IReadOnlyList<UpdateEntry>> GetReleasesAsync(CancellationToken cancellationToken = default)
    {
        var platform = CurrentPlatform();
        var json = await GetStringAsync(ProjectLinks.ReleasesApiUrl, cancellationToken);
        return ParseReleaseEntries(json, platform.Rid, platform.Extension, ProjectLinks.RepositorySlug);
    }

    public static async Task<IReadOnlyList<UpdateEntry>> GetNightliesAsync(CancellationToken cancellationToken = default)
    {
        var platform = CurrentPlatform();
        var entries = new List<UpdateEntry>();
        for (var page = 1; page <= NightlyPageLimit && entries.Count < NightlyLimit; page++)
        {
            var json = await GetStringAsync(ProjectLinks.NightlyReleasesApiUrl(page, NightlyPageSize), cancellationToken);
            entries.AddRange(ParseNightlyEntries(json, platform.Rid, platform.Extension, DateTimeOffset.UtcNow,
                ProjectLinks.RepositorySlug, ProjectLinks.NightlyRepositorySlug));
            using var document = JsonDocument.Parse(json);
            if (document.RootElement.GetArrayLength() < NightlyPageSize)
            {
                break;
            }
        }

        return NewestNightlies(entries);
    }

    // GitHub orders the releases of one day by tag name, which says nothing about their age.
    public static IReadOnlyList<UpdateEntry> NewestNightlies(IEnumerable<UpdateEntry> entries) =>
        entries.OrderByDescending(entry => entry.Date).Take(NightlyLimit).ToList();

    public static async Task<DateTimeOffset> GetCommitDateAsync(string sha, CancellationToken cancellationToken = default)
    {
        using var document = JsonDocument.Parse(await GetStringAsync(ProjectLinks.CommitApiUrl(sha), cancellationToken));
        return document.RootElement.GetProperty("commit").GetProperty("committer").GetProperty("date").GetDateTimeOffset();
    }

    public static async Task<UpdateComparison> CompareAsync(
        string baseSha,
        string headSha,
        CancellationToken cancellationToken = default) =>
        ParseComparison(await GetStringAsync(ProjectLinks.CompareApiUrl(baseSha, headSha), cancellationToken));

    public static async Task<UpdateEntry?> FindNewestUpdateAsync(
        string currentSha,
        bool includeNightly,
        CancellationToken cancellationToken = default)
    {
        var releases = GetReleasesAsync(cancellationToken);
        var nightlies = includeNightly
            ? GetNightliesAsync(cancellationToken)
            : Task.FromResult<IReadOnlyList<UpdateEntry>>([]);
        var currentDate = GetCommitDateAsync(currentSha, cancellationToken);
        await Task.WhenAll(releases, nightlies, currentDate);

        var newest = SelectNewestEntry(await releases, await nightlies, currentSha, currentDate.Result);
        if (newest is null)
        {
            return null;
        }

        var comparison = await CompareAsync(currentSha, newest.Sha, cancellationToken);
        return comparison.Status == "ahead" ? newest : null;
    }

    /// <summary>The entry committed after the running build, newest first by commit date; null when none is newer.</summary>
    public static UpdateEntry? SelectNewestEntry(
        IEnumerable<UpdateEntry> releases,
        IEnumerable<UpdateEntry> nightlies,
        string currentSha,
        DateTimeOffset currentDate) =>
        releases.Concat(nightlies)
            .Where(entry => !IsInstalled(entry, currentSha) && entry.Date > currentDate)
            .MaxBy(entry => entry.Date);

    public static async Task DownloadAndRestartAsync(
        UpdateInfo update,
        IProgress<int>? progress = null,
        CancellationToken cancellationToken = default)
    {
        if (CheckInstallable() is { } refusal)
        {
            throw refusal;
        }

        var platform = CurrentPlatform();
        if (platform.AppBundle)
        {
            await MacAppBundleUpdater.StartAsync(update, progress, cancellationToken);
            return;
        }

        var root = Path.Combine(Path.GetTempPath(), "SharpEmu.Update");
        var payload = Path.Combine(root, "payload");
        if (Directory.Exists(root))
        {
            Directory.Delete(root, recursive: true);
        }

        var launched = false;
        try
        {
            Directory.CreateDirectory(root);
            var archive = Path.Combine(root, "update" + platform.Extension);
            await DownloadVerifiedAsync(update, archive, progress, cancellationToken);

            var stagedExe = ExtractUpdateArchive(archive, payload, platform.Extension, platform.ExecutableName);

            StartReplacement(stagedExe, [ApplyArgument, Environment.ProcessId.ToString(), AppContext.BaseDirectory], payload,
                "The update installer could not be started.");
            launched = true;
        }
        finally
        {
            if (!launched)
            {
                TryDeleteDirectory(root);
            }
        }
    }

    /// <summary>
    /// Starts the update installer or the updated SharpEmu, which outlives this process, in this process's group with
    /// its stdio. On macOS through posix_spawn (<see cref="HostChildProcess"/>): this may be the x86-64 process, where a
    /// fork under Rosetta can freeze it against the GC. Its exit is still reaped should it end before this process.
    /// </summary>
    public static void StartReplacement(string file, IReadOnlyList<string> arguments, string workingDirectory, string failure)
    {
        if (OperatingSystem.IsMacOS())
        {
            var child = HostChildProcess.Start(new HostChildProcessStartInfo(file, arguments)
            {
                WorkingDirectory = workingDirectory,
                OwnProcessGroup = false,
            });
            _ = child.WhenExited().ContinueWith(_ => child.Dispose(), TaskScheduler.Default);
            return;
        }

        var start = new ProcessStartInfo(file)
        {
            UseShellExecute = false,
            WorkingDirectory = workingDirectory,
        };
        foreach (var argument in arguments)
        {
            start.ArgumentList.Add(argument);
        }

        using var process = Process.Start(start) ?? throw new InvalidOperationException(failure);
    }

    /// <summary>Runs from the downloaded executable after the old GUI exits.</summary>
    public static bool TryApply(string[] args, out int exitCode)
    {
        exitCode = 0;
        if (args.Length >= 2 && args[0] == ApplyArgument && args[1] == MacAppBundleUpdater.HelperMode)
        {
            exitCode = MacAppBundleUpdater.RunHelper(args);
            return true;
        }

        if (args.Length != 3 || args[0] != ApplyArgument)
        {
            return false;
        }

        var backup = Path.Combine(Path.GetTempPath(), $"SharpEmu.UpdateBackup-{Environment.ProcessId}");
        var changed = new List<(string Destination, string? Backup)>();
        try
        {
            if (int.TryParse(args[1], out var oldPid))
            {
                try
                {
                    if (!Process.GetProcessById(oldPid).WaitForExit(30_000))
                    {
                        throw new TimeoutException("SharpEmu did not close within 30 seconds.");
                    }
                }
                catch (ArgumentException)
                {
                    // The old process has already exited.
                }
            }

            var source = AppContext.BaseDirectory;
            var target = Path.GetFullPath(args[2]);
            Directory.CreateDirectory(backup);
            foreach (var file in Directory.EnumerateFiles(source, "*", SearchOption.AllDirectories))
            {
                var relative = Path.GetRelativePath(source, file);
                if (relative.Equals("gui-settings.json", StringComparison.OrdinalIgnoreCase) ||
                    relative.StartsWith("user" + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase) ||
                    relative.StartsWith("logs" + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase) ||
                    relative.StartsWith("Languages" + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                var destination = Path.Combine(target, relative);
                Directory.CreateDirectory(Path.GetDirectoryName(destination)!);
                string? backupFile = null;
                if (File.Exists(destination))
                {
                    backupFile = Path.Combine(backup, relative);
                    Directory.CreateDirectory(Path.GetDirectoryName(backupFile)!);
                    File.Copy(destination, backupFile, overwrite: true);
                }
                changed.Add((destination, backupFile));
                File.Copy(file, destination, overwrite: true);
                if (!OperatingSystem.IsWindows())
                {
                    File.SetUnixFileMode(destination, File.GetUnixFileMode(file));
                }
            }

            StartReplacement(Path.Combine(target, CurrentPlatform().ExecutableName), [], target,
                "The updated SharpEmu could not be started.");
            TryDeleteDirectory(backup);
        }
        catch (Exception ex)
        {
            exitCode = 1;
            foreach (var (destination, backupFile) in changed.AsEnumerable().Reverse())
            {
                try
                {
                    if (backupFile is null)
                    {
                        File.Delete(destination);
                    }
                    else if (File.Exists(backupFile))
                    {
                        Directory.CreateDirectory(Path.GetDirectoryName(destination)!);
                        File.Copy(backupFile, destination, overwrite: true);
                    }
                }
                catch
                {
                    // Best-effort rollback; the original error is more useful to the user.
                }
            }
            TryDeleteDirectory(backup);
            try
            {
                File.WriteAllText(Path.Combine(args[2], "update-error.log"), ex.ToString());
            }
            catch
            {
                // Best-effort diagnostics only.
            }
        }

        return true;
    }

    /// <summary>
    /// Downloads <paramref name="update"/> to <paramref name="destination"/> and checks its size and the SHA-256 the
    /// GitHub release API reported. Only HTTPS from <see cref="TrustedDownloadHosts"/> is followed, redirects included.
    /// </summary>
    public static async Task DownloadVerifiedAsync(
        UpdateInfo update,
        string destination,
        IProgress<int>? progress,
        CancellationToken cancellationToken,
        HttpMessageInvoker? http = null)
    {
        if (update.Sha256 is not { Length: 64 } expected)
        {
            throw new UpdateRefusedException(UpdateRefusal.MissingDigest,
                $"GitHub reports no SHA-256 digest for {update.Name}; it cannot be verified, so it is not installed.");
        }

        var url = new Uri(update.DownloadUrl);
        HttpResponseMessage? response = null;
        // A transfer that stalls for a minute fails instead of hanging until the user cancels.
        using var stall = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        stall.CancelAfter(DownloadStallTimeout);
        try
        {
            for (var hop = 0; ; hop++)
            {
                if (!IsTrustedDownloadUri(url))
                {
                    throw new UpdateRefusedException(UpdateRefusal.UntrustedUrl,
                        $"The download of {update.Name} went to {url.GetLeftPart(UriPartial.Path)}, which is not an HTTPS GitHub release host.");
                }

                using var request = new HttpRequestMessage(HttpMethod.Get, url);
                request.Headers.UserAgent.Add(new ProductInfoHeaderValue("SharpEmu", "0.0.1"));
                response = await (http ?? DownloadHttp).SendAsync(request, stall.Token);
                if ((int)response.StatusCode is >= 300 and < 400 && response.Headers.Location is { } location)
                {
                    if (hop >= MaxRedirects)
                    {
                        throw new HttpRequestException($"Too many redirects downloading {update.Name}.");
                    }

                    url = location.IsAbsoluteUri ? location : new Uri(url, location);
                    response.Dispose();
                    response = null;
                    continue;
                }

                break;
            }

            response.EnsureSuccessStatusCode();
            await using var input = await response.Content.ReadAsStreamAsync(stall.Token);
            await using var output = File.Create(destination);
            using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            var buffer = new byte[81920];
            long written = 0;
            int read;
            while ((read = await input.ReadAsync(buffer, stall.Token)) > 0)
            {
                stall.CancelAfter(DownloadStallTimeout);
                if (written + read > update.Size)
                {
                    throw new InvalidDataException($"The download of {update.Name} is larger than the {update.Size} bytes GitHub reported.");
                }

                await output.WriteAsync(buffer.AsMemory(0, read), cancellationToken);
                hash.AppendData(buffer, 0, read);
                written += read;
                progress?.Report(update.Size == 0 ? 0 : (int)(written * 100 / update.Size));
            }

            if (written != update.Size)
            {
                throw new InvalidDataException($"Downloaded {written} bytes; expected {update.Size}.");
            }

            var actual = Convert.ToHexString(hash.GetHashAndReset());
            if (!string.Equals(actual, expected, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidDataException($"SHA-256 mismatch for {update.Name}; expected {expected}, got {actual}.");
            }
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            File.Delete(destination);
            throw new TimeoutException($"The download of {update.Name} stalled for {DownloadStallTimeout.TotalSeconds:0} s.");
        }
        catch
        {
            File.Delete(destination);
            throw;
        }
        finally
        {
            response?.Dispose();
        }
    }

    public static bool IsTrustedDownloadUri(Uri url) =>
        url.IsAbsoluteUri &&
        url.Scheme == Uri.UriSchemeHttps &&
        url.IsDefaultPort &&
        string.IsNullOrEmpty(url.UserInfo) &&
        TrustedDownloadHosts.Contains(url.Host);

    /// <summary>The only download URL accepted for an asset: its release in <paramref name="repositorySlug"/>.</summary>
    public static string ExpectedAssetUrl(string repositorySlug, string tag, string name) =>
        $"https://github.com/{repositorySlug}/releases/download/{Uri.EscapeDataString(tag)}/{Uri.EscapeDataString(name)}";

    /// <summary>
    /// Releases of <paramref name="repositorySlug"/> with an asset ending in <c>-&lt;rid&gt;&lt;extension&gt;</c>. The commit
    /// comes from the "build from/for commit … (https://github.com/&lt;slug&gt;/commit/&lt;sha&gt;)" line the release workflow
    /// writes; links elsewhere in hand-written notes are ignored.
    /// </summary>
    public static IReadOnlyList<UpdateEntry> ParseReleaseEntries(string json, string rid, string extension, string repositorySlug)
    {
        var commitLinkPattern = new Regex(
            $@"\b(?:build|built) (?:from|for) commit\b[^\n]*?https://github\.com/{Regex.Escape(repositorySlug)}/commit/([0-9a-f]{{40}})\b",
            RegexOptions.CultureInvariant | RegexOptions.IgnoreCase);
        using var document = JsonDocument.Parse(json);
        var suffix = $"-{rid}{extension}";
        var entries = new List<UpdateEntry>();
        foreach (var release in document.RootElement.EnumerateArray())
        {
            if (IsDraft(release) ||
                GetString(release, "tag_name") is not { } tag ||
                GetDate(release, "published_at") is not { } published ||
                commitLinkPattern.Match(GetString(release, "body") ?? "") is not { Success: true } commit)
            {
                continue;
            }

            var sha = commit.Groups[1].Value;
            var asset = FindAsset(
                release,
                sha,
                tag,
                repositorySlug,
                name => name.StartsWith("sharpemu-", StringComparison.OrdinalIgnoreCase) &&
                        name.EndsWith(suffix, StringComparison.OrdinalIgnoreCase));
            if (asset is not null)
            {
                entries.Add(new UpdateEntry(BuildChannel.Release, tag, sha, published, asset));
            }
        }

        return entries;
    }

    public static IReadOnlyList<UpdateEntry> ParseNightlyEntries(
        string json,
        string stream,
        string extension,
        DateTimeOffset now,
        string sourceRepositorySlug,
        string nightlyRepositorySlug)
    {
        using var document = JsonDocument.Parse(json);
        var tagPattern = new Regex($"^{Regex.Escape(stream)}-([0-9a-f]{{7,40}})$", RegexOptions.CultureInvariant);
        var entries = new List<UpdateEntry>();
        foreach (var release in document.RootElement.EnumerateArray())
        {
            if (IsDraft(release) ||
                GetString(release, "tag_name") is not { } tag ||
                tagPattern.Match(tag) is not { Success: true } tagMatch)
            {
                continue;
            }

            var fields = BodyFieldPattern.Matches(GetString(release, "body") ?? "")
                .GroupBy(match => match.Groups[1].Value, StringComparer.OrdinalIgnoreCase)
                .ToDictionary(group => group.Key, group => group.First().Groups[2].Value, StringComparer.OrdinalIgnoreCase);
            // The nightly repository also carries upstream's streams; only builds of this repository count.
            if (!fields.TryGetValue("Source", out var source) ||
                !string.Equals(source, sourceRepositorySlug, StringComparison.OrdinalIgnoreCase) ||
                !fields.TryGetValue("Commit", out var sha) ||
                !FullShaPattern.IsMatch(sha) ||
                !fields.TryGetValue("Committed", out var committedText) ||
                !DateTimeOffset.TryParse(committedText, out var committed))
            {
                continue;
            }

            if (fields.TryGetValue("Expires", out var expiresText) &&
                DateTimeOffset.TryParse(expiresText, out var expires) &&
                expires <= now)
            {
                continue;
            }

            var assetName = $"sharpemu-{tag}{extension}";
            var asset = FindAsset(
                release,
                sha,
                tag,
                nightlyRepositorySlug,
                name => string.Equals(name, assetName, StringComparison.OrdinalIgnoreCase));
            if (asset is not null)
            {
                entries.Add(new UpdateEntry(BuildChannel.Nightly, tagMatch.Groups[1].Value, sha, committed, asset));
            }
        }

        return entries;
    }

    public static UpdateComparison ParseComparison(string json)
    {
        using var document = JsonDocument.Parse(json);
        var root = document.RootElement;
        var commits = new List<UpdateCommit>();
        if (root.TryGetProperty("commits", out var commitArray) && commitArray.ValueKind == JsonValueKind.Array)
        {
            foreach (var item in commitArray.EnumerateArray())
            {
                var commit = item.GetProperty("commit");
                var message = GetString(commit, "message") ?? "";
                var newline = message.IndexOf('\n');
                commits.Add(new UpdateCommit(
                    GetString(item, "sha") ?? "",
                    (newline < 0 ? message : message[..newline]).Trim(),
                    commit.TryGetProperty("author", out var author) ? GetString(author, "name") ?? "" : "",
                    commit.TryGetProperty("committer", out var committer) && GetDate(committer, "date") is { } date
                        ? date
                        : default,
                    GetString(item, "html_url") ?? ""));
            }
        }

        return new UpdateComparison(
            GetString(root, "status") ?? "",
            GetInt(root, "ahead_by"),
            GetInt(root, "behind_by"),
            GetInt(root, "total_commits"),
            commits,
            GetString(root, "html_url") ?? "");
    }

    public static void ThrowIfRateLimited(HttpResponseMessage response)
    {
        if (response.StatusCode == HttpStatusCode.TooManyRequests ||
            (response.StatusCode == HttpStatusCode.Forbidden &&
             response.Headers.TryGetValues("X-RateLimit-Remaining", out var remaining) &&
             remaining.Contains("0")))
        {
            throw new RateLimitedException();
        }
    }

    private static async Task<string> GetStringAsync(string url, CancellationToken cancellationToken)
    {
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeout.CancelAfter(CheckTimeout);
        using var response = await Http.GetAsync(url, timeout.Token);
        ThrowIfRateLimited(response);
        response.EnsureSuccessStatusCode();
        return await response.Content.ReadAsStringAsync(timeout.Token);
    }

    private static UpdateInfo? FindAsset(JsonElement release, string sha, string tag, string repositorySlug, Func<string, bool> matches)
    {
        if (!release.TryGetProperty("assets", out var assets) || assets.ValueKind != JsonValueKind.Array)
        {
            return null;
        }

        foreach (var asset in assets.EnumerateArray())
        {
            var name = GetString(asset, "name") ?? "";
            var url = GetString(asset, "browser_download_url");
            if (!matches(name) ||
                url is null ||
                !asset.TryGetProperty("size", out var size) ||
                size.ValueKind != JsonValueKind.Number)
            {
                continue;
            }

            if (!string.Equals(url, ExpectedAssetUrl(repositorySlug, tag, name), StringComparison.Ordinal))
            {
                Console.Error.WriteLine($"[UPDATER][WARN] Ignoring {name}: its download URL {url} is not a release asset of {repositorySlug}.");
                continue;
            }

            var digest = GetString(asset, "digest") ?? "";
            var sha256 = digest.StartsWith("sha256:", StringComparison.OrdinalIgnoreCase) &&
                         digest.Length == "sha256:".Length + 64 &&
                         digest["sha256:".Length..].All(Uri.IsHexDigit)
                ? digest["sha256:".Length..]
                : null;
            if (sha256 is null)
            {
                Console.Error.WriteLine($"[UPDATER][WARN] GitHub reports no SHA-256 digest for {name} ({tag}); installing it will be refused.");
            }

            return new UpdateInfo(sha, name, url, size.GetInt64(), sha256, tag);
        }

        return null;
    }

    private static bool IsDraft(JsonElement release) =>
        release.TryGetProperty("draft", out var draft) && draft.ValueKind == JsonValueKind.True;

    private static string? GetString(JsonElement element, string name) =>
        element.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.String
            ? value.GetString()
            : null;

    private static DateTimeOffset? GetDate(JsonElement element, string name) =>
        element.TryGetProperty(name, out var value) &&
        value.ValueKind == JsonValueKind.String &&
        value.TryGetDateTimeOffset(out var date)
            ? date
            : null;

    private static int GetInt(JsonElement element, string name) =>
        element.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.Number
            ? value.GetInt32()
            : 0;

    private static void TryDeleteDirectory(string path)
    {
        try
        {
            if (Directory.Exists(path)) Directory.Delete(path, recursive: true);
        }
        catch { }
    }

    /// <summary>
    /// Unpacks a flat release archive (Windows/Linux, and the macOS tarball). Both .NET extractors refuse entries
    /// and link targets outside <paramref name="payload"/> (UpdaterBundleTests covers a hostile tarball).
    /// </summary>
    public static string ExtractUpdateArchive(
        string archive,
        string payload,
        string extension,
        string executableName)
    {
        if (extension == ".zip")
        {
            ZipFile.ExtractToDirectory(archive, payload);
        }
        else
        {
            Directory.CreateDirectory(payload);
            using var compressed = File.OpenRead(archive);
            using var gzip = new GZipStream(compressed, CompressionMode.Decompress);
            TarFile.ExtractToDirectory(gzip, payload, overwriteFiles: false);
        }

        var executable = Path.Combine(payload, executableName);
        if (!File.Exists(executable))
        {
            throw new InvalidDataException($"The update archive does not contain {executableName}.");
        }

        if (!OperatingSystem.IsWindows())
        {
            File.SetUnixFileMode(executable, File.GetUnixFileMode(executable) | UnixFileMode.UserExecute);
        }

        return executable;
    }

    private static HttpClient CreateHttpClient()
    {
        var client = new HttpClient { Timeout = Timeout.InfiniteTimeSpan };
        client.DefaultRequestHeaders.UserAgent.Add(new ProductInfoHeaderValue("SharpEmu", "0.0.1"));
        client.DefaultRequestHeaders.Accept.Add(new MediaTypeWithQualityHeaderValue("application/vnd.github+json"));
        return client;
    }

    private static PlatformInfo CurrentPlatform() =>
        TryGetPlatform(out var platform)
            ? platform
            : throw new PlatformNotSupportedException("SharpEmu updates require a Windows or Linux x64 process, or macOS.");

#if SHARPEMU_NATIVE_ARM64
    private const bool TranslatesGuestCode = true;
#else
    private const bool TranslatesGuestCode = false;
#endif

    private static bool TryGetPlatform([NotNullWhen(true)] out PlatformInfo? platform)
    {
        platform = SelectPlatform(
            OperatingSystem.IsMacOS(),
            OperatingSystem.IsWindows(),
            OperatingSystem.IsLinux(),
            RuntimeInformation.ProcessArchitecture,
            MacAppBundleUpdater.FindBundleRoot(AppContext.BaseDirectory) is not null,
            TranslatesGuestCode);
        return platform is not null;
    }

    /// <summary>
    /// The release stream this installation updates from. macOS publishes one osx-x64 build in two packagings: the
    /// .app bundle zip (stream <c>osx-x64-app</c>) for a bundle, whose GUI runs as arm64, and the flat tarball
    /// (<c>osx-x64</c>) for a loose install. The native arm64 build follows streams of its own, so that it never
    /// replaces itself with the one that needs Rosetta. The process's architecture does not tell the two apart.
    /// Other platforms need the checking process itself to be x64.
    /// </summary>
    public static PlatformInfo? SelectPlatform(bool isMacOS, bool isWindows, bool isLinux, Architecture architecture, bool inAppBundle,
        bool translatesGuestCode = false) =>
        isMacOS && translatesGuestCode ? inAppBundle ? new("osx-arm64-app", ".zip", "SharpEmu", AppBundle: true) : new("osx-arm64", ".tar.gz", "SharpEmu", AppBundle: false)
        : isMacOS ? inAppBundle ? new("osx-x64-app", ".zip", "SharpEmu", AppBundle: true) : new("osx-x64", ".tar.gz", "SharpEmu", AppBundle: false)
        : architecture != Architecture.X64 ? null
        : isWindows ? new("win-x64", ".zip", "SharpEmu.exe", AppBundle: false)
        : isLinux ? new("linux-x64", ".tar.gz", "SharpEmu", AppBundle: false)
        : null;

    public sealed record PlatformInfo(string Rid, string Extension, string ExecutableName, bool AppBundle);
}
