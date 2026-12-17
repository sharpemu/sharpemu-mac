// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE.Host.Sandbox;
using SharpEmu.Libs.Pad;
using Xunit;

namespace SharpEmu.Libs.Tests.Pad;

[Collection(HostWindowInputCollection.Name)]
public sealed class LiveInputSettingsTests : IDisposable
{
    private readonly string _dataRoot = Path.Combine(Path.GetTempPath(), $"sharpemu-input-channel-{Guid.NewGuid():N}");

    public void Dispose()
    {
        if (Directory.Exists(_dataRoot))
        {
            Directory.Delete(_dataRoot, recursive: true);
        }
    }

    // The launcher's end and the game's end of whichever channel this platform uses, connected.
    private (ILauncherInputSettingsChannel Launcher, IGameInputSettingsChannel Game, List<string> Output) Connect()
    {
        var launcher = InputSettingsChannels.CreateForLaunch(_dataRoot)!;
        var output = new List<string>();
        IGameInputSettingsChannel game = launcher switch
        {
            InputSettingsFileChannel file => InputSettingsFileChannel.Open(file.Path, output.Add)!,
            _ when OperatingSystem.IsWindows() => InputSettingsChannel.Open(((InputSettingsChannel)launcher).Handle)!,
            _ => throw new InvalidOperationException("no channel"),
        };
        return (launcher, game, output);
    }

    // Reads through HostPlatform.Current, which the macOS host creates only in an x64 process (MacOSHost.Create).
    [NativeX64Fact]
    public void ALauncherChangeReachesTheNextPadReadOfTheRunningGame()
    {
        const int m = 0x4D;
        var (launcher, game, _) = Connect();
        using var launcherEnd = launcher;
        using var gameEnd = game;
        LiveInputSettings.Attach(game);
        HostWindowInput.Connect();
        try
        {
            HostWindowInput.SetKey(m, true);
            Assert.Equal(0u, PadExports.ReadHostDialogState().Buttons);

            launcher.SendToGame(new InputSettings { Keyboard = new Dictionary<string, int[]> { ["a"] = [m] } }.Normalize());
            LiveInputSettings.Poll(Stopwatch.GetTimestamp() + Stopwatch.Frequency * 60);

            Assert.Equal(OrbisPadButton.Cross, PadExports.ReadHostDialogState().Buttons);
        }
        finally
        {
            HostWindowInput.Disconnect();
            LiveInputSettings.Attach(null);
            LiveInputSettings.Apply(new InputSettings(), sendToLauncher: false);
        }
    }

    [Fact]
    public void AnInGameChangeReachesTheLauncher()
    {
        var (launcher, game, output) = Connect();
        using var launcherEnd = launcher;
        using var gameEnd = game;
        var guid = new string('a', 32);
        game.SendToLauncher(new InputSettings { Gamepads = [new GamepadProfile { Guid = guid, LeftDeadZone = 25 }] });

        // Off Windows the game answers on its standard output, which the launcher reads line by line.
        foreach (var line in output)
        {
            Assert.True(launcher.OfferOutputLine(line));
        }

        Assert.True(launcher.TryReceiveFromGame(out var received));
        Assert.Equal(25, received!.Find(guid)!.LeftDeadZone);
        Assert.False(launcher.TryReceiveFromGame(out _));
    }

    [Fact]
    public void TheGameReadsEachUpdateOnceAndOnlyWholeUpdates()
    {
        if (OperatingSystem.IsWindows())
        {
            return; // the section channel shares the slot code covered below
        }

        using var launcher = InputSettingsFileChannel.Create(_dataRoot);
        using var game = InputSettingsFileChannel.Open(launcher.Path)!;
        Assert.False(game.TryReceiveFromLauncher(out _));

        launcher.SendToGame(new InputSettings { MouseSensitivity = 150 });
        Assert.True(game.TryReceiveFromLauncher(out var first));
        Assert.Equal(150, first!.MouseSensitivity);
        Assert.False(game.TryReceiveFromLauncher(out _));

        // A writer hammering the slot: every read is one of the written values, never a mix or a parse failure.
        // The writer has a thread of its own: a pool task can wait longer than the whole test for a thread when the
        // pool is busy with other tests, and then nothing is written at all. The reader goes on for half a second and
        // until it has read some updates, with a ceiling that only a channel delivering nothing reaches.
        using var stop = new CancellationTokenSource();
        var writer = new Thread(() =>
        {
            var value = InputSettings.MinimumMouseSensitivity;
            while (!stop.IsCancellationRequested)
            {
                var settings = new InputSettings { MouseSensitivity = value, Gamepads = [new GamepadProfile { Guid = new string('b', 32), Name = new string('n', value) }] };
                launcher.SendToGame(settings);
                value = value >= InputSettings.MaximumMouseSensitivity ? InputSettings.MinimumMouseSensitivity : value + 1;
                GcSafePoint.Poll();
            }
        }) { IsBackground = true };
        writer.Start();
        var reads = 0;
        var deadline = Stopwatch.StartNew();
        while (deadline.ElapsedMilliseconds < 500 || (reads < 16 && deadline.ElapsedMilliseconds < 20_000))
        {
            if (game.TryReceiveFromLauncher(out var settings))
            {
                reads++;
                var profile = Assert.Single(settings!.Gamepads);
                Assert.Equal(settings.MouseSensitivity, profile.Name.Length);
            }
        }

        stop.Cancel();
        writer.Join();
        Assert.True(reads >= 16, $"{reads} updates were read in {deadline.ElapsedMilliseconds} ms");
    }

    [Fact]
    public void TheChannelFileIsReadOnlyToTheGameAndRemovedWithTheLauncherEnd()
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        var launcher = InputSettingsFileChannel.Create(_dataRoot);
        Assert.Equal(SandboxPlan.InputChannelVariable, InputSettingsFileChannel.EnvironmentVariable);
        Assert.Equal(new KeyValuePair<string, string>(InputSettingsFileChannel.EnvironmentVariable, launcher.Path), launcher.ChildEnvironment);
        Assert.Equal(InputSettingsFileChannel.DirectoryFor(_dataRoot), Path.GetDirectoryName(launcher.Path));
        using (var game = InputSettingsFileChannel.Open(launcher.Path)!)
        {
            // The game's end never writes the file: its sends go to standard output.
            game.SendToGame(new InputSettings { MouseSensitivity = 300 });
            Assert.False(game.TryReceiveFromLauncher(out _));
        }

        launcher.Dispose();
        Assert.False(File.Exists(launcher.Path));
    }

    [Fact]
    public void AFileFromALauncherThatIsGoneIsRemovedAndAForeignFileIsRefused()
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        var directory = InputSettingsFileChannel.DirectoryFor(_dataRoot);
        Directory.CreateDirectory(directory);
        var abandoned = Path.Combine(directory, "2147480000-dead.bin");
        File.WriteAllBytes(abandoned, new byte[128 * 1024]);
        var before = InputSettingsFileChannel.UnreadableChannels;

        Assert.Null(InputSettingsFileChannel.Open(abandoned));
        Assert.True(InputSettingsFileChannel.UnreadableChannels > before);
        Assert.Null(InputSettingsFileChannel.Open(Path.Combine(directory, "missing.bin")));

        using var launcher = InputSettingsFileChannel.Create(_dataRoot);
        Assert.False(File.Exists(abandoned));
    }

    [Theory]
    [InlineData("truncated")]
    [InlineData("mac")]
    [InlineData("length")]
    [InlineData("garbage")]
    [InlineData("forged")]
    [InlineData("mixed")]
    public void ADamagedOrForgedLineFromTheGameIsDroppedCountedAndNotShown(string damage)
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        using var launcher = InputSettingsFileChannel.Create(_dataRoot);
        var output = new List<string>();
        using var game = InputSettingsFileChannel.Open(launcher.Path, output.Add)!;
        game.SendToLauncher(new InputSettings { MouseSensitivity = 222 });
        var line = Assert.Single(output);
        var parts = line[InputSettingsFileChannel.LinePrefix.Length..].Split(' ');
        var damaged = damage switch
        {
            "truncated" => line[..^8],
            "mac" => $"{InputSettingsFileChannel.LinePrefix}{parts[0]} {parts[1]} {new string('0', 32)} {parts[3]}",
            "length" => $"{InputSettingsFileChannel.LinePrefix}{parts[0]} {int.Parse(parts[1]) + 1} {parts[2]} {parts[3]}",
            "garbage" => InputSettingsFileChannel.LinePrefix + "not a message",
            // Guest printf output shares the stream: without the launch key a well-formed line does not pass.
            "forged" => InputSettingsFileChannel.EncodeLine(new InputSettings { MouseSensitivity = 10 }, 0, new byte[32]),
            _ => "[GUEST] " + line,
        };
        var before = InputSettingsFileChannel.RejectedLines;

        Assert.True(launcher.OfferOutputLine(damaged));
        Assert.False(launcher.TryReceiveFromGame(out _));
        Assert.Equal(before + 1, InputSettingsFileChannel.RejectedLines);

        Assert.False(launcher.OfferOutputLine("[PAD][INFO] an ordinary log line"));
        Assert.True(launcher.OfferOutputLine(line));
        Assert.True(launcher.TryReceiveFromGame(out var settings));
        Assert.Equal(222, settings!.MouseSensitivity);
    }

    [Fact]
    public void AGameChangeBasedOnReplacedLauncherSettingsIsDropped()
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        using var launcher = InputSettingsFileChannel.Create(_dataRoot);
        var output = new List<string>();
        using var game = InputSettingsFileChannel.Open(launcher.Path, output.Add)!;
        launcher.SendToGame(new InputSettings { MouseSensitivity = 120 });
        Assert.True(game.TryReceiveFromLauncher(out _));

        // The game answers from the update it read, while the user changes something else in the launcher.
        game.SendToLauncher(new InputSettings { MouseSensitivity = 120, InvertMouseY = true });
        launcher.SendToGame(new InputSettings { MouseSensitivity = 300 });
        var stale = InputSettingsFileChannel.StaleLines;

        Assert.True(launcher.OfferOutputLine(Assert.Single(output)));
        Assert.False(launcher.TryReceiveFromGame(out _));
        Assert.Equal(stale + 1, InputSettingsFileChannel.StaleLines);

        // Once the game has read the newer update, its answers are taken again.
        Assert.True(game.TryReceiveFromLauncher(out var newer));
        Assert.Equal(300, newer!.MouseSensitivity);
        output.Clear();
        game.SendToLauncher(newer);
        Assert.True(launcher.OfferOutputLine(Assert.Single(output)));
        Assert.True(launcher.TryReceiveFromGame(out var taken));
        Assert.Equal(300, taken!.MouseSensitivity);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(100)]
    [InlineData(65607)]
    public void ATruncatedChannelFileIsRefusedAndCounted(int length)
    {
        var directory = InputSettingsFileChannel.DirectoryFor(_dataRoot);
        Directory.CreateDirectory(directory);
        var path = Path.Combine(directory, "1-short.bin");
        File.WriteAllBytes(path, new byte[length]);
        var before = InputSettingsFileChannel.UnreadableChannels;

        Assert.Null(InputSettingsFileChannel.Open(path));
        Assert.Equal(before + 1, InputSettingsFileChannel.UnreadableChannels);
    }

    [Fact]
    public void EachLaunchHasItsOwnKey()
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        using var first = InputSettingsFileChannel.Create(_dataRoot);
        using var second = InputSettingsFileChannel.Create(_dataRoot);
        using var game = InputSettingsFileChannel.Open(first.Path)!;
        Assert.Equal(32, first.Key.Length);
        Assert.False(first.Key.SequenceEqual(second.Key));
        Assert.True(first.Key.SequenceEqual(game.Key));
    }
}
