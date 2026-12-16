// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;

namespace SharpEmu.Libs.Pad;

public static class LiveInputSettings
{
    private static readonly long ChannelCheckTicks = Stopwatch.Frequency / 20;
    private static InputSettings? _current;
    private static int _version;
    private static IGameInputSettingsChannel? _channel;
    private static bool _channelOpened;
    private static readonly object ChannelGate = new();
    private static long _nextChannelCheck;
    private static ActiveController? _activeController;

    public sealed record ActiveController(string Guid, string Name);

    public static InputSettings Current => Volatile.Read(ref _current) ?? InitializeFromEnvironment();

    public static int Version => Volatile.Read(ref _version);

    public static ActiveController? Controller => Volatile.Read(ref _activeController);

    public static void Apply(InputSettings settings, bool sendToLauncher)
    {
        Volatile.Write(ref _current, settings);
        KeyboardLayout.Configure(settings);
        MouseLook.Configure(settings);
        Interlocked.Increment(ref _version);
        if (!sendToLauncher)
        {
            return;
        }

        if (HasLauncherChannel && _channel is { } channel)
        {
            channel.SendToLauncher(settings);
        }
        else
        {
            // No launcher to carry the change (a CLI launch): the split's GPU process, which reads the pad, is told
            // directly. With a launcher the change reaches it through the launcher's channel instead.
            PeerForwarder?.Invoke(settings);
        }
    }

    /// <summary>
    /// Set by the split's guest process: a change made here (the in-game menu) for the GPU process when no launcher
    /// channel carries it.
    /// </summary>
    public static Action<InputSettings>? PeerForwarder { get; set; }

    /// <summary>Whether the launcher handed this process a live settings channel (opened on first use).</summary>
    public static bool HasLauncherChannel
    {
        get
        {
            EnsureChannel();
            return _channel is not null;
        }
    }

    // The menu thread (Apply), the window or split input thread (Poll) and the split's session can all ask first: the
    // channel is opened once, under the gate.
    private static void EnsureChannel()
    {
        if (Volatile.Read(ref _channelOpened))
        {
            return;
        }

        lock (ChannelGate)
        {
            if (!_channelOpened)
            {
                // Whichever channel the launcher handed this process (InputSettingsChannels); none when started without one.
                _channel = InputSettingsChannels.OpenForGame();
                Volatile.Write(ref _channelOpened, true);
            }
        }
    }

    public static void Poll(long now)
    {
        if (now < _nextChannelCheck)
        {
            return;
        }

        _nextChannelCheck = now + ChannelCheckTicks;
        EnsureChannel();

        if (_channel is { } channel && channel.TryReceiveFromLauncher(out var settings) && settings is not null)
        {
            Apply(settings, sendToLauncher: false);
        }
    }

    internal static void Attach(IGameInputSettingsChannel? channel)
    {
        lock (ChannelGate)
        {
            _channel = channel;
            Volatile.Write(ref _channelOpened, true);
        }
    }

    public static void SetActiveController(string? guid, string? name)
    {
        var current = Volatile.Read(ref _activeController);
        if (guid is null)
        {
            Volatile.Write(ref _activeController, null);
        }
        else if (current is null || !string.Equals(current.Guid, guid, StringComparison.OrdinalIgnoreCase) || current.Name != name)
        {
            Volatile.Write(ref _activeController, new ActiveController(guid, name ?? string.Empty));
        }
    }

    private static InputSettings InitializeFromEnvironment()
    {
        var settings = InputSettings.FromEnvironment();
        return Interlocked.CompareExchange(ref _current, settings, null) ?? settings;
    }
}
