// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.Pad;

/// <summary>
/// The launcher's end of the gamepad bridge, used only when the emulator child runs in the Windows AppContainer
/// sandbox (an AppContainer process sees no controller). The launcher passes <see cref="Handle"/> in the child's
/// handle list and <see cref="ChildEnvironment"/> in its environment, and disposes it when the child exits.
/// </summary>
public interface IGamepadBridgeHost : IDisposable
{
    /// <summary>The handle of the shared section, for the child's handle list.</summary>
    nint Handle { get; }

    /// <summary>The variable that tells the child which handle is the section.</summary>
    KeyValuePair<string, string> ChildEnvironment { get; }

    /// <summary>
    /// Hands input settings changed in the launcher to the bridge, which applies them to the controller it reads
    /// for the child (bindings, touch pad and stick settings take effect without restarting the game).
    /// </summary>
    void UpdateSettings(InputSettings settings);
}

/// <summary>
/// Starts the gamepad bridge through whichever implementation the application composed in. Upstream keeps its SDL
/// implementation here; in this fork SDL code lives in <c>SharpEmu.Adapters.Sdl</c>
/// (<c>SdlGamepadBridgeHost</c>, registered by <c>SdlPlatform.Register</c>), which the macOS build never links.
/// </summary>
public static class GamepadBridgeHost
{
    private static Func<IGamepadBridgeHost?>? _starter;

    /// <summary>Installs the bridge implementation. Called once from the composition root.</summary>
    public static void RegisterStarter(Func<IGamepadBridgeHost?> starter)
    {
        ArgumentNullException.ThrowIfNull(starter);
        Volatile.Write(ref _starter, starter);
    }

    /// <summary>
    /// Starts the bridge, or returns null (with a warning) when it cannot: the child then runs without a gamepad.
    /// </summary>
    public static IGamepadBridgeHost? TryStart()
    {
        if (!OperatingSystem.IsWindows())
        {
            return null;
        }

        if (Volatile.Read(ref _starter) is not { } starter)
        {
            Console.Error.WriteLine("[LOADER][WARN] gamepad bridge: no gamepad backend is composed into this build; the sandboxed game runs without a controller");
            return null;
        }

        return starter();
    }
}

/// <summary>
/// The launcher's view of the gamepad bridge section, the public seam the SDL adapter's bridge host drives (the section
/// layout, the command reader and the controller-audio pumps stay internal to Libs). The host writes the pad state and
/// events, applies the child's output commands and forwards its controller audio.
/// </summary>
[System.Runtime.Versioning.SupportedOSPlatform("windows")]
public sealed class GamepadBridgeLauncherSection : IDisposable
{
    private readonly GamepadBridgeSection _section;
    private readonly GamepadBridgeOutputReader _outputReader;
    private readonly GamepadBridgePcmPump[] _pcmPumps;

    private GamepadBridgeLauncherSection(GamepadBridgeSection section, Func<uint, int, bool, SharpEmu.HLE.Host.IHostAudioStream?> openBluetoothStream)
    {
        _section = section;
        _outputReader = new GamepadBridgeOutputReader(section.Memory);
        _pcmPumps = new GamepadBridgePcmPump[GamepadBridgeMemory.PcmSlotCount];
        for (var slot = 0; slot < _pcmPumps.Length; slot++)
        {
            _pcmPumps[slot] = new GamepadBridgePcmPump(section.Memory, slot, openBluetoothStream);
        }
    }

    /// <summary>
    /// A zeroed, initialized section; <paramref name="openBluetoothStream"/> opens the pad's Bluetooth audio stream for
    /// the controller audio the child writes. Throws <see cref="InvalidOperationException"/> when it cannot be created.
    /// </summary>
    public static GamepadBridgeLauncherSection Create(Func<uint, int, bool, SharpEmu.HLE.Host.IHostAudioStream?> openBluetoothStream) =>
        new(GamepadBridgeSection.Create(), openBluetoothStream);

    /// <summary>The handle of the shared section, for the child's handle list (inheritable only inside the launcher's InheritScope).</summary>
    public nint Handle => _section.Handle;

    /// <summary>The variable that tells the child which handle is the section.</summary>
    public KeyValuePair<string, string> ChildEnvironment =>
        new(GamepadBridgeClient.EnvironmentVariable, ((long)_section.Handle).ToString(System.Globalization.CultureInfo.InvariantCulture));

    /// <summary>The DualSense pads the child's controller audio may use.</summary>
    public SharpEmu.HLE.Host.HostControllerPads AudioPads
    {
        get => _section.Memory.AudioPads;
        set => _section.Memory.AudioPads = value;
    }

    public void WriteInput(in SharpEmu.HLE.Host.HostGamepadState state, string? name, string? guid = null) =>
        _section.Memory.WriteInput(state, name, guid);

    public void WriteDisconnected() => _section.Memory.WriteDisconnected();

    public void PushEvent(in BridgeEvent entry) => _section.Memory.PushEvent(entry);

    /// <summary>Applies the child's new output commands to <paramref name="target"/> and its raw controller effects to <paramref name="effects"/>.</summary>
    public int PollOutput(IHostGamepadOutput target, IHostControllerEffectSink? effects) => _outputReader.Poll(target, effects);

    /// <summary>Forwards the controller audio the child wrote since the last poll.</summary>
    public void PollAudio()
    {
        foreach (var pump in _pcmPumps)
        {
            pump.Poll();
        }
    }

    /// <summary>Closes the launcher's controller-audio streams (the pad went away or the bridge stops); a later <see cref="PollAudio"/> reopens them.</summary>
    public void ReleaseAudio()
    {
        foreach (var pump in _pcmPumps)
        {
            pump.Dispose();
        }
    }

    public void Dispose() => _section.Dispose();
}
