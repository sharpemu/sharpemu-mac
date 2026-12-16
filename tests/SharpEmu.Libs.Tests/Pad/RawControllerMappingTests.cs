// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Host;
using SharpEmu.Libs.Pad;
using Xunit;

namespace SharpEmu.Libs.Tests.Pad;

/// <summary>SDL mapping syntax evaluated without SDL: the semantics the GameController backend relies on.</summary>
public sealed class RawControllerMappingTests
{
    private static RawControllerInputs Raw(int buttons = 8, int axes = 6, int hats = 1)
    {
        var inputs = new RawControllerInputs();
        inputs.Resize(buttons, axes, hats);
        return inputs;
    }

    private static HostGamepadState Map(string bindings, RawControllerInputs inputs, StickDeadZones deadZones = default, TouchPadBindings touchPad = default) =>
        RawControllerMapping.Parse(bindings).Map(inputs, deadZones, touchPad, "test pad");

    [Fact]
    public void ButtonsAndHatsDriveHalfAxesToTheirEnds()
    {
        var inputs = Raw();
        inputs.Buttons[1] = true;
        Assert.Equal((byte)0, Map("-leftx:b1,+leftx:b2", inputs).LeftX);
        inputs.Buttons[1] = false;
        inputs.Buttons[2] = true;
        Assert.Equal((byte)255, Map("-leftx:b1,+leftx:b2", inputs).LeftX);
        inputs.Buttons[2] = false;
        Assert.Equal((byte)128, Map("-leftx:b1,+leftx:b2", inputs).LeftX);

        inputs.Hats[0] = 4;
        Assert.Equal((byte)255, Map("+lefty:h0.4", inputs).LeftY);
        Assert.Equal(HostGamepadButtons.Down, Map("dpdown:h0.4,dpup:h0.1", inputs).Buttons);
    }

    [Fact]
    public void AFullAxisDrivesATriggerOverItsWholeTravelAndAHalfAxisOverItsHalf()
    {
        var inputs = Raw();
        inputs.Axes[4] = short.MinValue;
        Assert.Equal((byte)0, Map("lefttrigger:a4", inputs).LeftTrigger);
        inputs.Axes[4] = 0;
        Assert.Equal((byte)127, Map("lefttrigger:a4", inputs).LeftTrigger);
        Assert.Equal(HostGamepadButtons.L2, Map("lefttrigger:a4", inputs).Buttons);
        inputs.Axes[4] = short.MaxValue;
        Assert.Equal((byte)255, Map("lefttrigger:a4", inputs).LeftTrigger);

        inputs.Axes[2] = -20000;
        Assert.Equal((byte)0, Map("righttrigger:+a2", inputs).RightTrigger);
        Assert.True(Map("righttrigger:-a2", inputs).RightTrigger > 150);
    }

    [Fact]
    public void AnAxisPressesAButtonPastTheMiddleOfItsInputRange()
    {
        var inputs = Raw();
        inputs.Axes[3] = 16000;
        Assert.Equal(HostGamepadButtons.None, Map("a:+a3", inputs).Buttons);
        inputs.Axes[3] = 17000;
        Assert.Equal(HostGamepadButtons.Cross, Map("a:+a3", inputs).Buttons);
        inputs.Axes[3] = -17000;
        Assert.Equal(HostGamepadButtons.Cross, Map("a:-a3", inputs).Buttons);
        Assert.Equal(HostGamepadButtons.Cross, Map("a:a3~", inputs).Buttons);
    }

    [Fact]
    public void AnInvertedStickAxisIsNegatedAndDeadZonesApplyAfterTheMapping()
    {
        var inputs = Raw();
        inputs.Axes[0] = 3000;
        Assert.Equal(RawControllerMapping.ToStickByte(-3000), Map("leftx:a0~", inputs).LeftX);
        Assert.Equal((byte)128, Map("leftx:a0~", inputs, new StickDeadZones(0.2f, 0)).LeftX);
        Assert.NotEqual((byte)128, Map("rightx:a0", inputs, new StickDeadZones(0.2f, 0)).RightX);
    }

    [Fact]
    public void SdlMetadataAndInputsThePs5PadLacksAreIgnoredAndUnknownFieldsReported()
    {
        var mapping = RawControllerMapping.Parse("a:b0,platform:Mac OS X,crc:1234,paddle1:b5,misc2:b6,bogus:b1,b:z9,+lefttrigger:a4,:b3");
        Assert.Equal(["bogus:b1", "b:z9", "+lefttrigger:a4", ":b3"], mapping.RejectedFields);
        var inputs = Raw();
        inputs.Buttons[0] = true;
        inputs.Buttons[5] = true;
        Assert.Equal(HostGamepadButtons.Cross, mapping.Map(inputs, default, default, "test pad").Buttons);
    }

    [Fact]
    public void TouchPadHalvesAndMissingElementsUseTheSdlThresholds()
    {
        var inputs = Raw(buttons: 4);
        inputs.Axes[5] = 1;
        var touch = new TouchPadBindings(JoystickSource.Parse("b3"), JoystickSource.Parse("a5"));
        inputs.Buttons[3] = true;
        Assert.Equal(HostGamepadButtons.TouchPadLeft | HostGamepadButtons.TouchPadRight, Map(string.Empty, inputs, touchPad: touch).Buttons);

        var mapping = RawControllerMapping.Parse("a:b7,b:b1");
        Assert.Equal(1, mapping.CountMissingSources(inputs));
        Assert.False(JoystickSource.Parse("b7").Exists(inputs));
        Assert.False(JoystickSource.Parse("b7").IsHeld(inputs));
    }

    [Fact]
    public void ByteConversionsMatchTheSdlAdapter()
    {
        foreach (var value in new short[] { short.MinValue, -16384, -1, 0, 1, 12345, short.MaxValue })
        {
            Assert.Equal(SharpEmu.Adapters.Sdl.Input.SdlGamepadStateReader.ToStickByte(value), RawControllerMapping.ToStickByte(value));
            Assert.Equal(SharpEmu.Adapters.Sdl.Input.SdlGamepadStateReader.ToTriggerByte(value), RawControllerMapping.ToTriggerByte(value));
        }
    }
}
