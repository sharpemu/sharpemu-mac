// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Codec;
using Xunit;

namespace SharpEmu.Libs.Tests.Codec;

/// <summary>
/// The FFmpeg side of sceVdecsw HEVC (codec 974921, upstream's TLOU1 boot fix): a real HEVC access unit decodes to an
/// NV12 picture of its coded size. The FFmpeg libraries ship with the app (plugins/ beside the executable), not with
/// the test output, so the test runs only where plugins/libavcodec is present and returns early elsewhere.
/// </summary>
public sealed class VdecswHevcFfmpegTests
{
    // One 64x64 key frame (testsrc, libx265 keyint=1), Annex-B: VPS, SPS, PPS, SEI, IDR slice.
    private const string HevcKeyFrame =
        "AAAAAUABDAH//wQIAAADAJ+oAAADAAAeugJAAAAAAUIBAQQIAAADAJ+oAAADAAAeoCCBBZbqSTK8BaAgAAADACAAAAMAIQAAAAFEAcFysCJAAA" +
        "ABTgEF////////////ISyi3gm1F0fbu1Wk/n/C/E54MjY1IChidWlsZCAyMjQpIC0gNC40OltNYWMgT1MgWF1bY2xhbmcgMjEuMC4wXVs2NCBi" +
        "aXRdIDhiaXQrMTBiaXQrMTJiaXQgLSBILjI2NS9IRVZDIGNvZGVjIC0gQ29weXJpZ2h0IDIwMTMtMjAxOCAoYykgTXVsdGljb3Jld2FyZSwgSW" +
        "5jIC0gaHR0cDovL3gyNjUub3JnIC0gb3B0aW9uczogY3B1aWQ9OTggZnJhbWUtdGhyZWFkcz0xIG5vLXdwcCBuby1wbW9kZSBuby1wbWUgbm8t" +
        "cHNuciBuby1zc2ltIGxvZy1sZXZlbD0tMSBiaXRkZXB0aD04IGlucHV0LWNzcD0xIGZwcz0xLzEgaW5wdXQtcmVzPTY0eDY0IGludGVybGFjZT" +
        "0wIHRvdGFsLWZyYW1lcz0wIGxldmVsLWlkYz0wIGhpZ2gtdGllcj0xIHVoZC1iZD0wIHJlZj0xIG5vLWFsbG93LW5vbi1jb25mb3JtYW5jZSBy" +
        "ZXBlYXQtaGVhZGVycyBhbm5leGIgbm8tYXVkIG5vLWVvYiBuby1lb3Mgbm8taHJkIGluZm8gaGFzaD0wIHRlbXBvcmFsLWxheWVycz0wIG5vLW" +
        "9wZW4tZ29wIG1pbi1rZXlpbnQ9MSBrZXlpbnQ9MSBnb3AtbG9va2FoZWFkPTAgYmZyYW1lcz0wIGItYWRhcHQ9MCBuby1iLXB5cmFtaWQgYmZy" +
        "YW1lLWJpYXM9MCByYy1sb29rYWhlYWQ9MCBsb29rYWhlYWQtc2xpY2VzPTAgc2NlbmVjdXQ9MCBuby1oaXN0LXNjZW5lY3V0IHJhZGw9MCBuby" +
        "1zcGxpY2Ugbm8taW50cmEtcmVmcmVzaCBjdHU9NjQgbWluLWN1LXNpemU9OCBuby1yZWN0IG5vLWFtcCBtYXgtdHUtc2l6ZT0zMiB0dS1pbnRl" +
        "ci1kZXB0aD0xIHR1LWludHJhLWRlcHRoPTEgbGltaXQtdHU9MCByZG9xLWxldmVsPTAgZHluYW1pYy1yZD0wLjAwIG5vLXNzaW0tcmQgc2lnbm" +
        "hpZGUgbm8tdHNraXAgbnItaW50cmE9MCBuci1pbnRlcj0wIG5vLWNvbnN0cmFpbmVkLWludHJhIHN0cm9uZy1pbnRyYS1zbW9vdGhpbmcgbWF4" +
        "LW1lcmdlPTMgbGltaXQtcmVmcz0xIG5vLWxpbWl0LW1vZGVzIG1lPTEgc3VibWU9MiBtZXJhbmdlPTU3IHRlbXBvcmFsLW12cCBuby1mcmFtZS" +
        "1kdXAgbm8taG1lIG5vLXdlaWdodHAgbm8td2VpZ2h0YiBuby1hbmFseXplLXNyYy1waWNzIGRlYmxvY2s9MDowIHNhbyBuby1zYW8tbm9uLWRl" +
        "YmxvY2sgcmQ9MyBzZWxlY3RpdmUtc2FvPTQgZWFybHktc2tpcCByc2tpcCBuby1mYXN0LWludHJhIG5vLWludHJhLTY0eDY0IG5vLXRza2lwLW" +
        "Zhc3Qgbm8tY3UtbG9zc2xlc3MgYi1pbnRyYSBuby1tbC1jdHUtcHJlZCBuby1zcGxpdHJkLXNraXAgcmRwZW5hbHR5PTAgcHN5LXJkPTIuMDAg" +
        "cHN5LXJkb3E9MC4wMCBuby1yZC1yZWZpbmUgbm8tbG9zc2xlc3MgY2JxcG9mZnM9MCBjcnFwb2Zmcz0wIHJjPWNyZiBjcmY9MjguMCBxY29tcD" +
        "0wLjYwIHFwc3RlcD00IHN0YXRzLXdyaXRlPTAgc3RhdHMtcmVhZD0wIGlwcmF0aW89MS40MCBhcS1tb2RlPTIgYXEtc3RyZW5ndGg9MS4wMCBu" +
        "by1jdXRyZWUgem9uZS1jb3VudD0wIG5vLXN0cmljdC1jYnIgcWctc2l6ZT0zMiBuby1yYy1ncmFpbiBxcG1heD02OSBxcG1pbj0wIG5vLWNvbn" +
        "N0LXZidiBzYXI9MSBvdmVyc2Nhbj0wIHZpZGVvZm9ybWF0PTUgcmFuZ2U9MCBjb2xvcnByaW09MiB0cmFuc2Zlcj0yIGNvbG9ybWF0cml4PTIg" +
        "Y2hyb21hbG9jPTAgZGlzcGxheS13aW5kb3c9MCBjbGw9MCwwIG1pbi1sdW1hPTAgbWF4LWx1bWE9MjU1IGxvZzItbWF4LXBvYy1sc2I9OCB2dW" +
        "ktdGltaW5nLWluZm8gdnVpLWhyZC1pbmZvIHNsaWNlcz0xIG5vLW9wdC1xcC1wcHMgbm8tb3B0LXJlZi1saXN0LWxlbmd0aC1wcHMgbm8tbXVs" +
        "dGktcGFzcy1vcHQtcnBzIHNjZW5lY3V0LWJpYXM9MC4wNSBuby1vcHQtY3UtZGVsdGEtcXAgbm8tYXEtbW90aW9uIG5vLWhkcjEwIG5vLWhkcj" +
        "EwLW9wdCBuby1kaGRyMTAtb3B0IG5vLWlkci1yZWNvdmVyeS1zZWkgYW5hbHlzaXMtcmV1c2UtbGV2ZWw9MCBhbmFseXNpcy1zYXZlLXJldXNl" +
        "LWxldmVsPTAgYW5hbHlzaXMtbG9hZC1yZXVzZS1sZXZlbD0wIHNjYWxlLWZhY3Rvcj0wIHJlZmluZS1pbnRyYT0wIHJlZmluZS1pbnRlcj0wIH" +
        "JlZmluZS1tdj0xIHJlZmluZS1jdHUtZGlzdG9ydGlvbj0wIG5vLWxpbWl0LXNhbyBjdHUtaW5mbz0wIG5vLWxvd3Bhc3MtZGN0IHJlZmluZS1h" +
        "bmFseXNpcy10eXBlPTAgY29weS1waWM9MSBtYXgtYXVzaXplLWZhY3Rvcj0xLjAgbm8tc2VpLXVkdS1yYXcgbm8tZHluYW1pYy1yZWZpbmUgbm" +
        "8tc2luZ2xlLXNlaSBuby1oZXZjLWFxIG5vLXN2dCBuby1maWVsZCBxcC1hZGFwdGF0aW9uLXJhbmdlPTEuMDAgc2NlbmVjdXQtYXdhcmUtcXA9" +
        "MGNvbmZvcm1hbmNlLXdpbmRvdy1vZmZzZXRzIHJpZ2h0PTAgYm90dG9tPTAgZGVjb2Rlci1tYXgtcmF0ZT0wIG5vLXZidi1saXZlLW11bHRpLX" +
        "Bhc3Mgbm8tbWNzdGYgbm8tc2JyYyBuby1mcmFtZS1yY4AAAAEoAa94pHhHOw1dH+6km73xCg6xDRrrXHwhVRFqo9JV+bnu3/ujzdCEZKIVDGGS" +
        "Pc8EdRAWtm1JQFbm3V49/selqYKO1//+k2Gob0FihWWDsnucc/PRKVaCxHQQVwzB3mK8aRONYe9rP0l5Rw4dvkN2OXGT+s6UCwQDn2O2cXkC3F" +
        "P6c14V4yJ+9hvBpLbrJ+xS8GQClmyyLx9ec16kE4+woiWz5SOUsxvYoUyDJERFUUddhKiuA/pziSgZOoU/uhQZ3RpsG/d5o08LUZhVbIzQQDp2" +
        "5ECax8RI2CHO1/YSRuEYXV9PYNsNARPRM18Yln0fZTVe8Tq02eUuUJJNVs/auD02HwiO16//0y5wuYtU7fL1bfCn3IQYLS0wlJNnljvX6LT2BK" +
        "FHL3iSXzV0zFA4D8LGnUuDVSUCvk6Catq09vyMY8kW0vP+Pt8sfqygEOihBO80dVoNVioccqQuWrXR405y5VXFSvC6vQg3Ux/XjgDHgx6sfGDS" +
        "yHeZN8V6LeUhkKl65inU0v5DoHUV14Gnvcb3qLFzh5L9+NBoUGHwWr66XZY1fYq+s13crW4eFyE//7CrLquT+JzTbIKevVb8bojpgOUtzXbZ13" +
        "1UhknNsyDAIeWtx0Ft9vJYF5ffjwACTUECCyyLTbmo8PGejOsI/Nh2JlnNsAz2fXhjjSD6+tZ65wa9+OWxY7VEgbpVUshrTUHXlBwk9FmCepJA" +
        "O8JIbfYE/maNBna6/w6ngBLwYhFn7ih+/wYq/gM8cxryNx5zTrvZgTNhW7XZGvGO4jw1JWZaSqJvzENlS8kzO71JjhYsww8O57+VNh+JUy5FJD" +
        "pAmlapIYY3YnP6ol/vrOi0T1dHXpXgfsB0ovZcsv5ssjJ4z2MnrZ5+QqDg0eT6XHIdtms7ZT9rHbqLV4A=";

    [Fact]
    public void AHevcKeyFrameDecodesToAnNv12PictureOfItsCodedSize()
    {
        var plugins = Path.Combine(AppContext.BaseDirectory, "plugins");
        if (!Directory.Exists(plugins) || !Directory.EnumerateFiles(plugins, "libavcodec*").Any())
        {
            return;
        }

        using var codec = FfmpegVdecswCodec.TryCreate(VdecswExports.CodecTypeHevc);
        Assert.NotNull(codec);
        var pictures = new List<Videodec2DecodedFrame>();
        Assert.True(codec!.Decode(Convert.FromBase64String(HevcKeyFrame), pts: 1234, dts: 1234, attachedData: 0x55,
            out var picture));
        if (picture is not null)
        {
            pictures.Add(picture);
        }

        codec.Drain(pictures);
        var decoded = Assert.Single(pictures);
        Assert.False(decoded.ErrorFrame);
        Assert.Equal(64u, decoded.Width);
        Assert.Equal(64u, decoded.Height);
        Assert.True(decoded.Pitch >= 64u);
        Assert.True(decoded.Nv12.Length >= (int)(decoded.Pitch * 64 * 3 / 2));
        Assert.Equal(1234UL, decoded.Pts);
        Assert.Equal(0x55UL, decoded.AttachedData);
        // testsrc is not flat: the luma plane carries more than one value.
        Assert.True(decoded.Nv12.AsSpan(0, (int)(decoded.Pitch * 64)).ToArray().Distinct().Count() > 4);
    }
}
