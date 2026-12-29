// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.Core.Memory;
using SharpEmu.Core.Patches;

namespace SharpEmu.Core.Loader;

/// <summary>
/// Per-title display-size patches, chosen by <see cref="EnvironmentVariable"/>:
/// <list type="bullet">
/// <item>unset or <c>1</c>: rewrite every compiled 3840x2160 size to the display while the
/// title stays in its 4K mode. The fastest. The UI lays itself out on the shrunken canvas, and
/// for Demon's Souls <see cref="ImageScaleSitesFor"/> keeps the images it sizes from their 4K
/// textures in proportion to it.</item>
/// <item><c>mode</c>: run the title in its own HD display mode, held there
/// (<see cref="DisplayModeProfile"/>), the PS5's own path for a 1080p television: the output,
/// the display buffers and the UI stay 1920x1080 and the presenter scales that to the window;
/// below 1080p only the internal scene size shrinks to the display.</item>
/// <item><c>0</c>: the title's own sizes, as a PS5 runs it: Demon's Souls outputs 4K
/// whatever the television is and the system scales it.</item>
/// </list>
/// A title can have several known builds (<see cref="BuildsFor"/>); every site of a build is
/// verified against the bytes that build carries before anything is written, the first build
/// that verifies whole is applied, and an executable that is none of them is left untouched.
/// <para><see cref="SceneEnvironmentVariable"/> (opt-in, unset by default) caps the internal
/// scene size below the display, trading image quality for GPU time: the title renders its
/// scene at that size and upscales it to the output itself, as the PS5 does from 1600x900 in
/// Demon's Souls' HD mode 1. Only the internal-size sites change; the output, the display
/// buffers and the UI keep their sizes. <c>900p</c>, <c>720p</c> (any <c>&lt;height&gt;p</c>,
/// 16:9) or <c>WIDTHxHEIGHT</c>.</para>
/// </summary>
internal static class TitleDisplayPatches
{
    public const string EnvironmentVariable = "SHARPEMU_TITLE_DISPLAY_PATCH";

    /// <summary>Caps the internal scene size; see the class summary. Lowers image quality, so
    /// it is off unless set.</summary>
    public const string SceneEnvironmentVariable = "SHARPEMU_TITLE_SCENE_RESOLUTION";

    private const uint MinSceneWidth = 640;
    private const uint MinSceneHeight = 360;

    /// <summary>What a site encodes. 32-bit widths and heights are little-endian integers;
    /// a <see cref="Slot.WidthHeight"/> site packs width in the low and height in the high
    /// dword of one 64-bit immediate; the float slots are IEEE singles.</summary>
    internal enum Slot
    {
        Width,
        Height,
        WidthHeight,
        WidthF32,
        HeightF32,
    }

    internal enum Role
    {
        /// <summary>The output buffer, display size or UI canvas: becomes the display size.</summary>
        Output,

        /// <summary>The internal render size: never grows, shrinks to the display size.</summary>
        Internal,
    }

    internal readonly record struct Site(ulong Offset, Slot Slot, uint OldWidth, uint OldHeight, Role Role);

    internal enum Strategy
    {
        /// <summary>The title's own sizes.</summary>
        Off,

        /// <summary>Every compiled 4K size rewritten to the display; the title stays in its 4K mode.</summary>
        AllSites,

        /// <summary>The title's own HD display mode; see <see cref="DisplayModeProfile"/>.</summary>
        DisplayMode,
    }

    /// <summary>A code patch that is not a size: <see cref="New"/> replaces <see cref="Old"/>.</summary>
    internal readonly record struct CodeSite(ulong Offset, byte[] Old, byte[] New);

    /// <summary>A title that picks its display mode as "override, else a compiled default".
    /// Each <see cref="DefaultModeSites"/> offset is the imm32 of a <c>mov r32, OldDefaultMode</c>
    /// that becomes <see cref="HdMode"/>; <see cref="OverrideSites"/> drop the overrides (a saved
    /// visual-mode option among them) so the mode holds. The HD output stays
    /// <see cref="HdWidth"/> x <see cref="HdHeight"/>: the title composites its UI over the
    /// scene at that size, so the output, display buffers and UI canvas must agree on it.
    /// <see cref="HdBufferSites"/>, compiled 4K sizes the HD mode still allocates or reports,
    /// become that size. Below it only <see cref="HdInternalSites"/>, the internal scene size,
    /// shrink to the display; an <see cref="Role.Output"/> entry among them takes the scene size
    /// whatever it held (a constant <see cref="HdSceneCodeSites"/> point the HD mode at, written
    /// in every run of this strategy).</summary>
    internal sealed record DisplayModeProfile(
        IReadOnlyList<ulong> DefaultModeSites,
        uint OldDefaultMode,
        uint HdMode,
        IReadOnlyList<CodeSite> OverrideSites,
        uint HdWidth,
        uint HdHeight,
        IReadOnlyList<Site> HdBufferSites,
        IReadOnlyList<Site> HdInternalSites,
        IReadOnlyList<CodeSite>? HdSceneCodeSites = null)
    {
        /// <summary>The mode for the display; null keeps the title's own 4K mode.</summary>
        public uint? ModeFor(uint width, uint height) =>
            width >= 3840 || height >= 2160 ? null : HdMode;
    }

    // Unset keeps the fast rewrite of every site until the display mode has been checked in a run.
    internal static Strategy SelectedStrategy =>
        Environment.GetEnvironmentVariable(EnvironmentVariable) switch
        {
            "0" => Strategy.Off,
            "mode" => Strategy.DisplayMode,
            _ => Strategy.AllSites,
        };

    /// <summary>The scene-size cap <see cref="SceneEnvironmentVariable"/> asks for, or null when
    /// it is unset or not a size this accepts.</summary>
    internal static (uint Width, uint Height)? SelectedSceneLimit =>
        TryParseSceneResolution(Environment.GetEnvironmentVariable(SceneEnvironmentVariable), out var width, out var height)
            ? (width, height)
            : null;

    /// <summary>Parses <c>&lt;height&gt;p</c> (16:9, width rounded to even) or
    /// <c>WIDTHxHEIGHT</c>, between 640x360 and 3840x2160.</summary>
    internal static bool TryParseSceneResolution(string? text, out uint width, out uint height)
    {
        width = 0;
        height = 0;
        if (string.IsNullOrWhiteSpace(text))
        {
            return false;
        }

        text = text.Trim();
        if (text.EndsWith('p') || text.EndsWith('P'))
        {
            if (!uint.TryParse(text.AsSpan(0, text.Length - 1), out height) || height > 2160)
            {
                return false;
            }

            width = (uint)Math.Round(height * 16.0 / 9.0 / 2.0) * 2;
        }
        else
        {
            var separator = text.IndexOfAny(['x', 'X']);
            if (separator <= 0 ||
                !uint.TryParse(text.AsSpan(0, separator), out width) ||
                !uint.TryParse(text.AsSpan(separator + 1), out height))
            {
                return false;
            }
        }

        if (width < MinSceneWidth || height < MinSceneHeight || width > 3840 || height > 2160)
        {
            width = 0;
            height = 0;
            return false;
        }

        return true;
    }

    // Demon's Souls (PPSA01342, v01.004.000). The video-out setup creates its "DisplayBuffer"
    // textures and registers them at 3840x2160 (immediates at the call sites and in the two
    // display-size getters), the render configs in read-only data carry the output and
    // display size, the mode tables (index 2 performance, 3 cinematic) carry the display and
    // internal sizes, and the 4K entries of the UI canvas tables (0x2172C04 / 0x2172A0C) and
    // the 3840.0 / 2160.0 literals (0x1135E17, 0x1FF9C60, 0x1FFEA50, 0x1FFE588) normalise
    // positions authored in 4K pixels. The title stays in mode 3, so its UI keeps the 4K layout.
    private static readonly Site[] DemonsSouls =
    [
        new(0x94535C, Slot.Width, 3840, 2160, Role.Output),
        new(0x945361, Slot.Height, 3840, 2160, Role.Output),
        new(0x94542E, Slot.Width, 3840, 2160, Role.Output),
        new(0x945433, Slot.Height, 3840, 2160, Role.Output),
        new(0x944A48, Slot.WidthHeight, 3840, 2160, Role.Output),
        new(0x945004, Slot.WidthHeight, 3840, 2160, Role.Output),
        new(0x945579, Slot.WidthHeight, 3840, 2160, Role.Output),
        new(0x9E7F88, Slot.Width, 3840, 2160, Role.Output),
        new(0x9E7FB8, Slot.Height, 3840, 2160, Role.Output),
        new(0x20010AC, Slot.WidthHeight, 3840, 2160, Role.Output),
        new(0x20010B4, Slot.WidthHeight, 3840, 2160, Role.Output),
        new(0x20013EC, Slot.WidthHeight, 3840, 2160, Role.Output),
        new(0x20013F4, Slot.WidthHeight, 3840, 2160, Role.Output),
        new(0x20010A4, Slot.Width, 2560, 1440, Role.Internal),
        new(0x20010A8, Slot.Height, 2560, 1440, Role.Internal),
        new(0x20013E4, Slot.WidthHeight, 3840, 2160, Role.Internal),
        new(0x1FFA5D8, Slot.Width, 3840, 2160, Role.Output),
        new(0x1FFA5DC, Slot.Width, 3840, 2160, Role.Output),
        new(0x1FFBE38, Slot.Height, 3840, 2160, Role.Output),
        new(0x1FFBE3C, Slot.Height, 3840, 2160, Role.Output),
        new(0x1FFBE28, Slot.Width, 2560, 1440, Role.Internal),
        new(0x1FFBE2C, Slot.Width, 3840, 2160, Role.Internal),
        new(0x1FFD758, Slot.Height, 2560, 1440, Role.Internal),
        new(0x1FFD75C, Slot.Height, 3840, 2160, Role.Internal),
        new(0x1135E17, Slot.WidthF32, 3840, 2160, Role.Output),
        new(0x1135E1B, Slot.HeightF32, 3840, 2160, Role.Output),
        new(0x1FF9C60, Slot.WidthF32, 3840, 2160, Role.Output),
        new(0x1FF9C64, Slot.HeightF32, 3840, 2160, Role.Output),
        new(0x1FFEA50, Slot.WidthF32, 3840, 2160, Role.Output),
        new(0x1FFE588, Slot.HeightF32, 3840, 2160, Role.Output),
        new(0x2172C04, Slot.WidthF32, 3840, 2160, Role.Output),
        new(0x2172A0C, Slot.HeightF32, 3840, 2160, Role.Output),
    ];

    // Demon's Souls display modes: 1 and 2 output 1920x1080 (internal 1600x900, 1920x1080),
    // 3 and 4 output 3840x2160 (internal 2560x1440, 3840x2160); tables at 0x1FFA5D0 / 0x1FFBE30
    // (output width / height) and 0x1FFBE20 / 0x1FFD750 (internal width / height). The mode is
    // r_Wants4K, else r_Wants4K_Game, else a compiled 3, worked out in three places: the
    // video-out mode set (0xA63E40), the renderer (0xBC8055) and the UI (0xEB436B). Every 4K
    // decision keys off mode 3 or 4: the registered display buffers (0x9449B0), the
    // display-size getters (0x9E7F80 / 0x9E7FB0), the window margins (0x945745), the UI canvas
    // ({1920,3840} x {1080,2160} at 0x2172C00 / 0x2172A08, read at 0xEB4022 and 0xECBCCE) and
    // the UI's 4K layout switch (0xEB43B9). A saved visual mode (r_Wants4K_Game 3 or 4) takes
    // over from the default once the save loads, so the two cmovne at each site go. The mode
    // (video-out object +0x3C, renderer copy at cfg+0xD18) has no other reader: no quality,
    // shadow, LOD or frame-rate setting keys off it, and the flip-rate calls (0x94531C,
    // 0x94560E, 0x9456D6, 0x9457F3) do not depend on it.
    //
    // Mode 2, not 1: its internal size is the HD output, so at 1080p the scene renders at
    // 1920x1080 as the all-sites rewrite renders it. The title composites its UI over the
    // upscaled scene at the output size, drawing the canvas 1:1 into it, and the HD output
    // (table index 1), the 1920x1080 views of the display buffers (0x9453E1 / 0x94547A, which
    // 0x944CB7 hands to sceVideoOutSetBufferAttribute2), the canvas tables and the display-size
    // getters all say 1920x1080. They stay so: a smaller registered buffer shows only its corner
    // of the composite. Below 1080p only the internal scene size (table index 1) shrinks, the
    // title upscales it to 1080 as it does from 1600x900 in mode 1, and the presenter scales
    // the 1920x1080 buffer to the window.
    //
    // The HD mode still allocates its "DisplayBuffer" textures at 3840x2160 (0x94535B /
    // 0x94542D) and takes its 1920x1080 views as mip 0 of them; the buffers it registers with
    // video out are those textures' storage (0x944D4D) under their tiling (0x944CFA). They
    // become 1920x1080, the size of the view, as the all-sites rewrite makes them the display
    // size. So does the fixed 3840x2160 ceiling every render config carries (0x944A46 in the
    // mode set, 0x945002 in its getter, 0x945577 at set-up); its only known reader, 0x953500,
    // sizes a render target from it (0x953F37) only under a flag the configs leave clear.
    private static readonly byte[] Nop3 = [0x0F, 0x1F, 0x00];
    private static readonly byte[] Nop4 = [0x0F, 0x1F, 0x40, 0x00];

    // Demon's Souls sizes a UI image from its texture: the texture's width and height divided by
    // the canvas height over the height the UI is authored at (0xEA5FD0: [ui+8] / [ui]), so one
    // texel stays one canvas pixel, on the understanding that the UI's textures are made for the
    // canvas. They are the 4K ones whatever the canvas, so on the 1920x1080 canvas the all-sites
    // rewrite makes, the header emblem, the list diamonds and the highlight bars come out twice
    // their size while the text and layout, scaled by the canvas, do not. The three callers that
    // divide a texture size by that ratio (0xF380B9, 0xF33BE0 and 0x1675F50) call a stand-in
    // placed in the int3 padding after it instead, which divides 2160, the canvas the
    // textures are made for, by the authored height and joins it at 0xEA5FD5. Its other caller,
    // pixel snapping (0xEC855A / 0xEC857A), keeps the canvas.
    private static readonly CodeSite[] DemonsSoulsImageScaleSites =
        ImageScaleSites(ratio: 0xEA5FD0, standIn: 0xEA5FE1, [0xF380B9, 0xF33BE0, 0x1675F50]);

    /// <summary>The stand-in for the ratio function at <paramref name="ratio"/> (5 bytes:
    /// <c>vmovss xmm0, [rdi+8]</c>, then the divide by [rdi] it joins), placed in 11 bytes of
    /// int3 padding at <paramref name="standIn"/> within rel8 reach, and the callers redirected to it.</summary>
    private static CodeSite[] ImageScaleSites(ulong ratio, ulong standIn, ulong[] callers)
    {
        var join = checked((sbyte)((long)ratio + 5 - (long)(standIn + 11)));
        CodeSite[] sites =
        [
            // mov eax, 0x45070000 (2160.0f); vmovd xmm0, eax; jmp ratio+5 (mov eax, [rdi]; ...)
            new(standIn,
                [0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC],
                [0xB8, 0x00, 0x00, 0x07, 0x45, 0xC5, 0xF9, 0x6E, 0xC0, 0xEB, unchecked((byte)join)]),
            .. callers.Select(offset => new CodeSite(offset, CallRel32(offset, ratio), CallRel32(offset, standIn))),
        ];
        return sites;
    }

    private static byte[] CallRel32(ulong offset, ulong target)
    {
        var bytes = new byte[5];
        bytes[0] = 0xE8;
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(1), checked((int)((long)target - (long)(offset + 5))));
        return bytes;
    }

    /// <summary>The code patches that keep a title's texture-sized UI images in proportion to the
    /// canvas the all-sites rewrite shrinks, for its first known build; null for a title without them.</summary>
    internal static IReadOnlyList<CodeSite>? ImageScaleSitesFor(string? titleId) => BuildsFor(titleId)?[0].ImageScaleSites;

    private static readonly DisplayModeProfile DemonsSoulsModes = new(
        [0xA63E41, 0xBC8056, 0xEB436C],
        OldDefaultMode: 3,
        HdMode: 2,
        [
            new(0xA63E47, [0x0F, 0x45, 0xF1], Nop3),
            new(0xA63E4C, [0x0F, 0x45, 0xF0], Nop3),
            new(0xBC806F, [0x0F, 0x45, 0xF1], Nop3),
            new(0xBC8074, [0x0F, 0x45, 0xF0], Nop3),
            new(0xEB4372, [0x0F, 0x45, 0xC1], Nop3),
            new(0xEB437A, [0x0F, 0x45, 0xC3], Nop3),
        ],
        HdWidth: 1920,
        HdHeight: 1080,
        [
            new(0x94535C, Slot.Width, 3840, 2160, Role.Output),
            new(0x945361, Slot.Height, 3840, 2160, Role.Output),
            new(0x94542E, Slot.Width, 3840, 2160, Role.Output),
            new(0x945433, Slot.Height, 3840, 2160, Role.Output),
            new(0x944A48, Slot.WidthHeight, 3840, 2160, Role.Output),
            new(0x945004, Slot.WidthHeight, 3840, 2160, Role.Output),
            new(0x945579, Slot.WidthHeight, 3840, 2160, Role.Output),
        ],
        [
            new(0x1FFBE24, Slot.Width, 1920, 1080, Role.Internal),
            new(0x1FFD754, Slot.Height, 1920, 1080, Role.Internal),
        ]);

    // Demon's Souls v01.005.000 (BuildVersion 2024-10-13.856931). The same sites as v01.004, found
    // by what they do: the code moved by region and a fifth display mode was added (internal
    // 2688x1512, output 3840x2160; config 0x24187C0), so the mode tables have five entries
    // (0x25A2688 internal width, 0x25A269C internal height, 0x25A26B0 / 0x25A26C4 output width /
    // height, index mode - 1, read by the getter at 0x8EEFA0) and every 4K check is "mode - 3 < 3".
    // The mode set (0x8EEA00) and the set-up (0x8EF190) no longer read those tables: a jump table
    // per mode loads each size as one 64-bit constant (1600x900 0x258D178, 1920x1080 0x258D120,
    // 2560x1440 0x258D2C8, 3840x2160 0x258CF18, 2688x1512 0x258D268; nothing else reads them).
    // The 4K one serves every 4K output and mode 4's internal size, so it is an output site and a
    // scene cap does not reach mode 4 (the title defaults to mode 3). The display buffers
    // (0x8EF37D / 0x8EF472), the ceilings (0x8EEAAF mode set, 0x8EF050 getter, 0x8EF620 set-up),
    // the display-size getters (0x968670 / 0x9686A0) and the configs 0x2413220 / 0x2415420 /
    // 0x24187C0 are those of v01.004. The 3840.0 / 2160.0 literals are one constant pool vector
    // (0x258ABD0: the 4K-pixel normaliser at 0x9C8FFD, the UI canvas blend at 0xDC824D and the
    // static set at 0x1022213) and the UI canvas tables 0x258D368 / 0x258D2F0 (read at 0xDDFA7F);
    // the image holds no other 3840.0f or 2160.0f.
    private static readonly Site[] DemonsSoulsV01005Sites =
    [
        new(0x8EF37E, Slot.Width, 3840, 2160, Role.Output),
        new(0x8EF383, Slot.Height, 3840, 2160, Role.Output),
        new(0x8EF473, Slot.Width, 3840, 2160, Role.Output),
        new(0x8EF478, Slot.Height, 3840, 2160, Role.Output),
        new(0x8EEAB1, Slot.WidthHeight, 3840, 2160, Role.Output),
        new(0x8EF052, Slot.WidthHeight, 3840, 2160, Role.Output),
        new(0x8EF622, Slot.WidthHeight, 3840, 2160, Role.Output),
        new(0x968678, Slot.Width, 3840, 2160, Role.Output),
        new(0x9686A8, Slot.Height, 3840, 2160, Role.Output),
        new(0x2413224, Slot.Width, 2560, 1440, Role.Internal),
        new(0x2413228, Slot.Height, 2560, 1440, Role.Internal),
        new(0x241322C, Slot.WidthHeight, 3840, 2160, Role.Output),
        new(0x2413234, Slot.WidthHeight, 3840, 2160, Role.Output),
        new(0x2415424, Slot.WidthHeight, 3840, 2160, Role.Internal),
        new(0x241542C, Slot.WidthHeight, 3840, 2160, Role.Output),
        new(0x2415434, Slot.WidthHeight, 3840, 2160, Role.Output),
        new(0x24187C4, Slot.Width, 2688, 1512, Role.Internal),
        new(0x24187C8, Slot.Height, 2688, 1512, Role.Internal),
        new(0x24187CC, Slot.WidthHeight, 3840, 2160, Role.Output),
        new(0x24187D4, Slot.WidthHeight, 3840, 2160, Role.Output),
        new(0x25A26B8, Slot.Width, 3840, 2160, Role.Output),
        new(0x25A26BC, Slot.Width, 3840, 2160, Role.Output),
        new(0x25A26C0, Slot.Width, 3840, 2160, Role.Output),
        new(0x25A26CC, Slot.Height, 3840, 2160, Role.Output),
        new(0x25A26D0, Slot.Height, 3840, 2160, Role.Output),
        new(0x25A26D4, Slot.Height, 3840, 2160, Role.Output),
        new(0x25A2690, Slot.Width, 2560, 1440, Role.Internal),
        new(0x25A2694, Slot.Width, 3840, 2160, Role.Internal),
        new(0x25A2698, Slot.Width, 2688, 1512, Role.Internal),
        new(0x25A26A4, Slot.Height, 2560, 1440, Role.Internal),
        new(0x25A26A8, Slot.Height, 3840, 2160, Role.Internal),
        new(0x25A26AC, Slot.Height, 2688, 1512, Role.Internal),
        new(0x258CF18, Slot.WidthHeight, 3840, 2160, Role.Output),
        new(0x258D2C8, Slot.WidthHeight, 2560, 1440, Role.Internal),
        new(0x258D268, Slot.WidthHeight, 2688, 1512, Role.Internal),
        new(0x258ABD0, Slot.WidthF32, 3840, 2160, Role.Output),
        new(0x258ABD4, Slot.HeightF32, 3840, 2160, Role.Output),
        new(0x258D36C, Slot.WidthF32, 3840, 2160, Role.Output),
        new(0x258D2F4, Slot.HeightF32, 3840, 2160, Role.Output),
    ];

    // The image-size ratio is 0xDBA200 (int3 padding from 0xDBA211); the callers that divide a
    // texture size by it are 0xE3F7F0, 0xE4355E and 0x1539208, pixel snapping (0xDDC50A /
    // 0xDDC52B) keeps the canvas.
    private static readonly CodeSite[] DemonsSoulsV01005ImageScaleSites =
        ImageScaleSites(ratio: 0xDBA200, standIn: 0xDBA211, [0xE3F7F0, 0xE4355E, 0x1539208]);

    // v01.005 works the mode out as v01.004 does (r_Wants4K, else r_Wants4K_Game, else 3) in the
    // video-out mode set call (0x9E0744), the renderer (0xB06265, copy at cfg+0xD28) and the UI
    // (0xDC8566, whose second cmovne is 4 bytes). The video-out object starts in mode 2
    // (0x8EF1D3), so the set-up builds its config and the mode set then has nothing to change.
    // Mode 2's internal size and its output are one constant (0x258D120), so the HD scene cannot
    // shrink there alone: its jump-table case in the mode set (0x8EEA6D) and the set-up (0x8EF5D7)
    // loads the output and joins mode 1's case for the internal size (0x258D178, read nowhere
    // else; mode 1 never runs while the mode is held), and that constant takes the scene size.
    // The getter's table entries for mode 2 (index 1) shrink with it.
    private static readonly DisplayModeProfile DemonsSoulsV01005Modes = new(
        [0x9E0745, 0xB06266, 0xDC8567],
        OldDefaultMode: 3,
        HdMode: 2,
        [
            new(0x9E074B, [0x0F, 0x45, 0xF1], Nop3),
            new(0x9E0750, [0x0F, 0x45, 0xF0], Nop3),
            new(0xB06280, [0x0F, 0x45, 0xF1], Nop3),
            new(0xB06285, [0x0F, 0x45, 0xF0], Nop3),
            new(0xDC856D, [0x0F, 0x45, 0xC1], Nop3),
            new(0xDC8576, [0x41, 0x0F, 0x45, 0xC7], Nop4),
        ],
        HdWidth: 1920,
        HdHeight: 1080,
        [
            new(0x8EF37E, Slot.Width, 3840, 2160, Role.Output),
            new(0x8EF383, Slot.Height, 3840, 2160, Role.Output),
            new(0x8EF473, Slot.Width, 3840, 2160, Role.Output),
            new(0x8EF478, Slot.Height, 3840, 2160, Role.Output),
            new(0x8EEAB1, Slot.WidthHeight, 3840, 2160, Role.Output),
            new(0x8EF052, Slot.WidthHeight, 3840, 2160, Role.Output),
            new(0x8EF622, Slot.WidthHeight, 3840, 2160, Role.Output),
        ],
        [
            new(0x25A268C, Slot.Width, 1920, 1080, Role.Internal),
            new(0x25A26A0, Slot.Height, 1920, 1080, Role.Internal),
            new(0x258D178, Slot.WidthHeight, 1600, 900, Role.Output),
        ],
        [
            HdSceneRedirect(0x8EEA6D, oneLoadsOutput: 0x258D120, joinMode1: 0x8EEA63, Convert.FromHexString("C5FB1205ABE6C901C5F828C8EB34")),
            HdSceneRedirect(0x8EF5D7, oneLoadsOutput: 0x258D120, joinMode1: 0x8EF5CD, Convert.FromHexString("C5FB120541DBC901C5F828C8EB34")),
        ]);

    // Mode 2's 14-byte jump-table case, "vmovddup xmm0, [1920x1080]; vmovaps xmm1, xmm0; jmp",
    // becomes "vmovddup xmm1, [1920x1080]; jmp <mode 1: vmovddup xmm0, [internal]; jmp>; nop4".
    private static CodeSite HdSceneRedirect(ulong offset, ulong oneLoadsOutput, ulong joinMode1, byte[] old)
    {
        var bytes = new byte[14];
        bytes[0] = 0xC5;
        bytes[1] = 0xFB;
        bytes[2] = 0x12;
        bytes[3] = 0x0D;
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(4), checked((int)((long)oneLoadsOutput - (long)(offset + 8))));
        bytes[8] = 0xEB;
        bytes[9] = unchecked((byte)checked((sbyte)((long)joinMode1 - (long)(offset + 10))));
        Nop4.CopyTo(bytes, 10);
        return new CodeSite(offset, old, bytes);
    }

    /// <summary>One build of a title: its site tables, verified as a whole before any is written.</summary>
    internal sealed record Build(
        string Name,
        IReadOnlyList<Site> Sites,
        IReadOnlyList<CodeSite>? ImageScaleSites,
        DisplayModeProfile? Modes)
    {
        /// <summary>This build without the scene sizes an upscaling entry already wrote: they are
        /// the upscaler's input. A size of the output it wrote stays a site, and refuses the build.</summary>
        internal Build WithoutSceneSizesIn(IReadOnlyList<GamePatchWrite> writes)
        {
            bool ByteWritten(ulong offset) => writes.Any(write =>
                write.Pattern is null && write.Offset <= offset && offset < write.Offset + (ulong)write.Bytes.Length);
            bool Written(Site site) => site.Role == Role.Internal &&
                Enumerable.Range(0, site.Slot == Slot.WidthHeight ? 8 : 4).All(index => ByteWritten(site.Offset + (ulong)index));
            return this with { Sites = [.. Sites.Where(site => !Written(site))] };
        }
    }

    internal static readonly Build DemonsSoulsV01004 =
        new("v01.004.000", DemonsSouls, DemonsSoulsImageScaleSites, DemonsSoulsModes);

    internal static readonly Build DemonsSoulsV01005 =
        new("v01.005.000", DemonsSoulsV01005Sites, DemonsSoulsV01005ImageScaleSites, DemonsSoulsV01005Modes);

    // v01.005's all-sites rewrite is applied. It was held back for a while: with its 1080p scene the
    // character-creation model drew black apart from scattered lit tiles. That was the Metal image
    // cache, not a missing site: the G-buffer's second and third targets (two- and three-layer
    // prefixes of its four-layer array, viewing layers 1 and 2) were bound at layer 0
    // (MetalImageCache.PlaceViewInContainer).
    // Its display-mode profile stays held back: the sites verify on the real executable, but the
    // scene comes out black (G-buffer, shadows and lighting are right; a later full-screen pass,
    // vs 2B91BB / ps E0F125, writes zeros over the 1920x1080 scene colour). The applied build
    // therefore carries no mode profile; give it one once that is fixed.
    internal static readonly Build DemonsSoulsV01005AllSites = DemonsSoulsV01005 with { Modes = null };

    private static readonly Build[] DemonsSoulsBuilds = [DemonsSoulsV01004, DemonsSoulsV01005AllSites];

    // Builds with tables that are deliberately not applied, whole or for one strategy (see
    // above): an executable that is one of these is reported as such, not as an unknown build.
    private static readonly Build[] DemonsSoulsHeldBackBuilds = [DemonsSoulsV01005];

    /// <summary>The builds of a title that are known and not applied; null for other titles.</summary>
    internal static IReadOnlyList<Build>? HeldBackBuildsFor(string? titleId) =>
        titleId switch
        {
            "PPSA01342" => DemonsSoulsHeldBackBuilds,
            _ => null,
        };

    /// <summary>The known builds of a title, in the order they are tried; null for other titles.</summary>
    internal static IReadOnlyList<Build>? BuildsFor(string? titleId) =>
        titleId switch
        {
            "PPSA01342" => DemonsSoulsBuilds,
            _ => null,
        };

    /// <summary>The display-mode profile of a title's first known build.</summary>
    internal static DisplayModeProfile? DisplayModeFor(string? titleId) => BuildsFor(titleId)?[0].Modes;

    /// <summary>The display-size sites of a title's first known build.</summary>
    internal static IReadOnlyList<Site>? SitesFor(string? titleId) => BuildsFor(titleId)?[0].Sites;

    /// <summary>Rewrites the title's compiled display sizes to <paramref name="width"/> x
    /// <paramref name="height"/>. Returns true when the sites were rewritten.
    /// <paramref name="upscaling"/> is what an upscaling entry wrote before this: the scene sizes
    /// among it are kept, and the size is then what the upscaler outputs.</summary>
    public static bool Apply(
        IVirtualMemory memory,
        IReadOnlyList<ProgramHeader> programHeaders,
        ulong imageBase,
        string? titleId,
        uint width,
        uint height,
        IReadOnlyList<GamePatchWrite>? upscaling = null) =>
        Apply(memory, programHeaders, imageBase, titleId, width, height, BuildsFor(titleId), upscaling);

    /// <summary><see cref="Apply(IVirtualMemory, IReadOnlyList{ProgramHeader}, ulong, string?, uint, uint, IReadOnlyList{GamePatchWrite})"/>
    /// over the given builds (tests pass builds that are not applied yet).</summary>
    internal static bool Apply(
        IVirtualMemory memory,
        IReadOnlyList<ProgramHeader> programHeaders,
        ulong imageBase,
        string? titleId,
        uint width,
        uint height,
        IReadOnlyList<Build>? builds,
        IReadOnlyList<GamePatchWrite>? upscaling = null)
    {
        ArgumentNullException.ThrowIfNull(memory);
        ArgumentNullException.ThrowIfNull(programHeaders);
        var strategy = SelectedStrategy;
        if (strategy == Strategy.Off || !EngineResolution.IsEnabled || width == 0 || height == 0)
        {
            return false;
        }

        var sceneLimit = SelectedSceneLimit;
        if (sceneLimit is null && Environment.GetEnvironmentVariable(SceneEnvironmentVariable) is { Length: > 0 } sceneText)
        {
            Console.Error.WriteLine(
                $"[LOADER][WARN] {SceneEnvironmentVariable}={sceneText} ignored: expected 900p, 720p or WIDTHxHEIGHT " +
                $"between {MinSceneWidth}x{MinSceneHeight} and 3840x2160.");
        }

        if (builds is null)
        {
            return false;
        }

        if (upscaling is not null)
        {
            if (sceneLimit is not null)
            {
                // The entry's scene size is the one its jitter and the upscaler were planned for.
                sceneLimit = null;
                Console.Error.WriteLine($"[LOADER][WARN] {SceneEnvironmentVariable} has no effect: the upscaling entry sets the scene size.");
            }

            builds = [.. builds.Select(candidate => candidate.WithoutSceneSizesIn(upscaling))];
        }

        // Each build's sites are verified as a whole before the patcher (which verifies again)
        // writes any: an executable that is none of the known builds keeps every byte.
        Build? build = null;
        List<GuestBytePatcher.Patch>? patches = null;
        var mismatches = new List<string>();
        foreach (var candidate in builds)
        {
            var candidatePatches = BuildPatchesFor(candidate, strategy, width, height, sceneLimit);
            if (candidatePatches is null || candidatePatches.Count == 0)
            {
                continue;
            }

            if (FirstMismatch(memory, imageBase, candidatePatches) is { } offset)
            {
                mismatches.Add($"{candidate.Name} at 0x{offset:X}");
                continue;
            }

            build = candidate;
            patches = candidatePatches;
            break;
        }

        if (build is null || patches is null)
        {
            if (HeldBackMatch(memory, imageBase, titleId, builds, strategy, width, height, sceneLimit) is { } heldBack)
            {
                var held = strategy == Strategy.DisplayMode ? $"display-mode profile ({EnvironmentVariable}=mode) is" : "display sizes are";
                Console.Error.WriteLine(
                    $"[LOADER][WARN] {titleId}: display size patch skipped, the executable is build {heldBack.Name}, " +
                    $"whose {held} known and held back (not applied yet); the title keeps its own sizes.");
            }
            else if (mismatches.Count > 0)
            {
                Console.Error.WriteLine(
                    $"[LOADER][WARN] {titleId}: display size patch skipped, the executable is none of the known builds " +
                    $"(expected bytes missing: {string.Join(", ", mismatches)}).");
            }

            return false;
        }

        GuestBytePatcher.Apply(memory, programHeaders, imageBase, patches);
        var sceneNote = sceneLimit is { } limit
            ? $", scene capped at {limit.Width}x{limit.Height} by {SceneEnvironmentVariable}"
            : string.Empty;
        if (strategy == Strategy.DisplayMode)
        {
            var profile = build.Modes!;
            var (sceneWidth, sceneHeight) = SceneSize(width, height, profile.HdWidth, profile.HdHeight, sceneLimit);
            EngineResolution.Report(
                "Bluepoint",
                $"display mode {profile.ModeFor(width, height)}",
                profile.HdWidth,
                profile.HdHeight,
                $"scene {sceneWidth}x{sceneHeight}{sceneNote}");
        }
        else
        {
            EngineResolution.Report("Bluepoint", "compiled display sizes", width, height, $"{patches.Count} sites{sceneNote}");
        }

        Console.Error.WriteLine(strategy == Strategy.DisplayMode
            ? $"[LOADER][INFO] {titleId}: starts in its display mode {build.Modes!.ModeFor(width, height)} " +
              $"for a {width}x{height} display ({patches.Count} sites of build {build.Name}, {EnvironmentVariable}=mode)."
            : $"[LOADER][INFO] {titleId}: compiled display sizes rewritten to {width}x{height} at {patches.Count} sites " +
              $"of build {build.Name} ({EnvironmentVariable}=mode runs its HD mode, =0 keeps its own sizes).");
        return true;
    }

    /// <summary>The patches <paramref name="strategy"/> makes on <paramref name="build"/>; null
    /// when the build has nothing for it.</summary>
    internal static List<GuestBytePatcher.Patch>? BuildPatchesFor(
        Build build, Strategy strategy, uint width, uint height, (uint Width, uint Height)? sceneLimit)
    {
        if (strategy == Strategy.DisplayMode)
        {
            return build.Modes is { } profile ? BuildDisplayModePatches(profile, width, height, sceneLimit) : null;
        }

        var patches = BuildPatches(build.Sites, width, height, sceneLimit);
        // The redirect follows the canvas, not a scene cap: only when the output sizes shrink.
        if (build.ImageScaleSites is { } imageSites && BuildPatches(build.Sites, width, height).Count > 0)
        {
            patches.AddRange(imageSites.Select(site => CreatePatch(site.Offset, site.Old, site.New)));
        }

        return patches;
    }

    /// <summary>The held-back build of the title (<see cref="HeldBackBuildsFor"/>) that the executable
    /// matches whole and that <paramref name="builds"/> does not apply under
    /// <paramref name="strategy"/>; null when there is none.
    /// Only names the build for the skip message: nothing is written for it.</summary>
    internal static Build? HeldBackMatch(
        IVirtualMemory memory,
        ulong imageBase,
        string? titleId,
        IReadOnlyList<Build> builds,
        Strategy strategy,
        uint width,
        uint height,
        (uint Width, uint Height)? sceneLimit)
    {
        if (HeldBackBuildsFor(titleId) is not { } heldBack)
        {
            return null;
        }

        foreach (var candidate in heldBack)
        {
            // Applied for this strategy by a build of the same name: nothing is held back.
            if (builds.Any(build => build.Name == candidate.Name &&
                    BuildPatchesFor(build, strategy, width, height, sceneLimit) is { Count: > 0 }))
            {
                continue;
            }

            var patches = BuildPatchesFor(candidate, strategy, width, height, sceneLimit);
            if (patches is { Count: > 0 } && FirstMismatch(memory, imageBase, patches) is null)
            {
                return candidate;
            }
        }

        return null;
    }

    private static ulong? FirstMismatch(IVirtualMemory memory, ulong imageBase, List<GuestBytePatcher.Patch> patches)
    {
        var current = new byte[patches.Max(patch => patch.Old!.Length)];
        foreach (var patch in patches)
        {
            var span = current.AsSpan(0, patch.Old!.Length);
            if (!memory.TryRead(imageBase + patch.Offset, span) || !span.SequenceEqual(patch.Old))
            {
                return patch.Offset;
            }
        }

        return null;
    }

    /// <summary>The rewrites that hold the title in its HD mode and, below the HD size, shrink
    /// that mode's internal scene size to the display. The output, display buffers and
    /// everything the UI lays out in are the HD size.</summary>
    internal static List<GuestBytePatcher.Patch> BuildDisplayModePatches(
        DisplayModeProfile profile, uint width, uint height, (uint Width, uint Height)? sceneLimit = null)
    {
        var patches = new List<GuestBytePatcher.Patch>();
        if (profile.ModeFor(width, height) is not { } mode)
        {
            return patches;
        }

        var old = new byte[4];
        BinaryPrimitives.WriteUInt32LittleEndian(old, profile.OldDefaultMode);
        var replacement = new byte[4];
        BinaryPrimitives.WriteUInt32LittleEndian(replacement, mode);
        foreach (var offset in profile.DefaultModeSites)
        {
            patches.Add(CreatePatch(offset, old, replacement));
        }

        foreach (var site in profile.OverrideSites.Concat(profile.HdSceneCodeSites ?? []))
        {
            patches.Add(CreatePatch(site.Offset, site.Old, site.New));
        }

        patches.AddRange(BuildPatches(profile.HdBufferSites, profile.HdWidth, profile.HdHeight));

        // The scene only shrinks: a display between 1080p and 4K keeps the HD size.
        var (sceneWidth, sceneHeight) = SceneSize(width, height, profile.HdWidth, profile.HdHeight, sceneLimit);
        patches.AddRange(BuildPatches(profile.HdInternalSites, sceneWidth, sceneHeight));
        return patches;
    }

    /// <summary>The internal scene size: the display, no larger than <paramref name="maxWidth"/>
    /// x <paramref name="maxHeight"/> or the requested cap.</summary>
    private static (uint Width, uint Height) SceneSize(
        uint width, uint height, uint maxWidth, uint maxHeight, (uint Width, uint Height)? sceneLimit)
    {
        var sceneWidth = Math.Min(width, maxWidth);
        var sceneHeight = Math.Min(height, maxHeight);
        if (sceneLimit is { } limit)
        {
            sceneWidth = Math.Min(sceneWidth, limit.Width);
            sceneHeight = Math.Min(sceneHeight, limit.Height);
        }

        return (sceneWidth, sceneHeight);
    }

    private static GuestBytePatcher.Patch CreatePatch(ulong offset, byte[] old, byte[] replacement) =>
        new(
            offset,
            replacement,
            old,
            $"0x{offset:X}={Convert.ToHexString(replacement).ToLowerInvariant()}?{Convert.ToHexString(old).ToLowerInvariant()}");

    /// <summary>Output sites become <paramref name="width"/> x <paramref name="height"/>;
    /// internal sites shrink to it, and to <paramref name="sceneLimit"/> when one is given.</summary>
    internal static List<GuestBytePatcher.Patch> BuildPatches(
        IReadOnlyList<Site> sites, uint width, uint height, (uint Width, uint Height)? sceneLimit = null)
    {
        var patches = new List<GuestBytePatcher.Patch>(sites.Count);
        foreach (var site in sites)
        {
            var (newWidth, newHeight) = site.Role == Role.Internal
                ? SceneSize(width, height, site.OldWidth, site.OldHeight, sceneLimit)
                : (width, height);
            if (newWidth == site.OldWidth && newHeight == site.OldHeight)
            {
                continue;
            }

            var old = Encode(site.Slot, site.OldWidth, site.OldHeight);
            var replacement = Encode(site.Slot, newWidth, newHeight);
            if (old.AsSpan().SequenceEqual(replacement))
            {
                continue;
            }

            patches.Add(new GuestBytePatcher.Patch(
                site.Offset,
                replacement,
                old,
                $"0x{site.Offset:X}={Convert.ToHexString(replacement).ToLowerInvariant()}?{Convert.ToHexString(old).ToLowerInvariant()}"));
        }

        return patches;
    }

    private static byte[] Encode(Slot slot, uint width, uint height)
    {
        switch (slot)
        {
            case Slot.Width:
            {
                var bytes = new byte[4];
                BinaryPrimitives.WriteUInt32LittleEndian(bytes, width);
                return bytes;
            }

            case Slot.Height:
            {
                var bytes = new byte[4];
                BinaryPrimitives.WriteUInt32LittleEndian(bytes, height);
                return bytes;
            }

            case Slot.WidthHeight:
            {
                var bytes = new byte[8];
                BinaryPrimitives.WriteUInt64LittleEndian(bytes, width | ((ulong)height << 32));
                return bytes;
            }

            case Slot.WidthF32:
            {
                var bytes = new byte[4];
                BinaryPrimitives.WriteSingleLittleEndian(bytes, width);
                return bytes;
            }

            case Slot.HeightF32:
            {
                var bytes = new byte[4];
                BinaryPrimitives.WriteSingleLittleEndian(bytes, height);
                return bytes;
            }

            default:
                throw new ArgumentOutOfRangeException(nameof(slot), slot, null);
        }
    }
}
