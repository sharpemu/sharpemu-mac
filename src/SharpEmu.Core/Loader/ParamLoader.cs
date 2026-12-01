// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.Json;
using SharpEmu.Core;

namespace SharpEmu.Core.Loader;

public sealed record ParamLoader(
    string? TitleId,
    string? ContentId,
    string? ContentVersion,
    string? MasterVersion,
    string? TargetContentVersion,
    LocalizedParameters? LocalizedParameters,
    Disc? Disc
);

public sealed record LocalizedParameters(
    string? DefaultLanguage,
    Dictionary<string, LocalizedLanguage>? Languages
);

public sealed record LocalizedLanguage(string? TitleName);

public sealed record Disc(LocalizedParameters? LocalizedParameters);

public static class Ps5ParamJsonReader
{
    private const uint Ps5ProEnhancedFlag = 0x0040_0000;

    public static (string? Title, string? TitleId, string? Version, string? ConceptId) TryReadPs5Param(IFileSystem fs, string paramJsonPath) =>
        TryReadPs5Param(fs, paramJsonPath, out _);

    internal static (string? Title, string? TitleId, string? Version, string? ConceptId) TryReadPs5Param(
        IFileSystem fs, string paramJsonPath, out bool supportsPs5Pro)
    {
        supportsPs5Pro = false;
        if (!fs.Exists(paramJsonPath))
            return (null, null, null, null);

        if (!fs.TryReadAllBytes(paramJsonPath, out var data))
            return (null, null, null, null);

        return TryReadPs5Param(data, out supportsPs5Pro);
    }

    public static (string? Title, string? TitleId, string? Version, string? ConceptId) TryReadPs5Param(byte[] data) =>
        TryReadPs5Param(data, out _);

    internal static (string? Title, string? TitleId, string? Version, string? ConceptId) TryReadPs5Param(
        byte[] data, out bool supportsPs5Pro)
    {
        supportsPs5Pro = false;
        if (data == null || data.Length == 0)
            return (null, null, null, null);

        try
        {
            ReadOnlyMemory<byte> json = data;
            if (json.Span.StartsWith("\uFEFF"u8))
            {
                json = json[3..];
            }

            using var doc = JsonDocument.Parse(json);
            supportsPs5Pro = SupportsPs5Pro(doc.RootElement);
            return TryReadPs5Param(doc.RootElement);
        }
        catch (JsonException)
        {
            return (null, null, null, null);
        }
    }

    public static bool SupportsPs5Pro(JsonElement root) =>
        root.ValueKind == JsonValueKind.Object &&
        root.TryGetProperty("attribute3", out var attribute) &&
        attribute.ValueKind == JsonValueKind.Number &&
        attribute.TryGetUInt32(out var value) && (value & Ps5ProEnhancedFlag) != 0;

    private static (string? Title, string? TitleId, string? Version, string? ConceptId) TryReadPs5Param(JsonElement root)
    {
        if (root.ValueKind != JsonValueKind.Object)
            return (null, null, null, null);

        // Some dumps' param.json has the content id and no title id field.
        var titleId = GetString(root, "titleId") ?? TitleIdFromContentId(GetString(root, "contentId"));

        string? ver =
            GetString(root, "contentVersion")
            ?? GetString(root, "masterVersion")
            ?? GetString(root, "targetContentVersion");

        string? title = ExtractTitleName(root);

        // conceptId is shared by every regional release of one game (param.sfo has none).
        var conceptId = GetString(root, "conceptId");

        return (title, titleId, ver, conceptId);
    }

    private static string? ExtractTitleName(JsonElement root)
    {
        if ((!root.TryGetProperty("localizedParameters", out var lp) || lp.ValueKind != JsonValueKind.Object) &&
            root.TryGetProperty("disc", out var disc) && disc.ValueKind == JsonValueKind.Object)
        {
            disc.TryGetProperty("localizedParameters", out lp);
        }

        if (lp.ValueKind != JsonValueKind.Object)
            return null;

        var defLang = GetString(lp, "defaultLanguage");

        if (!string.IsNullOrEmpty(defLang))
        {
            if (lp.TryGetProperty(defLang, out var langObj) && langObj.ValueKind == JsonValueKind.Object)
            {
                var title = GetString(langObj, "titleName");
                if (!string.IsNullOrWhiteSpace(title))
                    return title;
            }
        }

        if (lp.TryGetProperty("en-US", out var en) && en.ValueKind == JsonValueKind.Object)
        {
            var title = GetString(en, "titleName");
            if (!string.IsNullOrWhiteSpace(title))
                return title;
        }

        foreach (var property in lp.EnumerateObject())
        {
            if (property.Value.ValueKind == JsonValueKind.Object)
            {
                var title = GetString(property.Value, "titleName");
                if (!string.IsNullOrWhiteSpace(title))
                    return title;
            }
        }

        return null;
    }

    /// <summary>
    /// The title id inside a content id, "UP8103-PPSA18454_00-0936750542714392" → "PPSA18454":
    /// the nine characters after the region and publisher, before the "_00". Null when
    /// <paramref name="contentId"/> is not one.
    /// </summary>
    public static string? TitleIdFromContentId(string? contentId)
    {
        if (contentId is null)
        {
            return null;
        }

        var value = contentId.Trim();
        if (value.Length < 19 || value[6] != '-' || value[16] != '_')
        {
            return null;
        }

        var titleId = value.Substring(7, 9);
        return titleId.AsSpan(0, 4).IndexOfAnyExceptInRange('A', 'Z') < 0 &&
               titleId.AsSpan(4).IndexOfAnyExceptInRange('0', '9') < 0
            ? titleId
            : null;
    }

    /// <summary>
    /// The title id of the first content id in a dump's contentids.json (a JSON array of
    /// content ids at the application root), for dumps without a param.json that has one.
    /// </summary>
    public static string? TryReadContentIdsTitleId(byte[] data)
    {
        if (data == null || data.Length == 0)
            return null;
        try
        {
            ReadOnlyMemory<byte> json = data;
            if (json.Span.StartsWith("\uFEFF"u8))
                json = json[3..];
            using var doc = JsonDocument.Parse(json);
            if (doc.RootElement.ValueKind != JsonValueKind.Array)
                return null;
            foreach (var element in doc.RootElement.EnumerateArray())
            {
                if (element.ValueKind == JsonValueKind.String && TitleIdFromContentId(element.GetString()) is { } titleId)
                    return titleId;
            }

            return null;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    // kernel.flexibleMemorySize: the title's flexible memory budget in bytes.
    public static ulong? TryReadFlexibleMemorySize(IFileSystem fs, string paramJsonPath) =>
        fs.Exists(paramJsonPath) && fs.TryReadAllBytes(paramJsonPath, out var data)
            ? TryReadFlexibleMemorySize(data)
            : null;

    public static ulong? TryReadFlexibleMemorySize(byte[] data)
    {
        if (data == null || data.Length == 0)
            return null;
        try
        {
            ReadOnlyMemory<byte> json = data;
            if (json.Span.StartsWith("﻿"u8))
                json = json[3..];
            using var doc = JsonDocument.Parse(json);
            if (doc.RootElement.ValueKind != JsonValueKind.Object ||
                !doc.RootElement.TryGetProperty("kernel", out var kernel) ||
                kernel.ValueKind != JsonValueKind.Object ||
                !kernel.TryGetProperty("flexibleMemorySize", out var size))
                return null;
            if (size.ValueKind == JsonValueKind.Number)
                return size.TryGetUInt64(out var number) ? number : null;
            if (size.ValueKind != JsonValueKind.String || size.GetString() is not { } text)
                return null;
            text = text.Trim();
            var hex = text.StartsWith("0x", StringComparison.OrdinalIgnoreCase);
            return ulong.TryParse(hex ? text[2..] : text,
                hex ? System.Globalization.NumberStyles.HexNumber : System.Globalization.NumberStyles.None,
                System.Globalization.CultureInfo.InvariantCulture, out var parsed) ? parsed : null;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    private static string? GetString(JsonElement parent, string propertyName) =>
        parent.TryGetProperty(propertyName, out var value) && value.ValueKind == JsonValueKind.String
            ? value.GetString()
            : null;
}
