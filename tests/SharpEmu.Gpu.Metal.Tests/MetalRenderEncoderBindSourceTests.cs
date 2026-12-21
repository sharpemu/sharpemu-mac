// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// SHARPEMU_METAL_ENCODE_VERIFY compares a draw's binds with a record of what was sent to the render encoder, because
/// Metal cannot read an encoder's bindings back. The record is only as complete as its writers: every vertex, mesh and
/// fragment buffer, bytes or offset bind goes through MetalRenderHost.SendRenderBuffer, SendRenderBytes or
/// SendRenderBufferOffset (MetalRenderHost.RenderEncoderBinds.cs), which note it and forget the host's shadow of the slot.
/// A send of one of those selectors anywhere else in the backend would draw with a slot the record and the shadow do not
/// know, which is the bug class of the point-size block in slot 30. Source only; no device.
/// </summary>
public sealed partial class MetalRenderEncoderBindSourceTests
{
    private const string BindsFile = "MetalRenderHost.RenderEncoderBinds.cs";

    // Encoders of their own (a mixed-sample copy pass, the presenter's HDR pass), never the render encoder the draws use.
    private static readonly string[] OwnEncoderFiles = ["MetalRenderHost.MixedSampleColor.cs", "MetalV2Presenter.Hdr.cs"];

    // A Send* call whose selector argument is one of the stage bind selector fields or the helpers' selector maps.
    [GeneratedRegex(@"Send\w*\(\s*[^,()]+,\s*(?<selector>SelSet(?:Vertex|Fragment|Mesh)(?:Buffer|Bytes|BufferOffset)\b|(?:Buffer|Bytes|Offset)SelectorOf\()")]
    private static partial Regex StageSelectorSend();

    // A selector for those binds made from its name.
    [GeneratedRegex(@"Selector\(\s*""set(?:Vertex|Fragment|Mesh|Object)(?:Buffer|Bytes|BufferOffset)\b")]
    private static partial Regex StageSelectorName();

    private static string FindCheckoutRoot()
    {
        for (var directory = new DirectoryInfo(AppContext.BaseDirectory); directory is not null; directory = directory.Parent)
        {
            if (File.Exists(Path.Combine(directory.FullName, "SharpEmu.slnx")))
            {
                return directory.FullName;
            }
        }

        throw new DirectoryNotFoundException("The checkout root (SharpEmu.slnx) is not above the test binaries.");
    }

    private static IEnumerable<string> BackendFiles() =>
        Directory.EnumerateFiles(Path.Combine(FindCheckoutRoot(), "src", "graphics", "SharpEmu.Gpu.Metal"), "*.cs", SearchOption.AllDirectories);

    [Fact]
    public void OnlyTheTrackedSendersBindVertexMeshAndFragmentSlots()
    {
        var offenders = new List<string>();
        var bindsFileSeen = false;
        foreach (var path in BackendFiles())
        {
            var name = Path.GetFileName(path);
            if (name == BindsFile)
            {
                bindsFileSeen = true;
                continue;
            }

            var text = File.ReadAllText(path);
            foreach (Match match in StageSelectorSend().Matches(text))
            {
                offenders.Add($"{name}:{LineOf(text, match.Index)} sends {match.Groups["selector"].Value}");
            }

            if (!OwnEncoderFiles.Contains(name))
            {
                foreach (Match match in StageSelectorName().Matches(text))
                {
                    var line = LineOf(text, match.Index);
                    // The selector fields themselves are declared once, by name.
                    if (!LineText(text, match.Index).Contains("static readonly nint SelSet", StringComparison.Ordinal))
                    {
                        offenders.Add($"{name}:{line} names a stage bind selector");
                    }
                }
            }
        }

        Assert.True(bindsFileSeen, $"{BindsFile} was not found under the backend.");
        Assert.True(offenders.Count == 0, "Stage binds outside the tracked senders:\n" + string.Join("\n", offenders));
    }

    // The scan is not vacuous: it finds the sends in the tracked senders' own file, and a raw send written elsewhere.
    [Fact]
    public void TheScanFindsARawSendAndANamedSelector()
    {
        var binds = File.ReadAllText(BackendFiles().Single(path => Path.GetFileName(path) == BindsFile));
        Assert.Equal(3, StageSelectorSend().Count(binds));
        Assert.Matches(StageSelectorSend(), "MetalNative.SendSetBuffer(\n    _renderEncoder, SelSetVertexBuffer, buffer, 0, 30);");
        Assert.Matches(StageSelectorSend(), "MetalV2Native.SendSetBytes(_renderEncoder, SelSetVertexBytes, (nint)block, 16, 30);");
        Assert.Matches(StageSelectorName(), "var selector = MetalNative.Selector(\"setVertexBuffer:offset:atIndex:\");");
    }

    private static int LineOf(string text, int index) => text.AsSpan(0, index).Count('\n') + 1;

    private static string LineText(string text, int index)
    {
        var start = text.LastIndexOf('\n', Math.Max(0, index - 1)) + 1;
        var end = text.IndexOf('\n', index);
        return text[start..(end < 0 ? text.Length : end)];
    }
}
