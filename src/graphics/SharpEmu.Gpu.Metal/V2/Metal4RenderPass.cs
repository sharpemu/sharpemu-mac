// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>MTL4RenderPassDescriptors: the attachments are the classic API's, the descriptor around them is not.</summary>
internal static class Metal4RenderPass
{
    private const int ColorAttachments = 8;

    /// <summary>
    /// The descriptor itself when it is a Metal 4 one, or else a Metal 4 one with what the classic
    /// <paramref name="descriptor"/> says, owned by the caller.
    /// </summary>
    public static nint From(nint descriptor)
    {
        if (MetalNative.SendBool(descriptor, Sel.IsKindOfClass, Sel.Modern))
        {
            return descriptor;
        }

        var modern = MetalNative.Send(Sel.Modern, Sel.New);
        var from = MetalNative.Send(descriptor, Sel.ColorAttachments);
        var to = MetalNative.Send(modern, Sel.ColorAttachments);
        for (nuint index = 0; index < ColorAttachments; index++)
        {
            var attachment = MetalNative.SendAtIndex(from, Sel.AtIndex, index);
            if (MetalNative.Send(attachment, Sel.Texture) != 0)
            {
                MetalNative.SendSetAtIndex(to, Sel.SetAtIndex, attachment, index);
            }
        }

        MetalNative.SendVoid(modern, Sel.SetDepthAttachment, MetalNative.Send(descriptor, Sel.DepthAttachment));
        MetalNative.SendVoid(modern, Sel.SetStencilAttachment, MetalNative.Send(descriptor, Sel.StencilAttachment));
        MetalNative.SendVoid(modern, Sel.SetVisibilityResultBuffer, MetalNative.Send(descriptor, Sel.VisibilityResultBuffer));
        foreach (var (get, set) in Sel.Sizes)
        {
            MetalV2Native.SendVoidValue(modern, set, MetalV2Native.SendValue(descriptor, get));
        }

        CopySamplePositions(descriptor, modern);
        return modern;
    }

    // A pass that places its samples itself (MetalRenderHost.CentreFirstDepthSample). None placed is a count of zero.
    private static unsafe void CopySamplePositions(nint from, nint to)
    {
        // Asked with a count, Metal fails an assertion where it is not the number the pass has.
        var count = (nuint)MetalV2Native.SendRange(from, Sel.GetSamplePositions, 0, 0);
        if (count is 0 or > MaximumSamples)
        {
            return;
        }

        // MTLSamplePosition is two floats.
        var positions = stackalloc float[2 * MaximumSamples];
        MetalV2Native.SendRange(from, Sel.GetSamplePositions, (nuint)positions, count);
        MetalV2Native.SendVoidArray(to, Sel.SetSamplePositions, (nint)positions, count);
    }

    private const int MaximumSamples = 8;

    /// <summary>Names what the pass reads and writes on its own: the attachments, their resolve targets, the visibility results.</summary>
    public static void Name(nint descriptor, Metal4Recording recording)
    {
        var colors = MetalNative.Send(descriptor, Sel.ColorAttachments);
        for (nuint index = 0; index < ColorAttachments; index++)
        {
            NameAttachment(MetalNative.SendAtIndex(colors, Sel.AtIndex, index), recording);
        }

        NameAttachment(MetalNative.Send(descriptor, Sel.DepthAttachment), recording);
        NameAttachment(MetalNative.Send(descriptor, Sel.StencilAttachment), recording);
        if (MetalNative.Send(descriptor, Sel.VisibilityResultBuffer) is not 0 and var results)
        {
            recording.Name(results, Metal4ResourceKind.Resident);
        }
    }

    private static void NameAttachment(nint attachment, Metal4Recording recording)
    {
        if (attachment == 0 || MetalNative.Send(attachment, Sel.Texture) is not (not 0 and var texture))
        {
            return;
        }

        recording.Name(texture, Metal4ResourceKind.Resident);
        if (MetalNative.Send(attachment, Sel.ResolveTexture) is not 0 and var resolve)
        {
            recording.Name(resolve, Metal4ResourceKind.Resident);
        }
    }

    private static class Sel
    {
        public static readonly nint Modern = MetalNative.Class("MTL4RenderPassDescriptor");
        public static readonly nint New = MetalNative.Selector("new");
        public static readonly nint IsKindOfClass = MetalNative.Selector("isKindOfClass:");
        public static readonly nint ColorAttachments = MetalNative.Selector("colorAttachments");
        public static readonly nint AtIndex = MetalNative.Selector("objectAtIndexedSubscript:");
        public static readonly nint SetAtIndex = MetalNative.Selector("setObject:atIndexedSubscript:");
        public static readonly nint Texture = MetalNative.Selector("texture");
        public static readonly nint ResolveTexture = MetalNative.Selector("resolveTexture");
        public static readonly nint DepthAttachment = MetalNative.Selector("depthAttachment");
        public static readonly nint SetDepthAttachment = MetalNative.Selector("setDepthAttachment:");
        public static readonly nint StencilAttachment = MetalNative.Selector("stencilAttachment");
        public static readonly nint SetStencilAttachment = MetalNative.Selector("setStencilAttachment:");
        public static readonly nint VisibilityResultBuffer = MetalNative.Selector("visibilityResultBuffer");
        public static readonly nint SetVisibilityResultBuffer = MetalNative.Selector("setVisibilityResultBuffer:");

        public static readonly nint GetSamplePositions = MetalNative.Selector("getSamplePositions:count:");
        public static readonly nint SetSamplePositions = MetalNative.Selector("setSamplePositions:count:");

        public static readonly (nint Get, nint Set)[] Sizes =
        [
            (MetalNative.Selector("renderTargetArrayLength"), MetalNative.Selector("setRenderTargetArrayLength:")),
            (MetalNative.Selector("defaultRasterSampleCount"), MetalNative.Selector("setDefaultRasterSampleCount:")),
            (MetalNative.Selector("renderTargetWidth"), MetalNative.Selector("setRenderTargetWidth:")),
            (MetalNative.Selector("renderTargetHeight"), MetalNative.Selector("setRenderTargetHeight:")),
        ];
    }
}
