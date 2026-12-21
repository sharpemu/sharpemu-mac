// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// A draw that reuses the kept attachments (TryRestoreAttachments) and changes nothing of its rendering state leaves the
// kept state in place instead of copying it back (RenderRecorder.KeptRenderingInPlace). Every pass a draw begins must
// be the one the copy gave: the same attachments, and clears consumed the same way, through metadata clears, scope
// breaks while binding and plain repeats.
[Collection(SchedulingStateCollection.Name)]
public sealed class KeptRenderingInPlaceTests : IDisposable
{
    private readonly FatalScope _fatal = new();
    private readonly bool _saved = RenderRecorder.KeptRenderingInPlace;

    public void Dispose()
    {
        RenderRecorder.KeptRenderingInPlace = _saved;
        _fatal.Dispose();
    }

    private static (List<RenderingState> Begun, int Keeps) Run(bool inPlace)
    {
        RenderRecorder.KeptRenderingInPlace = inPlace;
        var host = new RecordingRenderHost { Scope = new DrawScopeToken(1, 1, 1) };
        var executor = new RenderExecutor(host, new FakePipelineProvider());
        var banks = Banks(withDepth: true);
        host.ColorMetadataClears[ColorBase] = new GpuClearColor();
        host.DepthMetadataClear = true;
        executor.DrawIndexed(1, banks, Indexed(3));
        host.ColorMetadataClears.Clear();
        host.DepthMetadataClear = false;
        executor.DrawIndexed(2, banks, Indexed(3));
        executor.DrawIndexed(3, banks, Indexed(3));
        // The scope ends while the next draw binds: the reused attachments are stripped of their clears on the draw's
        // own copy, which must then go back into the kept state.
        host.EndScopeOnBindingCommit = true;
        executor.DrawIndexed(4, banks, Indexed(3));
        host.EndScopeOnBindingCommit = false;
        executor.DrawIndexed(5, banks, Indexed(3));
        executor.DrawIndexed(6, banks, Indexed(3));
        host.ColorMetadataClears[ColorBase] = new GpuClearColor();
        host.DepthMetadataClear = true;
        executor.DrawIndexed(7, banks, Indexed(3));
        host.ColorMetadataClears.Clear();
        host.DepthMetadataClear = false;
        executor.DrawIndexed(8, banks, Indexed(3));
        return (host.BegunRenderings.ToList(), host.Calls.Count(call => call.StartsWith("keep_depth", StringComparison.Ordinal)));
    }

    [Fact]
    public void EveryPassBegunIsTheOneTheCopyBackGave()
    {
        var copied = Run(inPlace: false);
        var kept = Run(inPlace: true);

        Assert.True(copied.Keeps > 0);
        Assert.Equal(copied.Keeps, kept.Keeps);
        Assert.Equal(copied.Begun.Count, kept.Begun.Count);
        for (var index = 0; index < copied.Begun.Count; index++)
        {
            Assert.Equal(copied.Begun[index], kept.Begun[index]);
            Assert.Equal(copied.Begun[index].ColorAttachments[0].IsClear, kept.Begun[index].ColorAttachments[0].IsClear);
            Assert.Equal(copied.Begun[index].DepthStencilAttachment.DepthClear, kept.Begun[index].DepthStencilAttachment.DepthClear);
        }
    }

    // The clears a metadata clear loads are consumed by the first pass: the draws after it, kept in place, begin none.
    [Fact]
    public void AKeptDrawAfterAClearBeginsNoClear()
    {
        var (begun, _) = Run(inPlace: true);

        Assert.True(begun[0].ColorAttachments[0].IsClear);
        Assert.True(begun[0].DepthStencilAttachment.DepthClear);
        Assert.False(begun[1].ColorAttachments[0].IsClear);
        Assert.False(begun[1].DepthStencilAttachment.DepthClear);
        Assert.False(begun[2].DepthStencilAttachment.DepthClear);
    }
}
