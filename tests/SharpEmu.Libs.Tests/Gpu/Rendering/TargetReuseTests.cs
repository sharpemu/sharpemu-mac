// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Images;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// Which draws keep the previous draw's targets under another depth state (SHARPEMU_KEEP_TARGETS_ACROSS_DEPTH_STATE) and behind
// deferred fragment stores (SHARPEMU_KEEP_TARGETS_BEHIND_STORES), and each event that has to end that.
[Collection(SchedulingStateCollection.Name)]
public sealed class TargetReuseTests : IDisposable
{
    // DB_DEPTH_CONTROL: Z_ENABLE, Z_WRITE_ENABLE, ZFUNC and the stencil test.
    private const uint TestAlways = 0x72;
    private const uint TestLess = 0x12;
    private const uint WriteAlways = 0x76;
    private const uint WriteLess = 0x16;
    private const uint StencilTest = 0x73;

    private readonly RecordingRenderHost _host = new();
    private readonly FakePipelineProvider _pipelines = new();
    private readonly RenderExecutor _executor;
    private readonly FatalScope _fatal = new();
    private readonly int _depthState = LiveSwitches.KeepTargetsAcrossDepthState.Value;
    private readonly int _stores = LiveSwitches.KeepTargetsBehindStores.Value;
    private ulong _submit;

    public TargetReuseTests()
    {
        _executor = new RenderExecutor(_host, _pipelines);
        _host.Scope = new DrawScopeToken(1, 1, 1);
        _host.WideTargetReuse = true;
        _host.OrdersVertexWritesInsidePass = true;
        _host.DefersFragmentWritePassEnd = true;
        _pipelines.Graphics = Programs(vertexBuffers: [new VertexInputBuffer(VertexBase, 16, 4)]);
        LiveSwitches.KeepTargetsAcrossDepthState.SetNow(1);
        LiveSwitches.KeepTargetsBehindStores.SetNow(1);
    }

    public void Dispose()
    {
        LiveSwitches.KeepTargetsAcrossDepthState.SetNow(_depthState);
        LiveSwitches.KeepTargetsBehindStores.SetNow(_stores);
        _fatal.Dispose();
    }

    private static void Write(RegisterBanks banks, uint offset, uint value) => RegisterWriteTable.WriteContextEntry(banks, offset, value, 0);

    private static RegisterBanks DepthBanks(uint depthControl, bool stencil = false)
    {
        var banks = Banks();
        banks.Context.DepthTarget = RegisterWords.Depth(DepthBase, 64, 64, stencilBase: stencil ? StencilBase : 0);
        Write(banks, ContextRegisterOffset.DbDepthControl, depthControl);
        return banks;
    }

    // The attachments a draw acquired, and whether it drew at all.
    private int Acquired(RegisterBanks banks)
    {
        _host.Calls.Clear();
        _executor.DrawIndexed(++_submit, banks, Indexed(3));
        Assert.Contains(_host.Calls, call => call.StartsWith("draw_indexed 3 ", StringComparison.Ordinal));
        return _host.Calls.Count(call => call.StartsWith("acquire_", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData(1, 0)]
    [InlineData(0, 2)]
    public void AnotherDepthTestKeepsTheTargets(int mode, int acquired)
    {
        LiveSwitches.KeepTargetsAcrossDepthState.SetNow(mode);
        var banks = DepthBanks(WriteAlways);
        Assert.Equal(2, Acquired(banks));
        foreach (var control in new[] { WriteLess, TestAlways, TestLess, WriteAlways })
        {
            Write(banks, ContextRegisterOffset.DbDepthControl, control);
            Assert.Equal(acquired, Acquired(banks));
        }
    }

    [Fact]
    public void AUseTheAttachmentWasNotAcquiredForAcquiresIt()
    {
        var banks = DepthBanks(TestAlways, stencil: true);
        Assert.Equal(2, Acquired(banks));
        Write(banks, ContextRegisterOffset.DbDepthControl, TestLess);
        Assert.Equal(0, Acquired(banks));
        // Depth writes, then the stencil plane: neither was announced to the image cache.
        Write(banks, ContextRegisterOffset.DbDepthControl, WriteLess);
        Assert.Equal(2, Acquired(banks));
        Write(banks, ContextRegisterOffset.DbDepthControl, StencilTest);
        Assert.Equal(2, Acquired(banks));
    }

    // Something inside a read-only draw moves the image cache on: what the writes before it announced no longer stands.
    [Theory]
    [InlineData(false, 0)]
    [InlineData(true, 2)]
    public void AWriteBehindAReadOnlyDrawThatMovedTheCacheIsAnnouncedAgain(bool moved, int acquired)
    {
        var banks = DepthBanks(WriteAlways);
        Assert.Equal(2, Acquired(banks));
        Write(banks, ContextRegisterOffset.DbDepthControl, TestAlways);
        if (moved) _host.OnBindingCommit = () => _host.Scope = new DrawScopeToken(1, 2, 1);
        Assert.Equal(0, Acquired(banks));
        _host.OnBindingCommit = null;
        // Another read-only state still stands on the attachments, so the draw above did keep them.
        Write(banks, ContextRegisterOffset.DbDepthControl, TestLess);
        Assert.Equal(0, Acquired(banks));
        Write(banks, ContextRegisterOffset.DbDepthControl, WriteLess);
        Assert.Equal(acquired, Acquired(banks));
    }

    [Theory]
    [InlineData("depth clear")]
    [InlineData("depth address")]
    [InlineData("colour address")]
    [InlineData("pass")]
    [InlineData("binding epoch")]
    [InlineData("image set")]
    public void WhatTheAttachmentsStandOnEndsTheReuse(string change)
    {
        var banks = DepthBanks(WriteAlways);
        Assert.Equal(2, Acquired(banks));
        Write(banks, ContextRegisterOffset.DbDepthControl, WriteLess);
        Assert.Equal(0, Acquired(banks));
        Write(banks, ContextRegisterOffset.DbDepthControl, TestLess);
        switch (change)
        {
            case "depth clear": Write(banks, ContextRegisterOffset.DbRenderControl, 1); break;
            case "depth address":
                Write(banks, ContextRegisterOffset.DbZReadBase, (uint)((DepthBase + 0x8_0000) >> 8));
                Write(banks, ContextRegisterOffset.DbZWriteBase, (uint)((DepthBase + 0x8_0000) >> 8));
                break;
            case "colour address": Write(banks, ContextRegisterOffset.CbColor0Base, (uint)(SecondColorBase >> 8)); break;
            case "pass": _host.Scope = new DrawScopeToken(2, 1, 1); break;
            case "binding epoch": _host.Scope = new DrawScopeToken(1, 2, 1); break;
            case "image set": _host.Scope = new DrawScopeToken(1, 1, 2); break;
            default: throw new InvalidOperationException(change);
        }

        Assert.Equal(2, Acquired(banks));
    }

    [Fact]
    public void AnotherClearValueIsAnotherAttachment()
    {
        var banks = DepthBanks(WriteAlways);
        Write(banks, ContextRegisterOffset.DbRenderControl, 1);
        Write(banks, ContextRegisterOffset.DbDepthClear, BitConverter.SingleToUInt32Bits(0.25f));
        Assert.Equal(2, Acquired(banks));
        Write(banks, ContextRegisterOffset.DbDepthClear, BitConverter.SingleToUInt32Bits(0.75f));
        Assert.Equal(2, Acquired(banks));
        Assert.Equal(0.75f, BitConverter.UInt32BitsToSingle(_host.BegunRenderings[^1].DepthStencilAttachment.ClearWord0));
    }

    // A target the find gave another level or size than was asked keeps what it found; verify compares the resolution itself.
    [Theory]
    [InlineData(1, 0)]
    [InlineData(2, 2)]
    public void AnAdjustedTargetKeepsWhatWasFound(int mode, int acquired)
    {
        LiveSwitches.KeepTargetsAcrossDepthState.SetNow(mode);
        _host.ResolvedAttachment = (1, 0, new GpuExtent2D(32, 32));
        var banks = DepthBanks(WriteAlways);
        Assert.Equal(2, Acquired(banks));
        var found = _host.BegunRenderings[^1];
        Assert.Equal(32u, found.Width);
        foreach (var control in new[] { TestLess, WriteLess })
        {
            Write(banks, ContextRegisterOffset.DbDepthControl, control);
            Assert.Equal(acquired, Acquired(banks));
            Assert.Equal((found.Width, found.Height), (_host.BegunRenderings[^1].Width, _host.BegunRenderings[^1].Height));
        }
    }

    private void StoreAt(ulong address, bool vertex = false, bool unknown = false)
    {
        var written = new BufferResourceInfo(false, true, false, false, false, 4, 0);
        var descriptor = BufferDescriptor(address, 4, 16);
        _pipelines.Graphics = Programs(
            vertexStage: vertex ? Stage(Program(ShaderStageKind.Vertex, usesDeviceAddresses: true, writesDeviceAddresses: true)) : Stage(Program(ShaderStageKind.Vertex)),
            pixelStage: unknown
                ? Stage(Program(ShaderStageKind.Pixel, usesDeviceAddresses: true, writesDeviceAddresses: true))
                : Stage(Program(ShaderStageKind.Pixel, buffers: [written]), buffers: [descriptor]));
    }

    private const ulong Beside = RecordingRenderHost.MemoryBase + 0x60_0000;

    [Theory]
    [InlineData("beside", 1, 0)]
    [InlineData("beside", 0, 2)]
    [InlineData("over the colour target", 1, 2)]
    [InlineData("over the depth target", 1, 2)]
    [InlineData("over the stencil plane", 1, 2)]
    [InlineData("unknown bytes", 1, 2)]
    [InlineData("vertex stores", 1, 2)]
    public void ADrawBehindDeferredStoresKeepsTheTargetsTheyCannotReach(string stores, int mode, int acquired)
    {
        LiveSwitches.KeepTargetsBehindStores.SetNow(mode);
        var banks = DepthBanks(WriteAlways, stencil: true);
        StoreAt(stores switch
        {
            "over the colour target" => ColorBase + 0x100,
            "over the depth target" => DepthBase + 0x100,
            "over the stencil plane" => StencilBase + 0x100,
            _ => Beside,
        }, vertex: stores == "vertex stores", unknown: stores == "unknown bytes");
        Assert.Equal(2, Acquired(banks));
        Assert.DoesNotContain("end_rendering", _host.Calls);
        _pipelines.Graphics = Programs();
        Assert.Equal(acquired, Acquired(banks));
    }

    // Without attachments the rendering area is the draw's own scissor.
    [Fact]
    public void ADrawWithoutAttachmentsRendersIntoItsOwnScissor()
    {
        var banks = Banks();
        banks.Context.RenderTargetMask = 0;
        // EXEC_ON_NOOP: the pixel program runs, though the draw writes no target.
        Write(banks, ContextRegisterOffset.DbShaderControl, 1u << 10);
        foreach (var size in new[] { 64u, 32u, 48u })
        {
            Write(banks, ContextRegisterOffset.PaScScreenScissorTl, 0);
            Write(banks, ContextRegisterOffset.PaScScreenScissorBr, size | (size << 16));
            Assert.Equal(0, Acquired(banks));
            Assert.Equal((size, size), (_host.BegunRenderings[^1].Width, _host.BegunRenderings[^1].Height));
        }
    }

    // verify: something changed an attachment and moved no epoch.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void VerifyNamesTheSwitchWhoseTargetsWereNotTheOnesAcquiredAgain(bool stores)
    {
        LiveSwitches.KeepTargetsAcrossDepthState.SetNow(2);
        LiveSwitches.KeepTargetsBehindStores.SetNow(2);
        var banks = DepthBanks(WriteAlways);
        if (stores) StoreAt(Beside);
        Acquired(banks);
        _pipelines.Graphics = Programs();
        if (!stores) Write(banks, ContextRegisterOffset.DbDepthControl, TestLess);
        _host.ColorMetadataClears[ColorBase] = default;
        var fatal = Assert.ThrowsAny<Exception>(() => Acquired(banks));
        Assert.Contains(
            stores ? "SHARPEMU_KEEP_TARGETS_BEHIND_STORES=verify: the acquire step" : "SHARPEMU_KEEP_TARGETS_ACROSS_DEPTH_STATE=verify: the acquire step",
            fatal.Message);
        Assert.Contains("packet=0x", fatal.Message);
    }

    [Fact]
    public void VerifyPassesWhereNothingMoved()
    {
        LiveSwitches.KeepTargetsAcrossDepthState.SetNow(2);
        LiveSwitches.KeepTargetsBehindStores.SetNow(2);
        var banks = DepthBanks(WriteAlways, stencil: true);
        Acquired(banks);
        foreach (var control in new[] { WriteLess, TestAlways, WriteAlways })
        {
            StoreAt(Beside);
            Write(banks, ContextRegisterOffset.DbDepthControl, control);
            // The acquisition is made to be compared.
            Assert.Equal(2, Acquired(banks));
            _pipelines.Graphics = Programs();
            Assert.Equal(2, Acquired(banks));
        }
    }

    private static string Report() => RenderRecorderStatistics.TakeInPlaceReport();

    private static void OnAnotherThread(Action action)
    {
        var thread = new Thread(() => action());
        thread.Start();
        thread.Join();
    }

    private static void Once(Action<Action?> set, Action action) => set(() =>
    {
        set(null);
        action();
    });

    private RegisterBanks SecondDrawKeepsTargets(bool stores)
    {
        LiveSwitches.KeepTargetsAcrossDepthState.SetNow(2);
        LiveSwitches.KeepTargetsBehindStores.SetNow(2);
        var banks = DepthBanks(WriteAlways);
        if (stores) StoreAt(Beside);
        Acquired(banks);
        _pipelines.Graphics = Programs();
        if (!stores) Write(banks, ContextRegisterOffset.DbDepthControl, TestLess);
        Report();
        return banks;
    }

    // A guest thread's store moves the binding epoch between the check of the scope and the end of the step made again
    // (MetalImageCache.MarkPreciseCpuWrite). The draw takes what an ordinary draw would, and the next one is compared again.
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void VerifyTellsAnotherThreadsStoreFromADifference(bool stores, bool acquire)
    {
        var banks = SecondDrawKeepsTargets(stores);
        Once(action => { if (acquire) _host.OnAcquireColor = action; else _host.OnFindAttachment = action; },
            () => OnAnotherThread(() => _host.MoveScope()));
        // Raced inside the acquire step: its own acquisition is the draw's, there is no second one.
        Assert.Equal(2, Acquired(banks));
        var report = Report();
        Assert.Contains("targets_verify_raced=1 ", report);
        Assert.Contains("targets_verify_settled=0 ", report);
        Assert.Contains("targets_verified=0 ", report);

        if (stores) return;
        Write(banks, ContextRegisterOffset.DbDepthControl, TestAlways);
        Acquired(banks);
        report = Report();
        Assert.Contains("targets_verify_raced=0 ", report);
        Assert.Contains("targets_verified=1 ", report);
    }

    // Another thread's store does not lose the clear that the raced acquisition took over.
    [Fact]
    public void ARacedAcquisitionKeepsTheClearItTook()
    {
        var banks = SecondDrawKeepsTargets(stores: false);
        _host.ColorMetadataClears[ColorBase] = default;
        Once(action => _host.OnAcquireColor = action, () =>
        {
            _host.ColorMetadataClears.Clear();
            OnAnotherThread(() => _host.MoveScope());
        });
        Acquired(banks);
        Assert.True(_host.BegunRenderings[^1].ColorAttachments[0].IsClear);
        Assert.Contains("targets_verify_raced=1 ", Report());
    }

    // The lookup of the verify is the first behind GPU work that completed: it drops a deferral of the target's DCC keys, which
    // moves the epoch and nothing else (MetalDccMaterializationTests.ALookupBehindCompletedWorkOnlySettlesTheKeys). The kept
    // targets stand and their acquisition is still compared.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void VerifyTellsALookupThatOnlySettledKeysFromADifference(bool stores)
    {
        var banks = SecondDrawKeepsTargets(stores);
        Once(action => _host.OnFindAttachment = action, () => _host.MoveScope(change: false));
        Assert.Equal(2, Acquired(banks));
        var report = Report();
        Assert.Contains("targets_verify_settled=1 ", report);
        Assert.Contains("targets_verify_raced=0 ", report);
        Assert.Contains("targets_verified=1 ", report);

        // A difference beside it is still one.
        if (stores) return;
        Once(action => _host.OnFindAttachment = action, () => _host.MoveScope(change: false));
        _host.ColorMetadataClears[ColorBase] = default;
        Write(banks, ContextRegisterOffset.DbDepthControl, TestAlways);
        Assert.Contains("the acquire step", Assert.ThrowsAny<Exception>(() => Acquired(banks)).Message);
    }

    // The same moves by the step itself: what it found kept is not what the image cache holds now.
    [Theory]
    [InlineData(false, false, true)]
    [InlineData(false, true, true)]
    [InlineData(true, false, true)]
    [InlineData(true, true, true)]
    [InlineData(false, false, false)]
    public void VerifyStopsAtAStepThatChangedTheImageCache(bool stores, bool acquire, bool tells)
    {
        var banks = SecondDrawKeepsTargets(stores);
        _host.TellsScopeMoves = tells;
        // A host that does not tell whose moves they are: another thread's stops it as well.
        Action move = tells ? () => _host.MoveScope() : () => OnAnotherThread(() => _host.MoveScope(change: false));
        Once(action => { if (acquire) _host.OnAcquireColor = action; else _host.OnFindAttachment = action; }, move);
        var fatal = Assert.ThrowsAny<Exception>(() => Acquired(banks));
        Assert.Contains($"the {(acquire ? "acquire" : "find")} step of a draw differs", fatal.Message);
        Assert.Contains("it changed what the image cache holds", fatal.Message);
    }

    [Fact]
    public void VerifyStopsAtAStepThatEndedThePass()
    {
        var banks = SecondDrawKeepsTargets(stores: false);
        Once(action => _host.OnFindAttachment = action, () => _host.EndScope());
        Assert.Contains("it ended the pass", Assert.ThrowsAny<Exception>(() => Acquired(banks)).Message);
    }

    // The uses against the questions the host asks of the state itself.
    [Fact]
    public void TheUsesFollowTheDepthState()
    {
        var depthOnly = GpuFormat.D32Sfloat;
        var both = GpuFormat.D32SfloatS8Uint;
        var none = default(DepthStencilState);
        Assert.Equal(DepthAttachmentUse.None, none.Uses(depthOnly));
        Assert.Equal(DepthAttachmentUse.UsesStencil, (none with { StencilTestEnabled = true }).Uses(both));
        // Writes with the test off: the host's test becomes Always and writes.
        Assert.Equal(DepthAttachmentUse.Writes | DepthAttachmentUse.WritesDepthPlane | DepthAttachmentUse.UsesDepth,
            (none with { DepthWriteEnabled = true }).Uses(both) & ~DepthAttachmentUse.WritesAspects);
        Assert.Equal(DepthAttachmentUse.Writes | DepthAttachmentUse.WritesDepthPlane | DepthAttachmentUse.WritesAspects | DepthAttachmentUse.UsesDepth,
            (none with { DepthWriteEnabled = true, DepthTestEnabled = true }).Uses(depthOnly));
        Assert.True((none with { StencilClearEnabled = true }).Uses(both).HasFlag(DepthAttachmentUse.UsesStencil | DepthAttachmentUse.Writes));
        // A test reads the depth plane, whether it writes or not.
        Assert.Equal(DepthAttachmentUse.UsesDepth, (none with { DepthTestEnabled = true }).Uses(both));
        Assert.Equal(DepthAttachmentUse.UsesDepth, (none with { DepthBoundsTestEnabled = true }).Uses(both));
    }
}
