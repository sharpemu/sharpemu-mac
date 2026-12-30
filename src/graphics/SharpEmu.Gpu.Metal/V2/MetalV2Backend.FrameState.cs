// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.FrameState;

namespace SharpEmu.Gpu.Metal.V2;

internal sealed partial class MetalV2Backend : IFrameStateBackend
{
    public IReadOnlyList<string> SaveFrameState(BinaryWriter writer, Func<bool> begin)
    {
        IReadOnlyList<string> lost = [];
        var host = MetalV2Presenter.EnsureHost();
        RunAfterPendingCommandStreams(() =>
        {
            if (begin())
            {
                lost = host.SaveFrameState(writer);
            }
        });
        return lost;
    }

    public string DescribeQueues() => MetalV2Presenter.IsStarted ? $"{MetalV2Presenter.Host.CommandStream.DescribeHeads().Trim()}; {MetalV2Presenter.Host.DescribeWork()}" : "no queue ran yet";

    public IReadOnlyList<string> LoadFrameState(BinaryReader reader, bool images)
    {
        IReadOnlyList<string> notes = [];
        MetalV2Presenter.EnsureStarted(1280, 720);
        var host = MetalV2Presenter.EnsureHost();
        RunAfterPendingCommandStreams(() => notes = host.LoadFrameState(reader, images));
        return notes;
    }

    public void Settle()
    {
        var host = MetalV2Presenter.EnsureHost();
        RunAfterPendingCommandStreams(host.SynchronizeGpu);
    }

    public IReadOnlyList<ulong> StandsAt() => MetalV2Presenter.IsStarted ? MetalV2Presenter.Host.StandsAt() : [];

    public bool StandsStill() => !MetalV2Presenter.IsStarted || MetalV2Presenter.Host.StandsStill();

    public bool StreamsStand() => !MetalV2Presenter.IsStarted || MetalV2Presenter.Host.CommandStream.StandsStill();

    public void LookAgain()
    {
        if (MetalV2Presenter.IsStarted)
        {
            MetalV2Presenter.Host.CommandStream.LookAgain();
        }
    }

    public void KeepGpuBusy(Action<double, double> filled) => MetalV2Presenter.EnsureHost().KeepGpuBusy(filled);

    public ulong RecordedWork => MetalV2Presenter.Host.RecordedWork;

    public ulong FinishedWork => MetalV2Presenter.IsStarted ? MetalV2Presenter.Host.Completions.SignaledValue : 0;

    public string? Preparing => MetalShaderPrewarm.Gate is { IsHolding: true } gate ? $"the shader prewarm: {gate.Progress} of {gate.Total}" : null;
}
