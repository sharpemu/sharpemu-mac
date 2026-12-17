// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Scheduling;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Scheduling;

// A read the stopping GPU host refused reaches the slice, the command thread and the worker wrapped. DeferredCommandThread
// wraps a refusal in another UnlandedReadException (DeferredCommandThreadTests), but any other wrapper along the way, an
// InvalidOperationException included, must not hide it: each of them tells the stop from a failure through the whole chain.
public sealed class UnlandedReadExceptionTests
{
    [Fact]
    public void ARefusedReadIsTheStopHoweverDeepItIsWrapped()
    {
        var refused = new UnlandedReadException("refused");
        var onTheCommandThread = new InvalidOperationException("A command stream callback failed on the render thread.", refused);
        var onTheWorker = new InvalidOperationException("The command stream thread failed.", onTheCommandThread);

        Assert.True(UnlandedReadException.IsStop(refused));
        Assert.True(UnlandedReadException.IsStop(onTheCommandThread));
        Assert.True(UnlandedReadException.IsStop(onTheWorker));
    }

    [Fact]
    public void AnyOtherFailureIsNotTheStop()
    {
        Assert.False(UnlandedReadException.IsStop(null));
        Assert.False(UnlandedReadException.IsStop(new InvalidOperationException("failed")));
        Assert.False(UnlandedReadException.IsStop(
            new InvalidOperationException("The command stream thread failed.", new OperationCanceledException("stopping"))));
    }
}
