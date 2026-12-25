// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Np;
using Xunit;

namespace SharpEmu.Libs.Tests.Np;

public sealed class NpSessionSignalingExportsTests : IDisposable
{
    private const ulong MemoryBase = 0x1_0000_0000;
    private const ulong Parameter = MemoryBase + 0x100;
    private const ulong Output = MemoryBase + 0x200;
    private const int SignedOut = unchecked((int)0x80550006);
    private const int NotInitialized = unchecked((int)0x80553301);
    private const int AlreadyInitialized = unchecked((int)0x80553302);
    private const int InvalidArgument = unchecked((int)0x80553303);
    private const int ContextNotFound = unchecked((int)0x80553308);
    private const int GroupNotFound = unchecked((int)0x8055330A);
    private const int ConnectionNotFound = unchecked((int)0x8055330C);

    private static readonly (Func<CpuContext, int> Export, int OfflineResult)[] ContextCalls =
    [
        (NpSessionSignalingExports.NpSessionSignalingRequestPrepare, SignedOut),
        (NpSessionSignalingExports.NpSessionSignalingActivateSession, SignedOut),
        (NpSessionSignalingExports.NpSessionSignalingActivateUser, SignedOut),
        (NpSessionSignalingExports.NpSessionSignalingGetLocalNetInfo, SignedOut),
        (NpSessionSignalingExports.NpSessionSignalingDeactivate, GroupNotFound),
        (NpSessionSignalingExports.NpSessionSignalingGetConnectionInfo, ConnectionNotFound),
        (NpSessionSignalingExports.NpSessionSignalingGetConnectionStatus, ConnectionNotFound),
    ];

    private readonly CpuContext _context = new(new FakeCpuMemory(MemoryBase, 0x1000), Generation.Gen5);

    public NpSessionSignalingExportsTests() => NpSessionSignalingExports.ResetRuntimeState();

    public void Dispose() => NpSessionSignalingExports.ResetRuntimeState();

    // A title takes any result but 0 for a failure and reads the id from the output.
    [Fact]
    public void AContextIsReturnedThroughTheOutput()
    {
        Assert.Equal(0, Call(NpSessionSignalingExports.NpSessionSignalingInitialize, Parameter));
        Assert.Equal(0, Call(NpSessionSignalingExports.NpSessionSignalingCreateContext2, Parameter, Output));
        Assert.True(_context.TryReadUInt32(Output, out var first));
        Assert.Equal(0, Call(NpSessionSignalingExports.NpSessionSignalingCreateContext2, Parameter, Output));
        Assert.True(_context.TryReadUInt32(Output, out var second));
        Assert.NotEqual(0U, first);
        Assert.NotEqual(first, second);

        Assert.Equal(InvalidArgument, Call(NpSessionSignalingExports.NpSessionSignalingCreateContext2, 0, Output));
        Assert.Equal(InvalidArgument, Call(NpSessionSignalingExports.NpSessionSignalingCreateContext2, Parameter));

        Assert.Equal(0, Call(NpSessionSignalingExports.NpSessionSignalingDestroyContext, first));
        Assert.Equal(ContextNotFound, Call(NpSessionSignalingExports.NpSessionSignalingDestroyContext, first));
        Assert.Equal(0, Call(NpSessionSignalingExports.NpSessionSignalingDestroyContext, second));
    }

    [Fact]
    public void NoConnectionStartsWithoutPsnAndWrongContextsAreRefused()
    {
        Assert.Equal(0, Call(NpSessionSignalingExports.NpSessionSignalingInitialize, Parameter));
        Assert.Equal(0, Call(NpSessionSignalingExports.NpSessionSignalingCreateContext2, Parameter, Output));
        Assert.True(_context.TryReadUInt32(Output, out var id));
        foreach (var (export, offlineResult) in ContextCalls)
        {
            Assert.Equal(offlineResult, Call(export, id, 1));
            Assert.Equal(ContextNotFound, Call(export, id + 1, 1));
        }
    }

    [Fact]
    public void TerminateEndsEveryContextAndAllowsANewStart()
    {
        Assert.Equal(NotInitialized, Call(NpSessionSignalingExports.NpSessionSignalingTerminate));
        Assert.Equal(
            NotInitialized,
            Call(NpSessionSignalingExports.NpSessionSignalingCreateContext2, Parameter, Output));
        Assert.Equal(0, Call(NpSessionSignalingExports.NpSessionSignalingInitialize, Parameter));
        Assert.Equal(AlreadyInitialized, Call(NpSessionSignalingExports.NpSessionSignalingInitialize, Parameter));
        Assert.Equal(0, Call(NpSessionSignalingExports.NpSessionSignalingCreateContext2, Parameter, Output));
        Assert.True(_context.TryReadUInt32(Output, out var id));

        Assert.Equal(0, Call(NpSessionSignalingExports.NpSessionSignalingTerminate));
        foreach (var (export, _) in ContextCalls)
        {
            Assert.Equal(NotInitialized, Call(export, id, 1));
        }

        Assert.Equal(0, Call(NpSessionSignalingExports.NpSessionSignalingInitialize, Parameter));
        Assert.Equal(ContextNotFound, Call(NpSessionSignalingExports.NpSessionSignalingDestroyContext, id));
    }

    private int Call(Func<CpuContext, int> export, ulong first = 0, ulong second = 0)
    {
        _context[CpuRegister.Rdi] = first;
        _context[CpuRegister.Rsi] = second;
        return export(_context);
    }
}
