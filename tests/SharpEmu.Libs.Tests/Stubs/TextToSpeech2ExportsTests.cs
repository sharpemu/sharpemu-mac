// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Stubs;
using Xunit;

namespace SharpEmu.Libs.Tests.Stubs;

[Collection("TextToSpeech2State")]
public sealed class TextToSpeech2ExportsTests : IDisposable
{
    private const ulong MemoryBase = 0x1_0000_0000;
    private const ulong Parameter = MemoryBase + 0x100;
    private const ulong Status = MemoryBase + 0x200;
    private const uint Untouched = 0xCCCC_CCCC;
    private const int InvalidArgument = unchecked((int)0x81A10001);
    private const int AlreadyInitialized = unchecked((int)0x81A10002);
    private const int NotInitialized = unchecked((int)0x81A10004);
    private const int NotOpened = unchecked((int)0x81A10006);

    private readonly CpuContext _context = new(new FakeCpuMemory(MemoryBase, 0x1000), Generation.Gen5);

    public TextToSpeech2ExportsTests()
    {
        TextToSpeech2Exports.ResetRuntimeState();
        Assert.True(_context.TryWriteUInt32(Status, Untouched));
    }

    public void Dispose() => TextToSpeech2Exports.ResetRuntimeState();

    // The order a title uses to change the voice: close the session, whether or not there is one, and open a new one.
    [Fact]
    public void TheSessionIsRefusedAndEveryCallThatNeedsOneSaysSo()
    {
        Assert.Equal(0, Call(TextToSpeech2Exports.TextToSpeech2Initialize, Parameter));
        Assert.Equal(AlreadyInitialized, Call(TextToSpeech2Exports.TextToSpeech2Initialize, Parameter));

        Assert.Equal(NotOpened, Call(TextToSpeech2Exports.TextToSpeech2Close));
        Assert.Equal(
            (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_IMPLEMENTED,
            Call(TextToSpeech2Exports.TextToSpeech2Open, Parameter));
        Assert.Equal(NotOpened, Call(TextToSpeech2Exports.TextToSpeech2Speak, Parameter));
        Assert.Equal(NotOpened, Call(TextToSpeech2Exports.TextToSpeech2Cancel));
        Assert.Equal(NotOpened, Call(TextToSpeech2Exports.TextToSpeech2GetSpeechStatus, Status));
        Assert.Equal(NotOpened, Call(TextToSpeech2Exports.TextToSpeech2Close));
        Assert.Equal(Untouched, ReadStatus());

        Assert.Equal(0, Call(TextToSpeech2Exports.TextToSpeech2Terminate));
        Assert.Equal(NotInitialized, Call(TextToSpeech2Exports.TextToSpeech2Terminate));
    }

    [Fact]
    public void TheSystemSettingIsOff()
    {
        Assert.Equal(NotInitialized, Call(TextToSpeech2Exports.TextToSpeech2GetSystemStatus, Status));
        Assert.Equal(Untouched, ReadStatus());
        Assert.Equal(0, Call(TextToSpeech2Exports.TextToSpeech2Initialize, Parameter));
        Assert.Equal(0, Call(TextToSpeech2Exports.TextToSpeech2GetSystemStatus, Status));
        Assert.Equal(0U, ReadStatus());
    }

    [Fact]
    public void NullPointersAndCallsBeforeInitializeAreRefused()
    {
        Func<CpuContext, int>[] pointerCalls =
        [
            TextToSpeech2Exports.TextToSpeech2Initialize,
            TextToSpeech2Exports.TextToSpeech2Open,
            TextToSpeech2Exports.TextToSpeech2Speak,
            TextToSpeech2Exports.TextToSpeech2GetSpeechStatus,
            TextToSpeech2Exports.TextToSpeech2GetSystemStatus,
        ];
        Assert.All(pointerCalls, export => Assert.Equal(InvalidArgument, Call(export)));

        // All but Initialize itself.
        Assert.All(pointerCalls[1..], export => Assert.Equal(NotInitialized, Call(export, Parameter)));
        Assert.Equal(NotInitialized, Call(TextToSpeech2Exports.TextToSpeech2Close));
        Assert.Equal(NotInitialized, Call(TextToSpeech2Exports.TextToSpeech2Cancel));
    }

    private uint ReadStatus()
    {
        Assert.True(_context.TryReadUInt32(Status, out var status));
        return status;
    }

    private int Call(Func<CpuContext, int> export, ulong first = 0)
    {
        _context[CpuRegister.Rdi] = first;
        return export(_context);
    }
}
