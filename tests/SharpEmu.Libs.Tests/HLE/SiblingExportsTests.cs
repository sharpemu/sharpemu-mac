// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Security.Cryptography;
using System.Text;
using SharpEmu.HLE;
using Xunit;

namespace SharpEmu.Libs.Tests.HLE;

/// <summary>
/// Functions a title calls together with one the emulator already had. A missing one answers with NOT_FOUND, which a
/// caller that expects a bool reads as "yes" and a caller that closes something reads as a failure.
/// </summary>
public sealed class SiblingExportsTests
{
    private const ulong MemoryBase = 0x1_0000_0000;

    private static readonly ModuleManager Manager = CreateManager();

    private static ModuleManager CreateManager()
    {
        var manager = new ModuleManager();
        manager.RegisterExports(SharpEmu.Generated.SysAbiExportRegistry.CreateExports(Generation.Gen5));
        return manager;
    }

    [Theory]
    // The halves that end what a sibling started, and the profiler and capture queries nothing is attached to.
    [InlineData("sceSigninDialogClose", 0)]
    [InlineData("sceSystemGestureClose", 0)]
    [InlineData("sceSystemGestureFinalizePrimitiveTouchRecognizer", 0)]
    [InlineData("sceUltFinalize", 0)]
    [InlineData("sceSystemServiceReenableMediaPlay", 0)]
    [InlineData("sceRazorCpuNamedSync", 0)]
    [InlineData("sceRazorCpuIsCapturing", 0)]
    [InlineData("sceRazorCpuFlushOccurred", 0)]
    [InlineData("sceRazorCpuPlotValue", 0)]
    [InlineData("sceRazorCpuWriteBookmark", 0)]
    [InlineData("sceRazorCpuJobManagerSequence", 0)]
    [InlineData("sceRazorCpuJobManagerJob", 0)]
    [InlineData("sceRazorCpuJobManagerDispatch", 0)]
    [InlineData("sceRazorCpuWorkloadSubmit", 0)]
    [InlineData("sceRazorCpuWorkloadRunBegin", 0)]
    [InlineData("sceRazorCpuWorkloadRunEnd", 0)]
    [InlineData("sceAgcDriverIsCaptureInProgress", 0)]
    [InlineData("sceAgcDriverIsTraceInProgress", 0)]
    [InlineData("sceAgcDriverIsSubmitValidationEnabled", 0)]
    // Questions that need a signed-in user or an intent from the system.
    [InlineData("sceNpGetUserIdByOnlineId", 0x80550006)]
    [InlineData("sceNpNotifyPremiumFeature", 0x80550006)]
    [InlineData("sceNpGameIntentReceiveIntent", 0x80553806)]
    [InlineData("sceNpGameIntentGetPropertyValueString", 0x80553807)]
    public void AnswersLikeAConsoleWithNothingAttachedAndNoUserSignedIn(string name, uint expected)
    {
        var memory = new FakeCpuMemory(MemoryBase, 0x100);
        var before = Enumerable.Repeat((byte)0xCC, 0x100).ToArray();
        Assert.True(memory.TryWrite(MemoryBase, before));
        var context = new CpuContext(memory, Generation.Gen5);
        foreach (var register in (CpuRegister[])
            [CpuRegister.Rdi, CpuRegister.Rsi, CpuRegister.Rdx, CpuRegister.Rcx, CpuRegister.R8, CpuRegister.R9])
        {
            context[register] = MemoryBase;
        }

        context[CpuRegister.Rax] = ulong.MaxValue;
        Assert.Equal(unchecked((int)expected), Find(name).Function(context));
        Assert.Equal(expected, unchecked((uint)context[CpuRegister.Rax]));

        // None of them has an output to fill, so a title's buffer stays as it was.
        var after = new byte[before.Length];
        Assert.True(memory.TryRead(MemoryBase, after));
        Assert.Equal(before, after);
    }

    [Theory]
    [InlineData("sceNpGetUserIdByOnlineId", 0x80550003)]
    [InlineData("sceNpNotifyPremiumFeature", 0x80550003)]
    [InlineData("sceNpGameIntentReceiveIntent", 0x80553804)]
    [InlineData("sceNpGameIntentGetPropertyValueString", 0x80553804)]
    public void RefusesNullPointers(string name, uint expected)
    {
        var context = new CpuContext(new FakeCpuMemory(MemoryBase, 0x100), Generation.Gen5);
        Assert.Equal(unchecked((int)expected), Find(name).Function(context));
    }

    // The registry is keyed by the id, so a function under a wrong one is not found.
    [Theory]
    [InlineData("sceNpWebApi2CreateRequest")]
    [InlineData("sceNpWebApi2CreateMultipartRequest")]
    [InlineData("sceNpWebApi2SendRequest")]
    [InlineData("sceNpWebApi2SendMultipartRequest")]
    [InlineData("sceNpWebApi2ReadData")]
    [InlineData("sceNpWebApi2GetHttpResponseHeaderValue")]
    [InlineData("sceNpWebApi2GetHttpResponseHeaderValueLength")]
    [InlineData("sceNpWebApi2AddHttpRequestHeader")]
    [InlineData("sceNpWebApi2AddWebTraceTag")]
    [InlineData("sceNpWebApi2AddMultipartPart")]
    [InlineData("sceNpWebApi2SetMultipartContentType")]
    [InlineData("sceNpWebApi2SetRequestTimeout")]
    [InlineData("sceNpWebApi2AbortRequest")]
    [InlineData("sceNpWebApi2DeleteRequest")]
    [InlineData("sceNpWebApi2GetMemoryPoolStats")]
    [InlineData("sceNpWebApi2PushEventCreatePushContext")]
    [InlineData("sceNpWebApi2PushEventStartPushContextCallback")]
    [InlineData("sceNpWebApi2PushEventRegisterPushContextCallback")]
    [InlineData("sceNpWebApi2PushEventUnregisterPushContextCallback")]
    [InlineData("sceNpWebApi2PushEventRegisterCallback")]
    [InlineData("sceNpWebApi2PushEventUnregisterCallback")]
    [InlineData("sceNpWebApi2PushEventDeleteFilter")]
    [InlineData("sceNpWebApi2PushEventDeleteHandle")]
    [InlineData("sceNpWebApi2PushEventAbortHandle")]
    [InlineData("sceNpWebApi2PushEventSetHandleTimeout")]
    [InlineData("sceTextToSpeech2Close")]
    [InlineData("sceTextToSpeech2Speak")]
    [InlineData("sceTextToSpeech2GetSystemStatus")]
    [InlineData("sceNpSessionSignalingTerminate")]
    [InlineData("sceNpSessionSignalingActivateSession")]
    [InlineData("sceNpSessionSignalingActivateUser")]
    [InlineData("sceNpSessionSignalingDeactivate")]
    [InlineData("sceNpSessionSignalingGetConnectionInfo")]
    [InlineData("sceNpSessionSignalingGetConnectionStatus")]
    [InlineData("sceNpSessionSignalingGetLocalNetInfo")]
    [InlineData("sceHttpGetMemoryPoolStats")]
    [InlineData("sceKernelFchmod")]
    public void IsRegisteredUnderTheHashOfItsName(string name) => Assert.Equal(name, Find(name).Name);

    private static ExportedFunction Find(string name)
    {
        Assert.True(Manager.TryGetExport(ComputeNid(name), out var export), name);
        return export;
    }

    // Worked out here instead of taken from the attribute, so this does not repeat a mistake in it.
    private static string ComputeNid(string name)
    {
        var salt = Convert.FromHexString("518D64A635DED8C1E6B039B1C3E55230");
        var hash = SHA1.HashData([.. Encoding.ASCII.GetBytes(name), .. salt]).AsSpan(0, 8);
        hash.Reverse();
        return Convert.ToBase64String(hash).TrimEnd('=').Replace('/', '-');
    }
}
