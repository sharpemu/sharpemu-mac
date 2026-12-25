// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using SharpEmu.HLE;
using SharpEmu.Libs.Np;
using Xunit;

namespace SharpEmu.Libs.Tests.Np;

public sealed class NpWebApi2ExportsTests : IDisposable
{
    private const ulong MemoryBase = 0x1_0000_0000;
    private const ulong Group = MemoryBase + 0x100;
    private const ulong Path = MemoryBase + 0x180;
    private const ulong Method = MemoryBase + 0x200;
    private const ulong Content = MemoryBase + 0x240;
    private const ulong Output = MemoryBase + 0x300;
    private const ulong Buffer = MemoryBase + 0x400;
    private const ulong Unmapped = 0x9000_0000;

    private const int InvalidArgument = unchecked((int)0x80553402);
    private const int InvalidLibraryContextId = unchecked((int)0x80553403);
    private const int LibraryContextNotFound = unchecked((int)0x80553404);
    private const int UserContextNotFound = unchecked((int)0x80553405);
    private const int RequestNotFound = unchecked((int)0x80553406);
    private const int NotSignedIn = unchecked((int)0x80553407);
    private const int InvalidContentParameter = unchecked((int)0x80553408);
    private const int Aborted = unchecked((int)0x80553409);
    private const int FilterNotFound = unchecked((int)0x8055340B);
    private const int CallbackNotFound = unchecked((int)0x8055340C);
    private const int HandleNotFound = unchecked((int)0x8055340D);
    private const int ProhibitedFunctionCall = unchecked((int)0x80553414);
    private const int MultipartPartNotFound = unchecked((int)0x80553415);
    private const int ParameterTooLong = unchecked((int)0x80553416);
    private const int AfterSend = unchecked((int)0x8055341A);
    private const int PushContextNotFound = unchecked((int)0x8055341C);
    private const int MemoryFault = (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;

    private readonly FakeCpuMemory _memory = new(MemoryBase, 0x8000);
    private readonly CpuContext _context;

    public NpWebApi2ExportsTests()
    {
        NpWebApi2Exports.ResetRuntimeState();
        _context = new CpuContext(_memory, Generation.Gen5);
        _memory.WriteCString(Group, "sessionManager");
        _memory.WriteCString(Path, "/v1/playerSessions");
        _memory.WriteCString(Method, "GET");
    }

    public void Dispose() => NpWebApi2Exports.ResetRuntimeState();

    [Fact]
    public void ARequestIsCreatedPreparedRefusedAtTheSendAndDeleted()
    {
        var user = CreateUserContext(Initialize());
        var request = CreateRequest(user);
        Assert.Equal(user, (int)(request >> 32));
        Assert.NotEqual(request, CreateRequest(user));

        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2AddHttpRequestHeader, request, Group, Path));
        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2AddWebTraceTag, request, Group));
        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2SetRequestTimeout, request, 5_000_000));

        // The response information is not touched, because there is no response.
        Fill(Output, 0xCC, 32);
        Assert.Equal(NotSignedIn, Call(NpWebApi2Exports.NpWebApi2SendRequest, request, Buffer, 4, Output));
        Assert.All(Read(Output, 32), value => Assert.Equal(0xCC, value));
        Assert.Equal(NotSignedIn, Call(NpWebApi2Exports.NpWebApi2SendRequest, request));

        Assert.Equal(AfterSend, Call(NpWebApi2Exports.NpWebApi2AddHttpRequestHeader, request, Group, Path));
        Assert.True(Call(NpWebApi2Exports.NpWebApi2ReadData, request, Buffer, 16) < 0);
        Assert.True(Call(NpWebApi2Exports.NpWebApi2GetHttpResponseHeaderValueLength, request, Group, Output) < 0);
        Assert.True(Call(NpWebApi2Exports.NpWebApi2GetHttpResponseHeaderValue, request, Group, Buffer, 16) < 0);

        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2DeleteRequest, request));
        Assert.Equal(RequestNotFound, Call(NpWebApi2Exports.NpWebApi2DeleteRequest, request));
        Assert.Equal(RequestNotFound, Call(NpWebApi2Exports.NpWebApi2SendRequest, request));
    }

    [Fact]
    public void CreateRequestChecksItsArgumentsBeforeTheContext()
    {
        var user = CreateUserContext(Initialize());
        Assert.Equal(InvalidArgument, Create(user, 0, Path, Method, 0));
        Assert.Equal(InvalidArgument, Create(user, Group, 0, Method, 0));
        Assert.Equal(InvalidArgument, Create(user, Group, Path, 0, 0));

        // A body needs a type; an empty content parameter does not.
        WriteContent(length: 12, type: 0);
        Assert.Equal(InvalidContentParameter, Create(user, Group, Path, Method, Content));
        WriteContent(length: 0, type: 0);
        Assert.Equal(0, Create(user, Group, Path, Method, Content));
        WriteContent(length: 12, type: Method);
        Assert.Equal(0, Create(user, Group, Path, Method, Content));

        _memory.WriteCString(Buffer, new string('g', 62));
        Assert.Equal(0, Create(user, Buffer, Path, Method, 0));
        _memory.WriteCString(Buffer, new string('g', 63));
        Assert.Equal(ParameterTooLong, Create(user, Buffer, Path, Method, 0));

        Assert.Equal(MemoryFault, Create(user, Unmapped, Path, Method, 0));
        Assert.Equal(MemoryFault, Create(user, Group, Path, Method, 0, Unmapped));
        Assert.Equal(0, Create(user, Group, Path, Method, 0, output: 0));

        Assert.Equal(UserContextNotFound, Create(user + 1, Group, Path, Method, 0));
        Assert.Equal(LibraryContextNotFound, Create(user + 0x10000, Group, Path, Method, 0));
        Assert.Equal(LibraryContextNotFound, Create(0x3E9, Group, Path, Method, 0));
    }

    // Every call on a request, with the arguments that pass its own checks.
    public static TheoryData<string> RequestCalls() =>
    [
        "lQOCF84lvzw", // sceNpWebApi2SendRequest
        "OOY9+ObfKec", // sceNpWebApi2ReadData
        "hksbskNToEA", // sceNpWebApi2GetHttpResponseHeaderValue
        "HwP3aM+c85c", // sceNpWebApi2GetHttpResponseHeaderValueLength
        "egOOvrnF6mI", // sceNpWebApi2AddHttpRequestHeader
        "MgsTa76wlEk", // sceNpWebApi2AddWebTraceTag
        "Io7kh1LHDoM", // sceNpWebApi2AddMultipartPart
        "bltDCAskmfE", // sceNpWebApi2SetMultipartContentType
        "NKCwS8+5Fx8", // sceNpWebApi2SendMultipartRequest
        "TjAutbrkr60", // sceNpWebApi2SetRequestTimeout
        "zpiPsH7dbFQ", // sceNpWebApi2AbortRequest
        "vvzWO-DvG1s", // sceNpWebApi2DeleteRequest
    ];

    [Theory]
    [MemberData(nameof(RequestCalls))]
    public void CallsOnAWrongRequestSayWhichPartOfItsIdIsUnknown(string nid)
    {
        var manager = new ModuleManager();
        manager.RegisterExports(SharpEmu.Generated.SysAbiExportRegistry.CreateExports(Generation.Gen5));
        Assert.True(manager.TryGetExport(nid, out var export));

        var user = CreateUserContext(Initialize());
        var request = CreateRequest(user);
        int CallWith(long id) => Call(context => export.Function(context), id, Group, Buffer, 16);

        Assert.Equal(RequestNotFound, CallWith(request + 1));
        Assert.Equal(UserContextNotFound, CallWith(request + (1L << 32)));
        Assert.Equal(LibraryContextNotFound, CallWith(request + (1L << 48)));
        Assert.Equal(LibraryContextNotFound, CallWith(0));
        Assert.Equal(LibraryContextNotFound, CallWith(-1));
    }

    [Fact]
    public void AnAbortedRequestSaysSoWhenItIsSentOrRead()
    {
        var user = CreateUserContext(Initialize());
        var request = CreateRequest(user);
        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2AbortRequest, request));
        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2AbortRequest, request));
        Assert.Equal(Aborted, Call(NpWebApi2Exports.NpWebApi2SendRequest, request));
        Assert.Equal(Aborted, Call(NpWebApi2Exports.NpWebApi2ReadData, request, Buffer, 16));
        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2DeleteRequest, request));
    }

    [Fact]
    public void AMultipartRequestIsSentByItsParts()
    {
        var user = CreateUserContext(Initialize());
        Assert.Equal(
            InvalidArgument,
            Call(NpWebApi2Exports.NpWebApi2CreateMultipartRequest, user, Group, Path, 0, Output));
        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2CreateMultipartRequest, user, Group, Path, Method, Output));
        var request = ReadRequestId();
        Fill(Content, 0, 24);

        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2SetMultipartContentType, request, Group, Path));
        Assert.Equal(InvalidArgument, Call(NpWebApi2Exports.NpWebApi2SetMultipartContentType, request, Group));
        Assert.Equal(InvalidArgument, Call(NpWebApi2Exports.NpWebApi2AddMultipartPart, request, 0, Output));
        for (var part = 1; part <= 2; part++)
        {
            Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2AddMultipartPart, request, Content, Output));
            Assert.True(_context.TryReadUInt32(Output, out var index));
            Assert.Equal((uint)part, index);
        }

        // Headers that are counted but not there.
        Assert.True(_context.TryWriteUInt64(Content + 8, 1));
        Assert.Equal(InvalidArgument, Call(NpWebApi2Exports.NpWebApi2AddMultipartPart, request, Content, Output));

        Assert.Equal(ProhibitedFunctionCall, Call(NpWebApi2Exports.NpWebApi2SendRequest, request, Buffer, 4));
        Assert.Equal(InvalidArgument, Call(NpWebApi2Exports.NpWebApi2SendMultipartRequest, request, 0, Buffer, 4));
        Assert.Equal(
            MultipartPartNotFound,
            Call(NpWebApi2Exports.NpWebApi2SendMultipartRequest, request, 3, Buffer, 4));
        Assert.Equal(NotSignedIn, Call(NpWebApi2Exports.NpWebApi2SendMultipartRequest, request, 1, Buffer, 4));

        var plain = CreateRequest(user);
        Fill(Content, 0, 24);
        Assert.Equal(
            ProhibitedFunctionCall,
            Call(NpWebApi2Exports.NpWebApi2SendMultipartRequest, plain, 1, Buffer, 4));
        Assert.Equal(
            ProhibitedFunctionCall,
            Call(NpWebApi2Exports.NpWebApi2AddMultipartPart, plain, Content, Output));
    }

    [Fact]
    public void ContextsAreCreatedAndDeletedWithEverythingTheyOwn()
    {
        Assert.Equal(InvalidArgument, Call(NpWebApi2Exports.NpWebApi2Initialize, 0, 0x1000));
        Assert.Equal(InvalidArgument, Call(NpWebApi2Exports.NpWebApi2Initialize, 1, 0));
        var library = Initialize();
        var other = Initialize();
        Assert.NotEqual(library, other);

        Assert.Equal(
            InvalidLibraryContextId,
            Call(NpWebApi2Exports.NpWebApi2CreateUserContext, 0x8000, 0x1000_0000));
        Assert.Equal(
            LibraryContextNotFound,
            Call(NpWebApi2Exports.NpWebApi2CreateUserContext, 0x7FFF, 0x1000_0000));
        Assert.Equal(InvalidArgument, Call(NpWebApi2Exports.NpWebApi2CreateUserContext, library, uint.MaxValue));

        var user = CreateUserContext(library);
        Assert.Equal(library, user >> 16);
        var request = CreateRequest(user);
        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2DeleteUserContext, user));
        Assert.Equal(UserContextNotFound, Call(NpWebApi2Exports.NpWebApi2DeleteUserContext, user));
        Assert.Equal(UserContextNotFound, Call(NpWebApi2Exports.NpWebApi2DeleteRequest, request));

        // The id of a deleted context does not come back for the next one.
        var next = CreateUserContext(library);
        Assert.NotEqual(user, next);
        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2Terminate, library));
        Assert.Equal(LibraryContextNotFound, Call(NpWebApi2Exports.NpWebApi2Terminate, library));
        Assert.Equal(LibraryContextNotFound, Call(NpWebApi2Exports.NpWebApi2DeleteUserContext, next));

        // The other library context goes on.
        Assert.True(CreateUserContext(other) > 0);
    }

    [Fact]
    public void MemoryPoolStatsReportTheContextPool()
    {
        var library = Initialize(poolSize: 0x28000);
        Fill(Output, 0xCC, 32);
        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2GetMemoryPoolStats, library, Output));
        Assert.True(_context.TryReadUInt64(Output, out var poolSize));
        Assert.Equal(0x28000UL, poolSize);
        Assert.All(Read(Output + 8, 24), value => Assert.Equal(0, value));
        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2GetMemoryPoolStats, library));
        Assert.Equal(
            LibraryContextNotFound,
            Call(NpWebApi2Exports.NpWebApi2GetMemoryPoolStats, library + 1, Output));
    }

    [Fact]
    public void PushEventHandlesAndFiltersLiveInTheLibraryContext()
    {
        var library = Initialize();
        var handle = Call(NpWebApi2Exports.NpWebApi2PushEventCreateHandle, library);
        Assert.True(handle > 0);
        Assert.Equal(LibraryContextNotFound, Call(NpWebApi2Exports.NpWebApi2PushEventCreateHandle, library + 1));
        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2PushEventSetHandleTimeout, library, (ulong)handle, 1));
        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2PushEventAbortHandle, library, (ulong)handle));

        var filter = CreateFilter(library, handle);
        Assert.True(filter > 0);
        Assert.Equal(HandleNotFound, CreateFilter(library, handle + 1));
        Assert.Equal(LibraryContextNotFound, CreateFilter(library + 1, handle));
        Assert.Equal(
            InvalidArgument,
            Call(NpWebApi2Exports.NpWebApi2PushEventCreateFilter, library, (ulong)handle, Group, 0, 0, 1));
        Assert.Equal(
            InvalidArgument,
            Call(NpWebApi2Exports.NpWebApi2PushEventCreateFilter, library, (ulong)handle, Group, 0, Content, 0));
        Assert.Equal(
            InvalidArgument,
            Call(
                NpWebApi2Exports.NpWebApi2PushEventCreateFilter,
                library,
                (ulong)handle,
                Group,
                uint.MaxValue,
                Content,
                1));

        // A title deletes the handle once its filters exist, so they do not go with it.
        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2PushEventDeleteHandle, library, (ulong)handle));
        Assert.Equal(HandleNotFound, Call(NpWebApi2Exports.NpWebApi2PushEventDeleteHandle, library, (ulong)handle));
        Assert.Equal(HandleNotFound, Call(NpWebApi2Exports.NpWebApi2PushEventAbortHandle, library, (ulong)handle));
        Assert.Equal(
            HandleNotFound,
            Call(NpWebApi2Exports.NpWebApi2PushEventSetHandleTimeout, library, (ulong)handle, 1));
        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2PushEventDeleteFilter, library, (ulong)filter));
        Assert.Equal(FilterNotFound, Call(NpWebApi2Exports.NpWebApi2PushEventDeleteFilter, library, (ulong)filter));
    }

    [Fact]
    public void PushEventCallbacksAreRegisteredForAFilterAndUnregisteredOnce()
    {
        var library = Initialize();
        var user = CreateUserContext(library);
        var filter = (ulong)CreateFilter(library, Call(NpWebApi2Exports.NpWebApi2PushEventCreateHandle, library));
        (Func<CpuContext, int> Register, Func<CpuContext, int> Unregister)[] kinds =
        [
            (NpWebApi2Exports.NpWebApi2PushEventRegisterCallback,
                NpWebApi2Exports.NpWebApi2PushEventUnregisterCallback),
            (NpWebApi2Exports.NpWebApi2PushEventRegisterPushContextCallback,
                NpWebApi2Exports.NpWebApi2PushEventUnregisterPushContextCallback),
        ];
        foreach (var (register, unregister) in kinds)
        {
            var callback = Call(register, user, filter, 0x8000_1000, 0x1234);
            Assert.True(callback > 0);
            Assert.Equal(InvalidArgument, Call(register, user, filter, 0));
            Assert.Equal(FilterNotFound, Call(register, user, filter + 1, 0x8000_1000));
            Assert.Equal(UserContextNotFound, Call(register, user + 1, filter, 0x8000_1000));

            // The other kind of callback does not know this id.
            foreach (var (_, otherUnregister) in kinds.Where(kind => kind.Unregister != unregister))
            {
                Assert.Equal(CallbackNotFound, Call(otherUnregister, user, (ulong)callback));
            }

            Assert.Equal(0, Call(unregister, user, (ulong)callback));
            Assert.Equal(CallbackNotFound, Call(unregister, user, (ulong)callback));
            Assert.Equal(UserContextNotFound, Call(unregister, user + 1, (ulong)callback));
        }
    }

    [Fact]
    public void APushContextHasAUuidThatStartsAndDeletesIt()
    {
        var user = CreateUserContext(Initialize());
        Fill(Output, 0xCC, 40);
        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2PushEventCreatePushContext, user, Output));
        var id = Read(Output, 40);
        Assert.True(Guid.TryParseExact(Encoding.ASCII.GetString(id, 0, 36), "D", out _));
        Assert.Equal(new byte[] { 0, 0xCC, 0xCC, 0xCC }, id[36..]);

        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2PushEventStartPushContextCallback, user, Output));
        Assert.Equal(
            UserContextNotFound,
            Call(NpWebApi2Exports.NpWebApi2PushEventStartPushContextCallback, user + 1, Output));
        Assert.Equal(0, Call(NpWebApi2Exports.NpWebApi2PushEventDeletePushContext, user, Output));
        Assert.Equal(PushContextNotFound, Call(NpWebApi2Exports.NpWebApi2PushEventDeletePushContext, user, Output));
        Assert.Equal(
            PushContextNotFound,
            Call(NpWebApi2Exports.NpWebApi2PushEventStartPushContextCallback, user, Output));

        Assert.Equal(InvalidArgument, Call(NpWebApi2Exports.NpWebApi2PushEventCreatePushContext, user));
        Assert.Equal(InvalidArgument, Call(NpWebApi2Exports.NpWebApi2PushEventStartPushContextCallback, user));
        Assert.Equal(InvalidArgument, Call(NpWebApi2Exports.NpWebApi2PushEventDeletePushContext, user));
        Assert.Equal(MemoryFault, Call(NpWebApi2Exports.NpWebApi2PushEventCreatePushContext, user, Unmapped));
    }

    private int Initialize(ulong poolSize = 0x1000)
    {
        var library = Call(NpWebApi2Exports.NpWebApi2Initialize, 1, poolSize);
        Assert.True(library > 0);
        return library;
    }

    private int CreateUserContext(int library)
    {
        var user = Call(NpWebApi2Exports.NpWebApi2CreateUserContext, library, 0x1000_0000);
        Assert.True(user > 0);
        return user;
    }

    private long CreateRequest(int user)
    {
        Assert.Equal(0, Create(user, Group, Path, Method, 0));
        return ReadRequestId();
    }

    private int Create(int user, ulong group, ulong path, ulong method, ulong content, ulong output = Output) =>
        Call(NpWebApi2Exports.NpWebApi2CreateRequest, user, group, path, method, content, output);

    private int CreateFilter(int library, int handle) =>
        Call(NpWebApi2Exports.NpWebApi2PushEventCreateFilter, library, (ulong)handle, Group, 0, Content, 1);

    private long ReadRequestId()
    {
        Assert.True(_context.TryReadUInt64(Output, out var id));
        return unchecked((long)id);
    }

    private void WriteContent(ulong length, ulong type)
    {
        Assert.True(_context.TryWriteUInt64(Content, length));
        Assert.True(_context.TryWriteUInt64(Content + 8, type));
    }

    private void Fill(ulong address, byte value, int count) =>
        Assert.True(_memory.TryWrite(address, Enumerable.Repeat(value, count).ToArray()));

    private byte[] Read(ulong address, int count)
    {
        var bytes = new byte[count];
        Assert.True(_memory.TryRead(address, bytes));
        return bytes;
    }

    private int Call(
        Func<CpuContext, int> export,
        long first,
        ulong second = 0,
        ulong third = 0,
        ulong fourth = 0,
        ulong fifth = 0,
        ulong sixth = 0)
    {
        _context[CpuRegister.Rdi] = unchecked((ulong)first);
        _context[CpuRegister.Rsi] = second;
        _context[CpuRegister.Rdx] = third;
        _context[CpuRegister.Rcx] = fourth;
        _context[CpuRegister.R8] = fifth;
        _context[CpuRegister.R9] = sixth;
        var result = export(_context);
        Assert.Equal(result, unchecked((int)_context[CpuRegister.Rax]));
        return result;
    }
}
