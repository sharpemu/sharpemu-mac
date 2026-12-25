// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;

namespace SharpEmu.Libs.Np;

public static partial class NpWebApi2Exports
{
    // Codes the library passes on from the HTTP libraries: there is no HTTP request behind a web request whose send
    // failed, and a header name that is not in the (empty) response.
    private const int Http2ErrorInvalidId = unchecked((int)0x817B1100);
    private const int HttpErrorParseHeaderNotFound = unchecked((int)0x80432025);

    private const int MaxApiGroupLength = 62;
    private const int MaxStringLength = 16 * 1024;
    private const int ContentParameterTypeOffset = 8;
    private const int MultipartPartSize = 24;
    private const int MultipartHeaderCountOffset = 8;

    private sealed class WebRequest(bool multipart)
    {
        public bool Multipart { get; } = multipart;

        public int PartCount { get; set; }

        public bool Sent { get; set; }

        public bool Aborted { get; set; }
    }

    // (int userContext, char* apiGroup, char* path, char* method, ContentParameter* {u64 length; char* type; ...},
    // s64* requestId)
    [SysAbiExport(
        Nid = "3EI-OSJ65Xc",
        ExportName = "sceNpWebApi2CreateRequest",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2CreateRequest(CpuContext ctx) =>
        CreateRequest(ctx, multipart: false, ctx[CpuRegister.R8], ctx[CpuRegister.R9]);

    // The same without the content parameter: every part has its own.
    [SysAbiExport(
        Nid = "+nz1Vq-NrDA",
        ExportName = "sceNpWebApi2CreateMultipartRequest",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2CreateMultipartRequest(CpuContext ctx) =>
        CreateRequest(ctx, multipart: true, contentAddress: 0, ctx[CpuRegister.R8]);

    private static int CreateRequest(CpuContext ctx, bool multipart, ulong contentAddress, ulong outAddress)
    {
        var userContextId = unchecked((int)ctx[CpuRegister.Rdi]);
        if (ctx[CpuRegister.Rsi] == 0 || ctx[CpuRegister.Rdx] == 0 || ctx[CpuRegister.Rcx] == 0)
        {
            return ctx.SetReturn(ErrorInvalidArgument);
        }

        if (contentAddress != 0)
        {
            if (!ctx.TryReadUInt64(contentAddress, out var contentLength) ||
                !ctx.TryReadUInt64(contentAddress + ContentParameterTypeOffset, out var contentType))
            {
                return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
            }

            if (contentLength != 0 && contentType == 0)
            {
                return ctx.SetReturn(ErrorInvalidContentParameter);
            }
        }

        if (!TryReadString(ctx, ctx[CpuRegister.Rsi], out var apiGroup) ||
            !TryReadString(ctx, ctx[CpuRegister.Rdx], out var path) ||
            !TryReadString(ctx, ctx[CpuRegister.Rcx], out var method))
        {
            return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        long requestId;
        lock (_gate)
        {
            var error = FindUserContext(userContextId, out _, out var user);
            if (error != 0)
            {
                return ctx.SetReturn(error);
            }

            if (apiGroup.Length > MaxApiGroupLength)
            {
                return ctx.SetReturn(ErrorParameterTooLong);
            }

            do
            {
                user.LastRequestIndex = user.LastRequestIndex == uint.MaxValue ? 1 : user.LastRequestIndex + 1;
                requestId = ((long)userContextId << 32) | user.LastRequestIndex;
            }
            while (user.Requests.ContainsKey(requestId));

            // The library ignores a null output. The id is written before the request exists, so a bad address
            // leaves nothing behind that the guest could not delete.
            if (outAddress != 0 && !ctx.TryWriteUInt64(outAddress, unchecked((ulong)requestId)))
            {
                return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
            }

            user.Requests[requestId] = new WebRequest(multipart);
        }

        if (_trace)
        {
            Console.Error.WriteLine(
                $"[LOADER][TRACE] npwebapi2.create-request id=0x{requestId:X} group='{apiGroup}' method='{method}' " +
                $"path_length={path.Length} multipart={multipart}");
        }

        return ctx.SetReturn(0);
    }

    // (s64 request, void* data, size_t size, ResponseInformation* or null). The response information is an output of
    // a response, so a send that fails before it leaves the console does not touch it.
    [SysAbiExport(
        Nid = "lQOCF84lvzw",
        ExportName = "sceNpWebApi2SendRequest",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2SendRequest(CpuContext ctx) => SendRequest(ctx, partIndex: 0);

    // (s64 request, int partIndex, void* data, size_t size, ResponseInformation* or null)
    [SysAbiExport(
        Nid = "NKCwS8+5Fx8",
        ExportName = "sceNpWebApi2SendMultipartRequest",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2SendMultipartRequest(CpuContext ctx)
    {
        var partIndex = unchecked((int)ctx[CpuRegister.Rsi]);
        return partIndex <= 0 || ctx[CpuRegister.Rdx] == 0 || ctx[CpuRegister.Rcx] == 0
            ? ctx.SetReturn(ErrorInvalidArgument)
            : SendRequest(ctx, partIndex);
    }

    private static int SendRequest(CpuContext ctx, int partIndex)
    {
        var requestId = unchecked((long)ctx[CpuRegister.Rdi]);
        int result;
        lock (_gate)
        {
            result = FindRequest(requestId, out _, out var request);
            if (result == 0)
            {
                result = SendResult(request, partIndex);
            }
        }

        Trace("send-request", requestId, unchecked((uint)result));
        return ctx.SetReturn(result);
    }

    private static int SendResult(WebRequest request, int partIndex)
    {
        // A multipart request is sent part by part, and the other kind has no parts.
        if (request.Multipart != (partIndex != 0))
        {
            return ErrorProhibitedFunctionCall;
        }

        if (partIndex > request.PartCount)
        {
            return ErrorMultipartPartNotFound;
        }

        request.Sent = true;
        return request.Aborted ? ErrorAborted : ErrorNotSignedIn;
    }

    // (s64 request, void* buffer, size_t size)
    [SysAbiExport(
        Nid = "OOY9+ObfKec",
        ExportName = "sceNpWebApi2ReadData",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2ReadData(CpuContext ctx) =>
        ctx[CpuRegister.Rsi] == 0 || ctx[CpuRegister.Rdx] == 0
            ? ctx.SetReturn(ErrorInvalidArgument)
            : WithRequest(ctx, static request => request.Aborted ? ErrorAborted : Http2ErrorInvalidId);

    // (s64 request, char* name, char* value, size_t size)
    [SysAbiExport(
        Nid = "hksbskNToEA",
        ExportName = "sceNpWebApi2GetHttpResponseHeaderValue",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2GetHttpResponseHeaderValue(CpuContext ctx) =>
        ctx[CpuRegister.Rsi] == 0 || ctx[CpuRegister.Rdx] == 0 || ctx[CpuRegister.Rcx] == 0
            ? ctx.SetReturn(ErrorInvalidArgument)
            : WithRequest(ctx, static _ => HttpErrorParseHeaderNotFound);

    // (s64 request, char* name, size_t* length)
    [SysAbiExport(
        Nid = "HwP3aM+c85c",
        ExportName = "sceNpWebApi2GetHttpResponseHeaderValueLength",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2GetHttpResponseHeaderValueLength(CpuContext ctx) =>
        ctx[CpuRegister.Rsi] == 0 || ctx[CpuRegister.Rdx] == 0
            ? ctx.SetReturn(ErrorInvalidArgument)
            : WithRequest(ctx, static _ => HttpErrorParseHeaderNotFound);

    // (s64 request, char* name, char* value)
    [SysAbiExport(
        Nid = "egOOvrnF6mI",
        ExportName = "sceNpWebApi2AddHttpRequestHeader",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2AddHttpRequestHeader(CpuContext ctx) =>
        ctx[CpuRegister.Rsi] == 0 || ctx[CpuRegister.Rdx] == 0
            ? ctx.SetReturn(ErrorInvalidArgument)
            : WithRequest(ctx, static request => request.Sent ? ErrorAfterSend : 0);

    // (s64 request, char* tag). The tag is one more request header.
    [SysAbiExport(
        Nid = "MgsTa76wlEk",
        ExportName = "sceNpWebApi2AddWebTraceTag",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2AddWebTraceTag(CpuContext ctx) =>
        ctx[CpuRegister.Rsi] == 0
            ? ctx.SetReturn(ErrorInvalidArgument)
            : WithRequest(ctx, static request => request.Sent ? ErrorAfterSend : 0);

    // (s64 request, MultipartPart* {HttpHeader* headers; u64 headerCount; u64 contentLength}, int* partIndex)
    [SysAbiExport(
        Nid = "Io7kh1LHDoM",
        ExportName = "sceNpWebApi2AddMultipartPart",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2AddMultipartPart(CpuContext ctx)
    {
        var partAddress = ctx[CpuRegister.Rsi];
        var indexAddress = ctx[CpuRegister.Rdx];
        if (partAddress == 0)
        {
            return ctx.SetReturn(ErrorInvalidArgument);
        }

        Span<byte> part = stackalloc byte[MultipartPartSize];
        if (!ctx.Memory.TryRead(partAddress, part))
        {
            return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        if (BinaryPrimitives.ReadUInt64LittleEndian(part) == 0 &&
            BinaryPrimitives.ReadUInt64LittleEndian(part[MultipartHeaderCountOffset..]) != 0)
        {
            return ctx.SetReturn(ErrorInvalidArgument);
        }

        return WithRequest(ctx, request =>
        {
            var error = CheckMultipartSetup(request);
            if (error != 0)
            {
                return error;
            }

            if (indexAddress != 0 && !ctx.TryWriteUInt32(indexAddress, unchecked((uint)(request.PartCount + 1))))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }

            request.PartCount++;
            return 0;
        });
    }

    // (s64 request, char* type, char* boundary)
    [SysAbiExport(
        Nid = "bltDCAskmfE",
        ExportName = "sceNpWebApi2SetMultipartContentType",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2SetMultipartContentType(CpuContext ctx) =>
        ctx[CpuRegister.Rsi] == 0 || ctx[CpuRegister.Rdx] == 0
            ? ctx.SetReturn(ErrorInvalidArgument)
            : WithRequest(ctx, CheckMultipartSetup);

    private static int CheckMultipartSetup(WebRequest request) =>
        !request.Multipart ? ErrorProhibitedFunctionCall : request.Sent ? ErrorAfterSend : 0;

    // (s64 request, u32 microseconds). A send fails at once, so there is no wait for a timeout to end.
    [SysAbiExport(
        Nid = "TjAutbrkr60",
        ExportName = "sceNpWebApi2SetRequestTimeout",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2SetRequestTimeout(CpuContext ctx) => WithRequest(ctx, static _ => 0);

    // (s64 request)
    [SysAbiExport(
        Nid = "zpiPsH7dbFQ",
        ExportName = "sceNpWebApi2AbortRequest",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2AbortRequest(CpuContext ctx) =>
        WithRequest(ctx, static request =>
        {
            request.Aborted = true;
            return 0;
        });

    // (s64 request)
    [SysAbiExport(
        Nid = "vvzWO-DvG1s",
        ExportName = "sceNpWebApi2DeleteRequest",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceNpWebApi2")]
    public static int NpWebApi2DeleteRequest(CpuContext ctx)
    {
        var requestId = unchecked((long)ctx[CpuRegister.Rdi]);
        lock (_gate)
        {
            var error = FindRequest(requestId, out var user, out _);
            if (error == 0)
            {
                user.Requests.Remove(requestId);
            }

            return ctx.SetReturn(error);
        }
    }

    // Runs an action on the request in rdi under the gate and returns its result, or the lookup error.
    private static int WithRequest(CpuContext ctx, Func<WebRequest, int> action)
    {
        lock (_gate)
        {
            var error = FindRequest(unchecked((long)ctx[CpuRegister.Rdi]), out _, out var request);
            return ctx.SetReturn(error != 0 ? error : action(request));
        }
    }

    private static bool TryReadString(CpuContext ctx, ulong address, out string value) =>
        KernelMemoryCompatExports.TryReadNullTerminatedUtf8(ctx, address, MaxStringLength, out value);
}
