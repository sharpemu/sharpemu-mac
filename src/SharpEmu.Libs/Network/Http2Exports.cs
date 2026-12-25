// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Text;
using SharpEmu.HLE;

namespace SharpEmu.Libs.Network;

public static class Http2Exports
{
    // BEFORE_SEND and ABORTED are inferred: the other codes here have the low bits of the
    // libSceHttp code with the same name (0x80431065 and 0x80431080 there). Not seen on a console.
    private const int Http2ErrorBeforeSend = unchecked((int)0x817B1065);
    private const int Http2ErrorInvalidVersion = unchecked((int)0x817B106A);
    private const int Http2ErrorAborted = unchecked((int)0x817B1080);
    private const int Http2ErrorInvalidId = unchecked((int)0x817B1100);
    private const int Http2ErrorInvalidValue = unchecked((int)0x817B11FE);
    private const int Http2ErrorNullPointer = unchecked((int)0x817B1225);
    private const int Http2ErrorProhibited = unchecked((int)0x817B5224);

    private static readonly ConcurrentDictionary<int, Http2Context> Contexts = new();
    private static readonly ConcurrentDictionary<int, Http2Template> Templates = new();
    private static readonly ConcurrentDictionary<int, Http2Request> Requests = new();
    private static readonly ConcurrentDictionary<int, Http2CookieBox> CookieBoxes = new();
    private static int _nextContextId;
    private static int _nextTemplateId = 0x1000;
    private static int _nextRequestId = 0x2000;
    private static int _nextCookieBoxId = 0x3000;

    private sealed record Http2Context(int NetId, int SslId, ulong PoolSize, int MaxRequests);

    private sealed record Http2CookieBox;

    private sealed record Http2Options(
        uint MinimumSslVersion,
        uint SslOptions,
        ulong RedirectCallback,
        ulong RedirectUserArgument,
        bool AutoRedirect,
        int CookieBoxId,
        uint ConnectTimeoutMicroseconds,
        uint ReceiveTimeoutMicroseconds,
        uint SendTimeoutMicroseconds,
        uint ResolveTimeoutMicroseconds,
        bool AuthEnabled,
        ulong SslCallback,
        ulong SslUserArgument)
    {
        public static readonly Http2Options Default = new(0, 0, 0, 0, true, 0, 0, 0, 0, 0, false, 0, 0);

        public int ResolveRetryCount { get; init; }
    }

    private sealed record Http2Header(string Name, string Value, uint Mode);

    private sealed record Http2Template(
        int ContextId,
        string UserAgent,
        int HttpVersion,
        bool AutoProxyConfig,
        Http2Options Options);

    private sealed record Http2Request(
        int TemplateId,
        string Method,
        string Url,
        ulong ContentLength,
        Http2Options Options,
        Http2Header[] Headers,
        bool Aborted = false);

    internal readonly record struct Http2OptionsSnapshot(
        uint MinimumSslVersion,
        uint SslOptions,
        ulong RedirectCallback,
        ulong RedirectUserArgument,
        bool AutoRedirect,
        int CookieBoxId,
        uint ConnectTimeoutMicroseconds,
        uint ReceiveTimeoutMicroseconds,
        uint SendTimeoutMicroseconds,
        uint ResolveTimeoutMicroseconds,
        bool AuthEnabled,
        ulong SslCallback,
        ulong SslUserArgument);

    internal readonly record struct Http2HeaderSnapshot(string Name, string Value, uint Mode);

    public static void ResetRuntimeState()
    {
        Contexts.Clear();
        Templates.Clear();
        Requests.Clear();
        CookieBoxes.Clear();
        _nextContextId = 0;
        _nextTemplateId = 0x1000;
        _nextRequestId = 0x2000;
        _nextCookieBoxId = 0x3000;
    }

    [SysAbiExport(
        Nid = "3JCe3lCbQ8A",
        ExportName = "sceHttp2Init",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2Init(CpuContext ctx)
    {
        var netId = unchecked((int)ctx[CpuRegister.Rdi]);
        var sslId = unchecked((int)ctx[CpuRegister.Rsi]);
        var poolSize = ctx[CpuRegister.Rdx];
        var maxRequests = unchecked((int)ctx[CpuRegister.Rcx]);

        if (poolSize == 0 || maxRequests <= 0)
        {
            return ctx.SetReturn(Http2ErrorInvalidValue);
        }

        var id = Interlocked.Increment(ref _nextContextId);
        Contexts[id] = new Http2Context(netId, sslId, poolSize, maxRequests);

        TraceHttp2("init", id, unchecked((ulong)netId), unchecked((ulong)sslId), poolSize, unchecked((ulong)maxRequests));
        ctx[CpuRegister.Rax] = unchecked((ulong)id);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "YiBUtz-pGkc",
        ExportName = "sceHttp2Term",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2Term(CpuContext ctx)
    {
        var id = unchecked((int)ctx[CpuRegister.Rdi]);
        if (!Contexts.TryRemove(id, out _))
        {
            return ctx.SetReturn(Http2ErrorInvalidId);
        }

        foreach (var template in Templates)
        {
            if (template.Value.ContextId != id || !Templates.TryRemove(template.Key, out _))
            {
                continue;
            }

            RemoveTemplateRequests(template.Key);
        }

        TraceHttp2("term", id, 0, 0, 0, 0);
        return ctx.SetReturn(0);
    }

    [SysAbiExport(
        Nid = "otUQuZa-mv0",
        ExportName = "sceHttp2GetMemoryPoolStats",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2GetMemoryPoolStats(CpuContext ctx)
    {
        var id = unchecked((int)ctx[CpuRegister.Rdi]);
        var statsAddress = ctx[CpuRegister.Rsi];
        if (!Contexts.TryGetValue(id, out var context))
        {
            return ctx.SetReturn(Http2ErrorInvalidId);
        }

        if (statsAddress == 0)
        {
            return ctx.SetReturn(Http2ErrorNullPointer);
        }

        return MemoryPoolStats.TryWrite(ctx, statsAddress, context.PoolSize)
            ? ctx.SetReturn(0)
            : ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
    }

    [SysAbiExport(
        ExportName = "sceHttp2CreateTemplate",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2CreateTemplate(CpuContext ctx)
    {
        var contextId = unchecked((int)ctx[CpuRegister.Rdi]);
        if (!Contexts.ContainsKey(contextId))
        {
            return ctx.SetReturn(Http2ErrorInvalidId);
        }

        if (!TryReadUtf8Z(ctx, ctx[CpuRegister.Rsi], 4096, out var userAgent) || string.IsNullOrEmpty(userAgent))
        {
            return ctx.SetReturn(Http2ErrorInvalidValue);
        }

        var httpVersion = unchecked((int)ctx[CpuRegister.Rdx]);
        if (httpVersion is < 1 or > 3)
        {
            return ctx.SetReturn(Http2ErrorInvalidVersion);
        }

        var autoProxyConfig = unchecked((int)ctx[CpuRegister.Rcx]);
        if (autoProxyConfig is not 0 and not 1)
        {
            return ctx.SetReturn(Http2ErrorInvalidValue);
        }

        var id = Interlocked.Increment(ref _nextTemplateId);
        Templates[id] = new Http2Template(
            contextId,
            userAgent,
            httpVersion,
            autoProxyConfig != 0,
            Http2Options.Default);
        TraceHttp2("create_template", id, unchecked((ulong)contextId), ctx[CpuRegister.Rsi], unchecked((ulong)httpVersion), unchecked((ulong)autoProxyConfig));
        return ctx.SetReturn(id);
    }

    [SysAbiExport(
        ExportName = "sceHttp2DeleteTemplate",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2DeleteTemplate(CpuContext ctx)
    {
        var templateId = unchecked((int)ctx[CpuRegister.Rdi]);
        if (!Templates.TryRemove(templateId, out _))
        {
            return ctx.SetReturn(Http2ErrorInvalidId);
        }

        RemoveTemplateRequests(templateId);
        return ctx.SetReturn(0);
    }

    [SysAbiExport(
        Nid = "09tk+kIA1Ns",
        ExportName = "sceHttp2SetMinSslVersion",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2SetMinSslVersion(CpuContext ctx)
    {
        var id = unchecked((int)ctx[CpuRegister.Rdi]);
        var minimumSslVersion = unchecked((uint)ctx[CpuRegister.Rsi]);

        return TryUpdateOptions(id, options => options with { MinimumSslVersion = minimumSslVersion })
            ? TraceAndReturn(ctx, "set_min_ssl_version", id, minimumSslVersion, 0, 0, 0)
            : ctx.SetReturn(Http2ErrorInvalidId);
    }

    [SysAbiExport(
        Nid = "B37SruheQ5Y",
        ExportName = "sceHttp2SslDisableOption",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2SslDisableOption(CpuContext ctx)
    {
        var id = unchecked((int)ctx[CpuRegister.Rdi]);
        var flags = unchecked((uint)ctx[CpuRegister.Rsi]);
        return TryUpdateOptions(id, options => options with { SslOptions = options.SslOptions & ~flags })
            ? TraceAndReturn(ctx, "ssl_disable_option", id, flags, 0, 0, 0)
            : ctx.SetReturn(Http2ErrorInvalidId);
    }

    [SysAbiExport(
        Nid = "EWcwMpbr5F8",
        ExportName = "sceHttp2SslEnableOption",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2SslEnableOption(CpuContext ctx)
    {
        var id = unchecked((int)ctx[CpuRegister.Rdi]);
        var flags = unchecked((uint)ctx[CpuRegister.Rsi]);
        return TryUpdateOptions(id, options => options with { SslOptions = options.SslOptions | flags })
            ? TraceAndReturn(ctx, "ssl_enable_option", id, flags, 0, 0, 0)
            : ctx.SetReturn(Http2ErrorInvalidId);
    }

    [SysAbiExport(
        Nid = "BJgi0CH7al4",
        ExportName = "sceHttp2SetRedirectCallback",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2SetRedirectCallback(CpuContext ctx)
    {
        var id = unchecked((int)ctx[CpuRegister.Rdi]);
        var callback = ctx[CpuRegister.Rsi];
        var userArgument = ctx[CpuRegister.Rdx];
        return TryUpdateOptions(
                id,
                options => options with
                {
                    RedirectCallback = callback,
                    RedirectUserArgument = userArgument,
                })
            ? TraceAndReturn(ctx, "set_redirect_callback", id, callback, userArgument, 0, 0)
            : ctx.SetReturn(Http2ErrorInvalidId);
    }

    [SysAbiExport(
        Nid = "b9AvoIaOuHI",
        ExportName = "sceHttp2SetAutoRedirect",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2SetAutoRedirect(CpuContext ctx)
    {
        var id = unchecked((int)ctx[CpuRegister.Rdi]);
        var enabled = unchecked((int)ctx[CpuRegister.Rsi]) != 0;
        return TryUpdateOptions(id, options => options with { AutoRedirect = enabled })
            ? TraceAndReturn(ctx, "set_auto_redirect", id, enabled ? 1UL : 0UL, 0, 0, 0)
            : ctx.SetReturn(Http2ErrorInvalidId);
    }

    [SysAbiExport(
        Nid = "N4UfjvWJsMw",
        ExportName = "sceHttp2CreateCookieBox",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2CreateCookieBox(CpuContext ctx)
    {
        var id = Interlocked.Increment(ref _nextCookieBoxId);
        CookieBoxes[id] = new Http2CookieBox();
        TraceHttp2("create_cookie_box", id, 0, 0, 0, 0);
        return ctx.SetReturn(id);
    }

    [SysAbiExport(
        Nid = "jrVHsKCXA0g",
        ExportName = "sceHttp2SetCookieBox",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2SetCookieBox(CpuContext ctx)
    {
        var id = unchecked((int)ctx[CpuRegister.Rdi]);
        var cookieBoxId = unchecked((int)ctx[CpuRegister.Rsi]);
        if (cookieBoxId != 0 && !CookieBoxes.ContainsKey(cookieBoxId))
        {
            return ctx.SetReturn(Http2ErrorInvalidId);
        }

        return TryUpdateOptions(id, options => options with { CookieBoxId = cookieBoxId })
            ? TraceAndReturn(ctx, "set_cookie_box", id, unchecked((ulong)cookieBoxId), 0, 0, 0)
            : ctx.SetReturn(Http2ErrorInvalidId);
    }

    [SysAbiExport(
        Nid = "-HIO4VT87v8",
        ExportName = "sceHttp2SetConnectTimeOut",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2SetConnectTimeOut(CpuContext ctx) =>
        SetTimeout(ctx, static (options, value) => options with { ConnectTimeoutMicroseconds = value }, "connect");

    [SysAbiExport(
        Nid = "izvHhqgDt44",
        ExportName = "sceHttp2SetRecvTimeOut",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2SetRecvTimeOut(CpuContext ctx) =>
        SetTimeout(ctx, static (options, value) => options with { ReceiveTimeoutMicroseconds = value }, "recv");

    [SysAbiExport(
        Nid = "XPtW45xiLHk",
        ExportName = "sceHttp2SetSendTimeOut",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2SetSendTimeOut(CpuContext ctx) =>
        SetTimeout(ctx, static (options, value) => options with { SendTimeoutMicroseconds = value }, "send");

    [SysAbiExport(
        Nid = "ACjtE27aErY",
        ExportName = "sceHttp2SetResolveTimeOut",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2SetResolveTimeOut(CpuContext ctx) =>
        SetTimeout(ctx, static (options, value) => options with { ResolveTimeoutMicroseconds = value }, "resolve");

    [SysAbiExport(
        Nid = "jjFahkBPCYs",
        ExportName = "sceHttp2SetAuthEnabled",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2SetAuthEnabled(CpuContext ctx)
    {
        var id = unchecked((int)ctx[CpuRegister.Rdi]);
        var enabled = unchecked((int)ctx[CpuRegister.Rsi]) != 0;
        return TryUpdateOptions(id, options => options with { AuthEnabled = enabled })
            ? TraceAndReturn(ctx, "set_auth_enabled", id, enabled ? 1UL : 0UL, 0, 0, 0)
            : ctx.SetReturn(Http2ErrorInvalidId);
    }

    [SysAbiExport(
        Nid = "YrWX+DhPHQY",
        ExportName = "sceHttp2SetSslCallback",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2SetSslCallback(CpuContext ctx)
    {
        var id = unchecked((int)ctx[CpuRegister.Rdi]);
        var callback = ctx[CpuRegister.Rsi];
        var userArgument = ctx[CpuRegister.Rdx];
        return TryUpdateOptions(
                id,
                options => options with
                {
                    SslCallback = callback,
                    SslUserArgument = userArgument,
                })
            ? TraceAndReturn(ctx, "set_ssl_callback", id, callback, userArgument, 0, 0)
            : ctx.SetReturn(Http2ErrorInvalidId);
    }

    [SysAbiExport(
        ExportName = "sceHttp2CreateRequestWithURL",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2CreateRequestWithUrl(CpuContext ctx)
    {
        var templateId = unchecked((int)ctx[CpuRegister.Rdi]);
        if (!Templates.TryGetValue(templateId, out var template))
        {
            return ctx.SetReturn(Http2ErrorInvalidId);
        }

        if (!TryReadUtf8Z(ctx, ctx[CpuRegister.Rsi], 64, out var method) || string.IsNullOrWhiteSpace(method) ||
            !TryReadUtf8Z(ctx, ctx[CpuRegister.Rdx], 8192, out var url) || string.IsNullOrWhiteSpace(url))
        {
            return ctx.SetReturn(Http2ErrorInvalidValue);
        }

        var id = Interlocked.Increment(ref _nextRequestId);
        Requests[id] = new Http2Request(
            templateId,
            method,
            url,
            ctx[CpuRegister.Rcx],
            template.Options,
            []);
        TraceHttp2("create_request", id, unchecked((ulong)templateId), ctx[CpuRegister.Rsi], ctx[CpuRegister.Rdx], ctx[CpuRegister.Rcx]);
        return ctx.SetReturn(id);
    }

    [SysAbiExport(
        Nid = "nrPfOE8TQu0",
        ExportName = "sceHttp2AddRequestHeader",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2AddRequestHeader(CpuContext ctx)
    {
        var requestId = unchecked((int)ctx[CpuRegister.Rdi]);
        var nameAddress = ctx[CpuRegister.Rsi];
        var valueAddress = ctx[CpuRegister.Rdx];
        var mode = unchecked((uint)ctx[CpuRegister.Rcx]);
        if (nameAddress == 0 || valueAddress == 0)
        {
            return ctx.SetReturn(Http2ErrorNullPointer);
        }

        if (!TryReadUtf8Z(ctx, nameAddress, 4096, out var name) ||
            !TryReadUtf8Z(ctx, valueAddress, 16384, out var value))
        {
            return ctx.SetReturn(Http2ErrorInvalidValue);
        }

        while (Requests.TryGetValue(requestId, out var request))
        {
            var headers = new Http2Header[request.Headers.Length + 1];
            Array.Copy(request.Headers, headers, request.Headers.Length);
            headers[^1] = new Http2Header(name, value, mode);
            if (Requests.TryUpdate(requestId, request with { Headers = headers }, request))
            {
                return TraceAndReturn(ctx, "add_request_header", requestId, nameAddress, valueAddress, mode, 0);
            }
        }

        return ctx.SetReturn(Http2ErrorInvalidId);
    }

    [SysAbiExport(
        Nid = "FSAFOzi0FpM",
        ExportName = "sceHttp2SetRequestContentLength",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2SetRequestContentLength(CpuContext ctx)
    {
        var requestId = unchecked((int)ctx[CpuRegister.Rdi]);
        var contentLength = ctx[CpuRegister.Rsi];
        while (Requests.TryGetValue(requestId, out var request))
        {
            if (Requests.TryUpdate(requestId, request with { ContentLength = contentLength }, request))
            {
                return TraceAndReturn(ctx, "set_request_content_length", requestId, contentLength, 0, 0, 0);
            }
        }

        return ctx.SetReturn(Http2ErrorInvalidId);
    }

    [SysAbiExport(
        ExportName = "sceHttp2DeleteRequest",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2DeleteRequest(CpuContext ctx) =>
        Requests.TryRemove(unchecked((int)ctx[CpuRegister.Rdi]), out _)
            ? ctx.SetReturn(0)
            : ctx.SetReturn(Http2ErrorInvalidId);

    [SysAbiExport(
        ExportName = "sceHttp2SendRequest",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2SendRequest(CpuContext ctx)
    {
        var requestId = unchecked((int)ctx[CpuRegister.Rdi]);
        if (!Requests.TryGetValue(requestId, out var request))
        {
            return ctx.SetReturn(Http2ErrorInvalidId);
        }

        if (request.Aborted)
        {
            return ctx.SetReturn(Http2ErrorAborted);
        }

        // SharpEmu does not let guest applications open host network sessions.
        // Request construction remains local, but transmission stops here.
        TraceHttp2("send_blocked", requestId, ctx[CpuRegister.Rsi], ctx[CpuRegister.Rdx], 0, 0);
        return ctx.SetReturn(Http2ErrorProhibited);
    }

    [SysAbiExport(
        Nid = "A+NVAFu4eCg",
        ExportName = "sceHttp2SendRequestAsync",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2SendRequestAsync(CpuContext ctx)
    {
        var requestId = unchecked((int)ctx[CpuRegister.Rdi]);
        if (!Requests.TryGetValue(requestId, out var request))
        {
            return ctx.SetReturn(Http2ErrorInvalidId);
        }

        if (request.Aborted)
        {
            return ctx.SetReturn(Http2ErrorAborted);
        }

        // Blocked like sceHttp2SendRequest. The send fails before it starts, so no
        // completion event is queued for sceHttp2WaitAsync or the event queue.
        TraceHttp2("send_async_blocked", requestId, ctx[CpuRegister.Rsi], ctx[CpuRegister.Rdx], ctx[CpuRegister.Rcx], 0);
        return ctx.SetReturn(Http2ErrorProhibited);
    }

    // (int request)
    [SysAbiExport(
        Nid = "IZ-qjhRqvjk",
        ExportName = "sceHttp2AbortRequest",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2AbortRequest(CpuContext ctx)
    {
        var requestId = unchecked((int)ctx[CpuRegister.Rdi]);
        while (Requests.TryGetValue(requestId, out var request))
        {
            if (Requests.TryUpdate(requestId, request with { Aborted = true }, request))
            {
                return TraceAndReturn(ctx, "abort_request", requestId, 0, 0, 0, 0);
            }
        }

        return ctx.SetReturn(Http2ErrorInvalidId);
    }

    // (int request, int* statusCode)
    [SysAbiExport(
        Nid = "9XYJwCf3lEA",
        ExportName = "sceHttp2GetStatusCode",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2GetStatusCode(CpuContext ctx) =>
        ResponseQuery(ctx, sizeof(int), secondSize: 0);

    // (int request, int* result, u64* contentLength)
    [SysAbiExport(
        Nid = "o0DBQpFE13o",
        ExportName = "sceHttp2GetResponseContentLength",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2GetResponseContentLength(CpuContext ctx) =>
        ResponseQuery(ctx, sizeof(int), sizeof(ulong));

    // (int request, char** headers, size_t* headerSize)
    [SysAbiExport(
        Nid = "-rdXUi2XW90",
        ExportName = "sceHttp2GetAllResponseHeaders",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2GetAllResponseHeaders(CpuContext ctx) =>
        ResponseQuery(ctx, sizeof(ulong), sizeof(ulong));

    // (int request, void* buffer, size_t size)
    [SysAbiExport(
        Nid = "QygCNNmbGss",
        ExportName = "sceHttp2ReadData",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2ReadData(CpuContext ctx) => ReadResponse(ctx);

    // (int request, void* buffer, size_t size, event*, int). A read that cannot start queues no completion event.
    [SysAbiExport(
        Nid = "bGN-6zbo7ms",
        ExportName = "sceHttp2ReadDataAsync",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2ReadDataAsync(CpuContext ctx) => ReadResponse(ctx);

    // (int request, result*, ...). No asynchronous send or read ever starts, so there is nothing to wait for, and
    // blocking here would hang the title.
    [SysAbiExport(
        Nid = "MOp-AUhdfi8",
        ExportName = "sceHttp2WaitAsync",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2WaitAsync(CpuContext ctx) => ctx.SetReturn(ResponseError(ctx));

    // (int request, char* name)
    [SysAbiExport(
        Nid = "jHdP0CS4ZlA",
        ExportName = "sceHttp2RemoveRequestHeader",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2RemoveRequestHeader(CpuContext ctx)
    {
        var requestId = unchecked((int)ctx[CpuRegister.Rdi]);
        var nameAddress = ctx[CpuRegister.Rsi];
        if (nameAddress == 0)
        {
            return ctx.SetReturn(Http2ErrorNullPointer);
        }

        if (!TryReadUtf8Z(ctx, nameAddress, 4096, out var name))
        {
            return ctx.SetReturn(Http2ErrorInvalidValue);
        }

        while (Requests.TryGetValue(requestId, out var request))
        {
            var headers = Array.FindAll(
                request.Headers,
                header => !string.Equals(header.Name, name, StringComparison.OrdinalIgnoreCase));
            if (Requests.TryUpdate(requestId, request with { Headers = headers }, request))
            {
                return TraceAndReturn(ctx, "remove_request_header", requestId, nameAddress, 0, 0, 0);
            }
        }

        return ctx.SetReturn(Http2ErrorInvalidId);
    }

    // (int cookieBox). Templates and requests that use the box go on without one.
    [SysAbiExport(
        Nid = "O9ync3F-JVI",
        ExportName = "sceHttp2DeleteCookieBox",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2DeleteCookieBox(CpuContext ctx)
    {
        var cookieBoxId = unchecked((int)ctx[CpuRegister.Rdi]);
        if (!CookieBoxes.TryRemove(cookieBoxId, out _))
        {
            return ctx.SetReturn(Http2ErrorInvalidId);
        }

        foreach (var id in Templates.Keys.Concat(Requests.Keys))
        {
            TryUpdateOptions(
                id,
                options => options.CookieBoxId == cookieBoxId ? options with { CookieBoxId = 0 } : options);
        }

        return TraceAndReturn(ctx, "delete_cookie_box", cookieBoxId, 0, 0, 0, 0);
    }

    // (int id): the context in libSceHttp's function of this name; the cookie box is accepted too, because cookies
    // moved there in this library. No response ever sets a cookie, so there is none to drop.
    [SysAbiExport(
        Nid = "5VlQSzXW-SQ",
        ExportName = "sceHttp2CookieFlush",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2CookieFlush(CpuContext ctx)
    {
        var id = unchecked((int)ctx[CpuRegister.Rdi]);
        return ctx.SetReturn(Contexts.ContainsKey(id) || CookieBoxes.ContainsKey(id) ? 0 : Http2ErrorInvalidId);
    }

    // (int id, int count)
    [SysAbiExport(
        Nid = "Gcjh+CisAZM",
        ExportName = "sceHttp2SetResolveRetry",
        Target = Generation.Gen5,
        LibraryName = "libSceHttp2")]
    public static int Http2SetResolveRetry(CpuContext ctx)
    {
        var id = unchecked((int)ctx[CpuRegister.Rdi]);
        var count = unchecked((int)ctx[CpuRegister.Rsi]);
        if (count < 0)
        {
            return ctx.SetReturn(Http2ErrorInvalidValue);
        }

        return TryUpdateOptions(id, options => options with { ResolveRetryCount = count })
            ? TraceAndReturn(ctx, "set_resolve_retry", id, unchecked((ulong)count), 0, 0, 0)
            : ctx.SetReturn(Http2ErrorInvalidId);
    }

    // Why a live request has no response: every send is refused, so it is always one that was not sent.
    private static int ResponseError(CpuContext ctx) =>
        !Requests.TryGetValue(unchecked((int)ctx[CpuRegister.Rdi]), out var request) ? Http2ErrorInvalidId
        : request.Aborted ? Http2ErrorAborted
        : Http2ErrorBeforeSend;

    private static int ReadResponse(CpuContext ctx) =>
        ctx[CpuRegister.Rsi] == 0 ? ctx.SetReturn(Http2ErrorNullPointer)
        : ctx[CpuRegister.Rdx] == 0 ? ctx.SetReturn(Http2ErrorInvalidValue)
        : ctx.SetReturn(ResponseError(ctx));

    // Clears the outputs in rsi and rdx (when secondSize is not 0), like libSceHttp's response queries, so a title
    // that does not check the result reads no stale data.
    private static int ResponseQuery(CpuContext ctx, int firstSize, int secondSize)
    {
        var first = ctx[CpuRegister.Rsi];
        var second = ctx[CpuRegister.Rdx];
        if (first == 0 || (secondSize != 0 && second == 0))
        {
            return ctx.SetReturn(Http2ErrorNullPointer);
        }

        var error = ResponseError(ctx);
        if (error != Http2ErrorInvalidId)
        {
            Span<byte> zeros = stackalloc byte[sizeof(ulong)];
            zeros.Clear();
            if (!ctx.Memory.TryWrite(first, zeros[..firstSize]) ||
                (secondSize != 0 && !ctx.Memory.TryWrite(second, zeros[..secondSize])))
            {
                return ctx.SetReturn(OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
            }
        }

        return ctx.SetReturn(error);
    }

    private static void RemoveTemplateRequests(int templateId)
    {
        foreach (var request in Requests)
        {
            if (request.Value.TemplateId == templateId)
            {
                Requests.TryRemove(request.Key, out _);
            }
        }
    }

    private static int SetTimeout(
        CpuContext ctx,
        Func<Http2Options, uint, Http2Options> update,
        string timeoutName)
    {
        var id = unchecked((int)ctx[CpuRegister.Rdi]);
        var microseconds = unchecked((uint)ctx[CpuRegister.Rsi]);
        return TryUpdateOptions(id, options => update(options, microseconds))
            ? TraceAndReturn(ctx, $"set_{timeoutName}_timeout", id, microseconds, 0, 0, 0)
            : ctx.SetReturn(Http2ErrorInvalidId);
    }

    private static bool TryUpdateOptions(int id, Func<Http2Options, Http2Options> update)
    {
        while (Templates.TryGetValue(id, out var template))
        {
            if (Templates.TryUpdate(id, template with { Options = update(template.Options) }, template))
            {
                return true;
            }
        }

        while (Requests.TryGetValue(id, out var request))
        {
            if (Requests.TryUpdate(id, request with { Options = update(request.Options) }, request))
            {
                return true;
            }
        }

        return false;
    }

    internal static bool TryGetOptionsForTests(int id, out Http2OptionsSnapshot snapshot)
    {
        var options = Templates.TryGetValue(id, out var template)
            ? template.Options
            : Requests.TryGetValue(id, out var request)
                ? request.Options
                : null;
        if (options is null)
        {
            snapshot = default;
            return false;
        }

        snapshot = new Http2OptionsSnapshot(
            options.MinimumSslVersion,
            options.SslOptions,
            options.RedirectCallback,
            options.RedirectUserArgument,
            options.AutoRedirect,
            options.CookieBoxId,
            options.ConnectTimeoutMicroseconds,
            options.ReceiveTimeoutMicroseconds,
            options.SendTimeoutMicroseconds,
            options.ResolveTimeoutMicroseconds,
            options.AuthEnabled,
            options.SslCallback,
            options.SslUserArgument);
        return true;
    }

    internal static Http2HeaderSnapshot[] GetRequestHeadersForTests(int requestId) =>
        Requests.TryGetValue(requestId, out var request)
            ? request.Headers
                .Select(static header => new Http2HeaderSnapshot(header.Name, header.Value, header.Mode))
                .ToArray()
            : [];

    internal static bool TryGetRequestContentLengthForTests(int requestId, out ulong contentLength)
    {
        if (Requests.TryGetValue(requestId, out var request))
        {
            contentLength = request.ContentLength;
            return true;
        }

        contentLength = 0;
        return false;
    }

    private static int TraceAndReturn(
        CpuContext ctx,
        string operation,
        int id,
        ulong arg0,
        ulong arg1,
        ulong arg2,
        ulong arg3)
    {
        TraceHttp2(operation, id, arg0, arg1, arg2, arg3);
        return ctx.SetReturn(0);
    }

    private static bool TryReadUtf8Z(CpuContext ctx, ulong address, int maxLength, out string value)
    {
        value = string.Empty;
        if (address == 0)
        {
            return false;
        }

        var bytes = new byte[maxLength];
        Span<byte> one = stackalloc byte[1];
        var count = 0;
        for (; count < maxLength; count++)
        {
            if (!ctx.Memory.TryRead(address + (ulong)count, one))
            {
                return false;
            }

            if (one[0] == 0)
            {
                value = Encoding.UTF8.GetString(bytes, 0, count);
                return true;
            }

            bytes[count] = one[0];
        }

        return false;
    }

    private static void TraceHttp2(string operation, int id, ulong arg0, ulong arg1, ulong arg2, ulong arg3)
    {
        if (!string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_HTTP2"), "1", StringComparison.Ordinal))
        {
            return;
        }

        Console.Error.WriteLine(
            $"[LOADER][TRACE] http2.{operation} id={id} arg0=0x{arg0:X16} arg1=0x{arg1:X16} arg2=0x{arg2:X16} arg3=0x{arg3:X16}");
    }
}
