// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.Pipelines;
using System.Runtime.CompilerServices;

namespace SharpEmu.Libs.Agc;

public static partial class AgcExports
{
    private static readonly ConditionalWeakTable<ICpuMemory, IShaderFrontend> _shaderFrontends = new();
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<ulong, IShaderFrontend> _shaderFrontendsByDomain = new();

    public static void SetShaderFrontend(ICpuMemory memory, IShaderFrontend frontend)
    {
        while (memory is ICpuMemoryWrapper wrapper) memory = wrapper.Inner;
        _shaderFrontends.AddOrUpdate(memory, frontend);
        _shaderFrontendsByDomain[frontend.CacheDomain] = frontend;
    }

    internal static IShaderFrontend? ShaderFrontendForDomain(ulong domain) =>
        _shaderFrontendsByDomain.TryGetValue(domain, out var frontend) ? frontend : null;

    internal static string ShaderFrontendStamp() => string.Join('|', _shaderFrontendsByDomain
        .OrderBy(static pair => pair.Key)
        .Select(static pair => $"{pair.Key:X16}:{pair.Value.GetType().Assembly.ManifestModule.ModuleVersionId:N}"));

    private static IShaderFrontend? ShaderFrontendOf(ICpuMemory memory)
    {
        while (memory is ICpuMemoryWrapper wrapper) memory = wrapper.Inner;
        return _shaderFrontends.TryGetValue(memory, out var frontend) ? frontend : null;
    }
    // This partial exposes the shader headers the create export registered.

    internal static ulong GetShaderHeaderAddress(ulong codeAddress)
    {
        SplitCrossingStats.Count(SplitCrossing.ShaderHeaderLookup);
        if (_shaderHeadersByCode.TryGetValue(codeAddress, out var snapshot))
        {
            return snapshot.HeaderAddress;
        }

        return _mirroredShaderHeaders.TryGetValue(codeAddress, out var header) ? header : 0;
    }

    internal static ShaderDescriptorSnapshot? GetShaderSnapshot(ulong codeAddress) =>
        _shaderHeadersByCode.TryGetValue(codeAddress, out var snapshot) ? snapshot : null;

    // The registry's lookup: a registration of this process, else (the split's GPU process) a mirrored one, captured from
    // this process's view of guest memory the first time a draw needs it. Refused (null, "no registered header") when the
    // mirrored header is unreadable.
    private static ShaderDescriptorSnapshot? GetShaderSnapshot(ICpuMemory memory, ulong codeAddress)
    {
        SplitCrossingStats.Count(SplitCrossing.ShaderHeaderLookup);
        if (_shaderHeadersByCode.TryGetValue(codeAddress, out var snapshot))
        {
            return snapshot;
        }

        if (!_mirroredShaderHeaders.TryGetValue(codeAddress, out var headerAddress) ||
            !ShaderDescriptorSnapshot.TryCapture(memory, headerAddress, out snapshot))
        {
            return null;
        }

        // A newer mirror of the same code replaced the address while this captured: keep the newer one uncaptured.
        if (_mirroredShaderHeaders.TryRemove(new KeyValuePair<ulong, ulong>(codeAddress, headerAddress)))
        {
            _shaderHeadersByCode[codeAddress] = snapshot;
        }

        return snapshot;
    }

    internal static ShaderHeaderRegistry CreateShaderHeaderRegistry(CpuContext context) =>
        new(
            context,
            codeAddress => GetShaderSnapshot(context.Memory, codeAddress),
            codeAddress => ShaderCompiler.Gen5ShaderTranslator.TryGetFusedProgramDescriptor(context, codeAddress, out var descriptor) &&
                ShaderCompiler.Gen5ShaderTranslator.TryGetFusedProgramParts(context, codeAddress, out var continuation, out _)
                ? new FusedProgramParts(continuation, descriptor.ContinuationSizeBytes, descriptor.ContinuationScratchDwords)
                : null,
            ShaderFrontendOf(context.Memory));

    // The two-process split keeps a copy of the table in the GPU process, where the command
    // streams look headers up ~100K times a second: the guest process reports every registration
    // (code, header) here, and the GPU process writes them into its own table.
    internal static Action<ulong, ulong>? ShaderHeaderObserver { get; set; }

    // Mirrored registrations (the split's GPU process) the registry has not captured yet: code address to header address.
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<ulong, ulong> _mirroredShaderHeaders = new();

    internal static KeyValuePair<ulong, ulong>[] SnapshotShaderHeaders() =>
        _shaderHeadersByCode.Select(static pair => new KeyValuePair<ulong, ulong>(pair.Key, pair.Value.HeaderAddress))
            .Concat(_mirroredShaderHeaders)
            .ToArray();

    // A mirrored registration is a registration in the GPU process: programs kept across draws
    // (ShaderHeaderRegistry.Registrations) must look their headers up again. This address-only form captures on first
    // use (GetShaderSnapshot), from guest memory as it is then, which a title that reuses the descriptor's memory
    // defeats: the split sends the guest process's own snapshot instead (MirrorShaderSnapshot).
    internal static void MirrorShaderHeader(ulong codeAddress, ulong headerAddress)
    {
        _mirroredShaderHeaders[codeAddress] = headerAddress;
        _shaderHeadersByCode.TryRemove(codeAddress, out _);
        Gpu.Pipelines.ShaderHeaderRegistry.NoteRegistration();
    }

    // The split's GPU process with the guest process's own snapshot (GpuSplit's ShaderHeader record): the entry is
    // final, so no capture from this process's view of guest memory happens later.
    internal static void MirrorShaderSnapshot(ulong codeAddress, ShaderDescriptorSnapshot snapshot)
    {
        ArgumentNullException.ThrowIfNull(snapshot);
        _mirroredShaderHeaders.TryRemove(codeAddress, out _);
        _shaderHeadersByCode[codeAddress] = snapshot;
        Gpu.Pipelines.ShaderHeaderRegistry.NoteRegistration();
    }
}
