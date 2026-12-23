// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Reflection;
using System.Runtime.CompilerServices;

namespace SharpEmu.HLE;

public sealed class ModuleManager : IModuleManager
{
    private readonly ConcurrentDictionary<string, Delegate> _dispatchTable = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, ExportedFunction> _exportTable = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<string, ExportedFunction> _exportNameTable = new(StringComparer.Ordinal);
    private readonly object _registrationGate = new();
    private readonly HashSet<Assembly> _warmupAssemblies = new();

    // Handlers of an assembly with HleWarmupAttribute: their outermost classes, closures included, and what it names.
    private readonly HashSet<Type> _warmupHandlers = new();
    private readonly HashSet<Assembly> _warmupReachable = new();
    private readonly HashSet<(Assembly Assembly, string? Namespace)> _warmupNamespaces = new();
    private bool _isFrozen;

    public int RegisterExports(IReadOnlyList<ExportedFunction> exports)
    {
        ArgumentNullException.ThrowIfNull(exports);

        lock (_registrationGate)
        {
            if (_isFrozen)
            {
                throw new InvalidOperationException("Module registration is frozen.");
            }

            var registeredCount = 0;
            foreach (var export in exports)
            {
                if (!_dispatchTable.TryAdd(export.Nid, export.Function))
                {
                    Console.Error.WriteLine($"[HLE] Duplicate NID '{export.Nid}' ({export.Name}) — already registered, skipping.");
                    continue;
                }

                _exportTable[export.Nid] = export;
                _exportNameTable.TryAdd(export.Name, export);
                // The warm sweep in Freeze() covers every assembly that contributed a
                // handler (generated thunks resolve to their home assembly too).
                AddToWarmup(export.Function.Method);
                registeredCount++;
            }

            return registeredCount;
        }
    }

    // Caller holds the gate.
    private void AddToWarmup(MethodInfo handler)
    {
        var assembly = handler.Module.Assembly;
        if (handler.DeclaringType is not { } type || assembly.GetCustomAttribute<HleWarmupAttribute>() is not { } warmup)
        {
            _warmupAssemblies.Add(assembly);
            return;
        }

        while (type.DeclaringType is { } outer)
        {
            type = outer;
        }

        if (_warmupHandlers.Add(type))
        {
            _warmupReachable.UnionWith(warmup.Reachable.Select(static reachable => reachable.Assembly));
            _warmupNamespaces.UnionWith(warmup.Namespaces.Select(static named => (named.Assembly, named.Namespace)));
        }
    }

    /// <summary>The types and methods the last <see cref="Freeze"/> warmed.</summary>
    internal (int Types, int Methods) Warmed { get; private set; }

    public void Freeze()
    {
        lock (_registrationGate)
        {
            _isFrozen = true;
        }

        WarmHleTypeInitializers();
    }

    // A .cctor or first JIT running on a guest thread's hijacked stack fail-fasts the CLR.
    // Run every HLE type's initializer and JIT its methods here first, on a host thread.
    private void WarmHleTypeInitializers()
    {
        Assembly[] assemblies;
        Type[] handlers, named;
        lock (_registrationGate)
        {
            assemblies = [.. WithGuestReachableDependencies([.. _warmupAssemblies]).Union(_warmupReachable)];
            handlers = [.. _warmupHandlers.SelectMany(WithNestedTypes)];
            named = [.. _warmupNamespaces.Where(part => !assemblies.Contains(part.Assembly))
                .SelectMany(static part => TypesOf(part.Assembly).Where(type => type.Namespace == part.Namespace))];
        }

        var bclWarmed = WarmFrameworkTypeInitializers();

        var warmed = 0;
        var failed = 0;
        var jitted = 0;
        var jitFailed = 0;
        var methods = new List<MethodBase>();
        var failures = new List<string>();
        foreach (var types in assemblies.Select(TypesOf).Append(handlers).Append(named))
        {
            const BindingFlags allMembers = BindingFlags.Public | BindingFlags.NonPublic |
                BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;

            foreach (var type in types)
            {
                if (type is null || type.ContainsGenericParameters)
                {
                    continue;
                }

                try
                {
                    RuntimeHelpers.RunClassConstructor(type.TypeHandle);
                    warmed++;
                }
                catch (Exception exception)
                {
                    // A throw here beats a guest-thread fail-fast later; continue with the other
                    // types. The type is named: its initializer throws again at its first use.
                    failed++;
                    if (failed <= MaxReportedInitializerFailures)
                    {
                        var cause = exception is TypeInitializationException { InnerException: { } inner } ? inner : exception;
                        failures.Add($"{type.FullName}: {cause.GetType().Name}: {cause.Message}");
                    }
                }

                // Force-JIT (not execute) every method so no guest thread compiles one first.
                MethodBase[] members;
                try
                {
                    members = type.GetConstructors(allMembers)
                        .Concat<MethodBase>(type.GetMethods(allMembers))
                        .ToArray();
                }
                catch
                {
                    continue;
                }

                foreach (var member in members)
                {
                    if (member.ContainsGenericParameters || member.IsAbstract || member.MethodImplementationFlags.HasFlag(MethodImplAttributes.InternalCall))
                    {
                        continue;
                    }

                    methods.Add(member);
                }
            }
        }

        Parallel.ForEach(methods, new ParallelOptions { MaxDegreeOfParallelism = Math.Min(Environment.ProcessorCount, 8) }, member =>
        {
            try
            {
                RuntimeHelpers.PrepareMethod(member.MethodHandle);
                Interlocked.Increment(ref jitted);
            }
            catch
            {
                Interlocked.Increment(ref jitFailed);
            }
        });

        Console.Error.WriteLine(
            $"[HLE] Warmed {warmed} type initializers ({failed} threw) + JIT-compiled {jitted} methods ({jitFailed} skipped) across {assemblies.Length} HLE assemblies, plus {bclWarmed} framework type initializers.");
        Warmed = (warmed, jitted);
        foreach (var failure in failures)
        {
            Console.Error.WriteLine($"[HLE][WARN] Type initializer threw during warm-up: {failure}");
        }
    }

    private const int MaxReportedInitializerFailures = 8;

    private static Type[] TypesOf(Assembly assembly)
    {
        try
        {
            return assembly.GetTypes();
        }
        catch (ReflectionTypeLoadException ex)
        {
            return ex.Types.Where(t => t is not null).ToArray()!;
        }
    }

    private static IEnumerable<Type> WithNestedTypes(Type type) =>
        type.GetNestedTypes(BindingFlags.Public | BindingFlags.NonPublic).SelectMany(WithNestedTypes).Prepend(type);

    // Framework .cctors too (but not JIT — the BCL is too large).
    private static int WarmFrameworkTypeInitializers()
    {
        var warmed = 0;
        foreach (var assembly in AppDomain.CurrentDomain.GetAssemblies())
        {
            var name = assembly.GetName().Name;
            if (name is null || !IsFrameworkAssembly(name))
            {
                continue;
            }

            Type[] types;
            try
            {
                types = assembly.GetTypes();
            }
            catch (ReflectionTypeLoadException ex)
            {
                types = ex.Types.Where(t => t is not null).ToArray()!;
            }
            catch
            {
                continue;
            }

            foreach (var type in types)
            {
                if (type is null || type.ContainsGenericParameters)
                {
                    continue;
                }

                try
                {
                    RuntimeHelpers.RunClassConstructor(type.TypeHandle);
                    warmed++;
                }
                catch
                {
                }
            }
        }

        return warmed;
    }

    private static bool IsFrameworkAssembly(string assemblyName) =>
        assemblyName.StartsWith("System", StringComparison.Ordinal) ||
        string.Equals(assemblyName, "netstandard", StringComparison.Ordinal);

    // Interop assembly prefixes whose JIT warmup a guest thread can reach. SharpEmu's own
    // assemblies always count; a package whose name is not ours has to be registered by
    // whoever depends on it, because which one that is depends on the build - the Vulkan
    // backend registers its bindings package, and a macOS build has no such assembly.
    private static readonly List<string> GuestReachableInteropPrefixes = ["SharpEmu"];

    /// <summary>
    /// Adds an assembly-name prefix to the guest-reachable interop warmup. Called from a
    /// composition root, before emulation starts.
    /// </summary>
    public static void RegisterGuestReachableInterop(string assemblyNamePrefix)
    {
        ArgumentException.ThrowIfNullOrEmpty(assemblyNamePrefix);
        lock (GuestReachableInteropPrefixes)
        {
            if (!GuestReachableInteropPrefixes.Contains(assemblyNamePrefix, StringComparer.Ordinal))
            {
                GuestReachableInteropPrefixes.Add(assemblyNamePrefix);
            }
        }
    }

    // Warm the interop assemblies guest threads reach (e.g. the GPU backend's bindings via
    // the flip path).
    private static Assembly[] WithGuestReachableDependencies(Assembly[] scanned)
    {
        var result = new Dictionary<string, Assembly>(StringComparer.Ordinal);
        foreach (var assembly in scanned)
        {
            result[assembly.FullName ?? assembly.GetName().Name ?? string.Empty] = assembly;
        }

        foreach (var assembly in scanned)
        {
            AssemblyName[] references;
            try
            {
                references = assembly.GetReferencedAssemblies();
            }
            catch
            {
                continue;
            }

            foreach (var reference in references)
            {
                var name = reference.Name;
                if (name is null || !IsGuestReachableInterop(name))
                {
                    continue;
                }

                try
                {
                    var loaded = Assembly.Load(reference);
                    result[loaded.FullName ?? name] = loaded;
                }
                catch
                {
                }
            }
        }

        return result.Values.ToArray();
    }

    private static bool IsGuestReachableInterop(string assemblyName)
    {
        lock (GuestReachableInteropPrefixes)
        {
            foreach (var prefix in GuestReachableInteropPrefixes)
            {
                if (assemblyName.StartsWith(prefix, StringComparison.Ordinal))
                {
                    return true;
                }
            }
        }

        return false;
    }

    public bool TryGetFunction(string nid, out Delegate function)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(nid);
        return _dispatchTable.TryGetValue(nid, out function!);
    }

    public bool TryGetExport(string nid, out ExportedFunction export)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(nid);
        return _exportTable.TryGetValue(nid, out export!);
    }

    public bool TryGetExportByName(string exportName, out ExportedFunction export)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(exportName);
        return _exportNameTable.TryGetValue(exportName, out export!);
    }

    public OrbisGen2Result Dispatch(string nid, CpuContext context)
    {
        TryDispatch(nid, context, out var result);
        return result;
    }

    public bool TryDispatch(string nid, CpuContext context, out OrbisGen2Result result)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(nid);
        ArgumentNullException.ThrowIfNull(context);

        if (!_dispatchTable.TryGetValue(nid, out var function) || !_exportTable.TryGetValue(nid, out var export))
        {
            Console.Error.WriteLine($"[HLE] NID '{nid}' not found in dispatch table.");
            context[CpuRegister.Rax] = unchecked((ulong)(int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND);
            result = OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
            return false;
        }

        if ((export.Target & context.TargetGeneration) == 0)
        {
            Console.Error.WriteLine($"[HLE] NID '{nid}' ({export.Name}) found but not implemented for generation {context.TargetGeneration} (targets: {export.Target}).");
            context[CpuRegister.Rax] = unchecked((ulong)(int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_IMPLEMENTED);
            result = OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_IMPLEMENTED;
            return false;
        }


        context.ClearRaxWriteFlag();
        int ret = ((SysAbiFunction)function).Invoke(context);

        if (!context.WasRaxWritten)
        {
            context[CpuRegister.Rax] = unchecked((ulong)ret);
        }

        result = (OrbisGen2Result)ret;
        return true;
    }

}
