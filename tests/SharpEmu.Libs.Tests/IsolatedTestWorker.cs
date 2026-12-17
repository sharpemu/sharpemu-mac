// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using System.Runtime.ExceptionServices;

namespace SharpEmu.Libs.Tests;

/// <summary>
/// The test assembly's own entry point: runs one test method in a fresh process, for the tests that need
/// a process of their own (a real installed fault handler, a starved thread pool).
/// </summary>
/// <remarks>
/// A worker used to be a whole <c>dotnet test</c> run of this assembly filtered to the one method: the CLI,
/// vstest, a test host and discovery over all ~15k tests before the method ran for milliseconds, 20-60 s
/// per worker under Rosetta. <c>dotnet exec</c> of this assembly with <see cref="Argument"/> starts the
/// runtime, runs the module initializers (as the test host does) and calls the method directly.
/// The parent keeps the process isolation, its timeout, the captured output and its report file.
/// The test host never calls this entry point.
/// </remarks>
internal static class IsolatedTestWorker
{
    public const string Argument = "--run-isolated-test";
    public const int Passed = 0;
    public const int Failed = 1;
    public const int Usage = 2;

    /// <summary>The <c>dotnet</c> arguments that run <paramref name="testMethod"/> of <paramref name="testType"/> alone.</summary>
    public static string[] Arguments(Type testType, string testMethod) =>
        ["exec", testType.Assembly.Location, Argument, testType.FullName!, testMethod];

    /// <summary>The <c>dotnet</c> host this test process runs under, so a worker has the same architecture.</summary>
    public static string ResolveDotnetHost()
    {
        var configuredHost = Environment.GetEnvironmentVariable("DOTNET_HOST_PATH");
        if (!string.IsNullOrWhiteSpace(configuredHost))
        {
            return configuredHost;
        }

        var processPath = Environment.ProcessPath;
        return processPath is not null &&
            string.Equals(Path.GetFileNameWithoutExtension(processPath), "dotnet", StringComparison.OrdinalIgnoreCase)
            ? processPath
            : "dotnet";
    }

    public static int Main(string[] args)
    {
        if (args.Length != 3 || args[0] != Argument)
        {
            Console.Error.WriteLine($"usage: dotnet exec SharpEmu.Libs.Tests.dll {Argument} <test class> <test method>");
            return Usage;
        }

        var name = $"{args[1]}.{args[2]}";
        try
        {
            Run(typeof(IsolatedTestWorker).Assembly, args[1], args[2]);
        }
        catch (Exception exception)
        {
            Console.Out.Flush();
            Console.Error.WriteLine($"[isolated test] Failed {name}\n{exception}");
            return Failed;
        }

        Console.Out.Flush();
        Console.WriteLine($"[isolated test] Passed {name}");
        return Passed;
    }

    /// <summary>Runs a public parameterless test method the way xunit does: a fresh instance, awaited, then disposed.</summary>
    internal static void Run(Assembly assembly, string typeName, string methodName)
    {
        var type = assembly.GetType(typeName, throwOnError: true)!;
        var method = type.GetMethod(methodName, BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static, Type.EmptyTypes)
            ?? throw new MissingMethodException(typeName, methodName);
        var instance = method.IsStatic ? null : Activator.CreateInstance(type);
        try
        {
            object? returned;
            try
            {
                returned = method.Invoke(instance, null);
            }
            catch (TargetInvocationException invocation) when (invocation.InnerException is not null)
            {
                ExceptionDispatchInfo.Capture(invocation.InnerException).Throw();
                throw;
            }

            switch (returned)
            {
                case Task task:
                    task.GetAwaiter().GetResult();
                    break;
                case ValueTask valueTask:
                    valueTask.GetAwaiter().GetResult();
                    break;
            }
        }
        finally
        {
            switch (instance)
            {
                case IAsyncDisposable asyncDisposable:
                    asyncDisposable.DisposeAsync().AsTask().GetAwaiter().GetResult();
                    break;
                case IDisposable disposable:
                    disposable.Dispose();
                    break;
            }
        }
    }
}
