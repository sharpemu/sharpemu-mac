// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Text.RegularExpressions;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.ShaderCompiler.Metal;

// Re-translates every record a game run wrote under SHARPEMU_SHADER_CORPUS_DIR through the
// Metal path and groups what the translator rejects, so the gaps of a whole run show up at once.
internal static partial class CorpusCommand
{
    private sealed record Failure(string Message, string Example);

    public static int Run(string[] args)
    {
        var metal = args.Contains("--metal", StringComparer.Ordinal);
        var directories = args.Where(argument => argument != "--metal").ToArray();
        if (directories.Length != 1 || !Directory.Exists(directories[0]))
        {
            Console.Error.WriteLine("Usage: SharpEmu.Tools.ShaderDump corpus <dir> [--metal]");
            return 2;
        }

        // SHARPEMU_CORPUS_PORTABLE=1: translate as the Metal host does by default, with portable
        // buffers (each buffer's stride and format word read at run time) and, unless
        // SHARPEMU_METAL_V2_BUFFER_WORD_CONSTANTS=0, those words as optional function constants.
        if (Environment.GetEnvironmentVariable("SHARPEMU_CORPUS_PORTABLE") == "1")
        {
            SharpEmu.ShaderCompiler.Resources.PortableBufferWord.Enabled = true;
            SharpEmu.ShaderCompiler.Resources.PortableBufferWord.ConstantsEnabled =
                Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_BUFFER_WORD_CONSTANTS") != "0";
        }

        var files = Directory.EnumerateFiles(directories[0], "*" + ShaderCorpus.FileExtension).Order(StringComparer.Ordinal).ToArray();
        var failures = new List<Failure>();
        var succeeded = 0;
        // SHARPEMU_CORPUS_INTERPOLATION=1: only times the interpolation analysis of the pixel programs (the median of three),
        // the slowest first, with a digest of every result to compare two versions of it. SHARPEMU_CORPUS_INTERPOLATION_RESULTS=
        // <file> also writes the results themselves, one line per program.
        if (Environment.GetEnvironmentVariable("SHARPEMU_CORPUS_INTERPOLATION") == "1")
        {
            return TimeInterpolation(files);
        }

        foreach (var file in files)
        {
            var name = Path.GetFileNameWithoutExtension(file);
            if (!TryTranslate(file, metal, out var error))
            {
                failures.Add(new Failure(Normalize(error), name));
            }
            else
            {
                succeeded++;
            }
        }

        foreach (var group in failures.GroupBy(failure => failure.Message).OrderByDescending(group => group.Count()).ThenBy(group => group.Key, StringComparer.Ordinal))
        {
            Console.WriteLine($"{group.Count(),5}  {group.Key}");
            Console.WriteLine($"       e.g. {group.First().Example}");
        }

        Console.WriteLine($"corpus: {files.Length} records, {succeeded} ok, {failures.Count} failed{(metal ? " (with xcrun metal)" : string.Empty)}, " +
            $"{GC.GetTotalAllocatedBytes(precise: true) / 1048576} MB allocated, {GC.CollectionCount(0)} gen0 collections");
        return failures.Count == 0 ? 0 : 1;
    }

    private static int TimeInterpolation(string[] files)
    {
        var timed = new List<(double Milliseconds, string Line)>();
        var results = new List<string>();
        using var digest = System.Security.Cryptography.IncrementalHash.CreateHash(System.Security.Cryptography.HashAlgorithmName.SHA256);
        foreach (var file in files)
        {
            SharpEmu.ShaderCompiler.ShaderCompileRequest? request;
            try
            {
                var record = ShaderCorpus.Load(file);
                if (record.Options?.PixelInfo is null || !ShaderCorpus.TryBuildRequest(record, out request, out _) || request is null)
                {
                    continue;
                }
            }
            catch (Exception exception) when (exception is InvalidDataException or IOException or InvalidOperationException or NotSupportedException)
            {
                continue;
            }

            var controls = request.PixelInputCntl?.ToArray() ?? [];
            var times = new double[3];
            string reason = string.Empty, result = string.Empty;
            for (var run = 0; run < times.Length; run++)
            {
                var started = Stopwatch.GetTimestamp();
                var plan = SharpEmu.ShaderCompiler.Gen5ManualInterpolation.Analyze(request.Program, controls,
                    request.PixelCustomInterpolationMask, request.PixelInputAddress, request.PixelGuestWave32, out reason);
                times[run] = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
                result = reason + System.Text.Json.JsonSerializer.Serialize(plan);
            }

            Array.Sort(times);
            var name = Path.GetFileNameWithoutExtension(file);
            results.Add($"{name} {result}");
            digest.AppendData(System.Text.Encoding.UTF8.GetBytes($"{name} {result}\n"));
            timed.Add((times[1], $"{times[1],8:F1} ms  {request.Program.Instructions.Count,6} instructions  {name}  {reason[..Math.Min(reason.Length, 90)]}"));
        }

        if (Environment.GetEnvironmentVariable("SHARPEMU_CORPUS_INTERPOLATION_RESULTS") is { Length: > 0 } path)
        {
            File.WriteAllLines(path, results);
        }

        foreach (var (_, line) in timed.OrderByDescending(static entry => entry.Milliseconds).Take(20))
        {
            Console.WriteLine(line);
        }

        Console.WriteLine($"interpolation: {timed.Count} pixel programs, {timed.Sum(static entry => entry.Milliseconds):F0} ms, over 20 ms: " +
            $"{timed.Count(static entry => entry.Milliseconds > 20)}, digest {Convert.ToHexString(digest.GetHashAndReset())[..16]}");
        return 0;
    }

    private static bool TryTranslate(string file, bool metal, out string error)
    {
        error = string.Empty;
        try
        {
            var record = ShaderCorpus.Load(file);

            // SHARPEMU_CORPUS_BINDLESS=1: a record that does not say whether its host had the bindless heap had it.
            if (record.Host.BindlessHeap is null && Environment.GetEnvironmentVariable("SHARPEMU_CORPUS_BINDLESS") == "1")
            {
                record = record with { Host = record.Host with { BindlessHeap = true } };
            }

            // SHARPEMU_CORPUS_MANUAL_INTERP=1: a pixel record taken on the mesh path (its per-vertex values from the
            // primitives) is translated with host interpolants instead, as the hybrid path would now pair it, so a
            // plan the analysis newly finds is translated and compiled before a game reaches it.
            if (Environment.GetEnvironmentVariable("SHARPEMU_CORPUS_MANUAL_INTERP") == "1" &&
                record.Options is { PerVertexInputsFromPrimitive: true } meshOptions)
            {
                meshOptions.PerVertexInputsFromPrimitive = false;
                meshOptions.ManualInterpolation = true;
            }

            // SHARPEMU_CORPUS_VERTEX_INTERPOLANTS=<encoded,...> (Gen5Interpolant.Encoded, decimal): the vertex side of that
            // pairing, a vertex record taken with per-vertex params for its primitives writes those host interpolants instead.
            if (Environment.GetEnvironmentVariable("SHARPEMU_CORPUS_VERTEX_INTERPOLANTS") is { Length: > 0 } interpolants &&
                record.Options is { MeshPerVertexParameterMask: not 0 } vertexOptions)
            {
                vertexOptions.MeshPerVertexParameterMask = 0;
                vertexOptions.VertexInterpolants = interpolants.Split(',').Select(uint.Parse).ToArray();
            }

            // SHARPEMU_CORPUS_PIXEL=<record>: a vertex record is translated for that pixel program as it translates now: the
            // host interpolants it reads and, for an amplified primitive shader, the params it reads.
            if (Environment.GetEnvironmentVariable("SHARPEMU_CORPUS_PIXEL") is { Length: > 0 } pixelFile &&
                record.Options is { PrimitiveShader: not null } pairedOptions)
            {
                if (!ShaderCorpus.TryBuildRequest(ShaderCorpus.Load(pixelFile), out var pixel, out error) || pixel is null ||
                    !Gen5MslTranslator.TryCompileProgram(pixel, out var pixelShader, out error))
                {
                    error = $"the pixel program: {error}";
                    return false;
                }

                pairedOptions.VertexInterpolants = SharpEmu.ShaderCompiler.Gen5ManualInterpolation.Analyze(pixel.Program,
                    pixel.PixelInputCntl?.ToArray() ?? [], pixel.PixelCustomInterpolationMask, pixel.PixelInputAddress,
                    pixel.PixelGuestWave32, out _)?.EncodedInterpolants(pixel.PixelSampleZeroState) ?? [];
                pairedOptions.MeshOutputLocationMask =
                    pairedOptions.PrimitiveShader is { AmplifiedVerticesOut: > 0 } ? pixelShader.InputLocationMask : null;
            }

            // SHARPEMU_CORPUS_LEARN_BINDINGS=1: only the programs whose buffer words a run could learn (DeviceBindingPlan),
            // translated with those words left to the shader.
            if (Environment.GetEnvironmentVariable("SHARPEMU_CORPUS_LEARN_BINDINGS") == "1")
            {
                if (!ShaderCorpus.TryLearnBindings(record, out record, out var words, out error))
                {
                    return false;
                }

                if (words is null)
                {
                    return true;
                }

                Console.WriteLine($"{Path.GetFileNameWithoutExtension(file)} words {words}");
            }

            if (!ShaderCorpus.TryBuildRequest(record, out var request, out error))
            {
                return false;
            }

            // SHARPEMU_CORPUS_LIST_OUT=<dir>: each record's instructions by pc, translated or not, for aiming
            // SHARPEMU_MSL_PC_PROBE.
            if (Environment.GetEnvironmentVariable("SHARPEMU_CORPUS_LIST_OUT") is { Length: > 0 } listDirectory)
            {
                Directory.CreateDirectory(listDirectory);
                File.WriteAllLines(Path.Combine(listDirectory, Path.GetFileNameWithoutExtension(file) + ".txt"),
                    request.Program.Instructions.Select(instruction =>
                        $"{instruction.Pc:X5} [{string.Join(" ", instruction.Words.Select(word => word.ToString("X8")))}] {instruction.Opcode} {string.Join(",", instruction.Destinations)} <- " +
                        $"{string.Join(",", instruction.Sources)}{(instruction.Control is { } control ? " " + control : string.Empty)}"));
            }

            if (request is null)
            {
                return true;
            }

            // The same for a record taken with flat inputs, where no primitive shader could carry the values.
            if (Environment.GetEnvironmentVariable("SHARPEMU_CORPUS_MANUAL_INTERP") == "1" &&
                request is { Stage: SharpEmu.ShaderCompiler.Resources.ShaderStage.Pixel, PixelManualInterpolation: false } &&
                record.Options is { } flatOptions)
            {
                if (SharpEmu.ShaderCompiler.Gen5ManualInterpolation.Analyze(request.Program, request.PixelInputCntl?.ToArray() ?? [],
                    request.PixelCustomInterpolationMask, request.PixelInputAddress, request.PixelGuestWave32, out var noPlan) is not null)
                {
                    flatOptions.ManualInterpolation = true;
                    if (!ShaderCorpus.TryBuildRequest(record, out request, out error) || request is null)
                    {
                        return false;
                    }
                }
                else if (noPlan != "no per-vertex input")
                {
                    Console.WriteLine($"no host interpolants for {Path.GetFileNameWithoutExtension(file)}: {noPlan}");
                }
            }

            if (!Gen5MslTranslator.TryCompileProgram(request, out var shader, out error))
            {
                return false;
            }

            // SHARPEMU_CORPUS_OBSERVATION=1: whether the unobserved-write analysis covers the program, and
            // the first instruction it cannot describe when it does not.
            if (Environment.GetEnvironmentVariable("SHARPEMU_CORPUS_OBSERVATION") == "1")
            {
                var wave32 = request.Program.Instructions.Count > 0 && Environment.GetEnvironmentVariable("SHARPEMU_CORPUS_WAVE32") == "1";
                var plan = SharpEmu.ShaderCompiler.Ir.Gen5VectorObservationAnalysis.Analyze(request.Program, wave32, trackLaneSpills: true);
                var describe = typeof(SharpEmu.ShaderCompiler.Ir.Gen5VectorObservationAnalysis).GetMethods(
                    System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)
                    .First(static method => method.Name == "TryDescribe" && method.GetParameters().Length == 2);
                var undescribed = request.Program.Instructions.Where(instruction =>
                    !(bool)describe.Invoke(null, [instruction, null])!).Select(instruction => instruction.Opcode).Distinct().ToArray();
                // The lane-exact plan the Metal translator uses (with SHARPEMU_MSL_UNOBSERVED_NESTED as the translator reads it).
                var lanePlan = SharpEmu.ShaderCompiler.Ir.Gen5LaneObservationAnalysis.Analyze(request.Program, wave32, trackLaneSpills: true,
                    trackWholeWave: true, nestedMasks: Environment.GetEnvironmentVariable("SHARPEMU_MSL_UNOBSERVED_NESTED") != "0");
                Console.WriteLine($"lane observation {Path.GetFileNameWithoutExtension(file)[8..24]}: plan={(lanePlan is null ? "null" : lanePlan.WriteCount.ToString())}");
                Console.WriteLine($"observation {Path.GetFileNameWithoutExtension(file)[8..24]}: plan={(plan is null ? "null" : plan.WriteCount.ToString())} undescribed=[{string.Join(",", undescribed)}]");
            }

            // SHARPEMU_CORPUS_INTERP=1: the manual-interpolation plan of each pixel record that reads per-vertex
            // values (Gen5ManualInterpolation, as ShaderPipelineCache.ResolvePerVertexInputs decides it), or the reason
            // it has none, for finding which programs fall back to the mesh or flat path and why.
            if (Environment.GetEnvironmentVariable("SHARPEMU_CORPUS_INTERP") == "1" && request.Stage == SharpEmu.ShaderCompiler.Resources.ShaderStage.Pixel)
            {
                var controls = request.PixelInputCntl?.ToArray() ?? [];
                var interpolation = SharpEmu.ShaderCompiler.Gen5ManualInterpolation.Analyze(
                    request.Program, controls, request.PixelCustomInterpolationMask, request.PixelInputAddress,
                    request.PixelGuestWave32, out var interpReason);
                if (interpReason != "no per-vertex input")
                {
                    Console.WriteLine($"interp {Path.GetFileNameWithoutExtension(file)}: " +
                        $"{(interpolation is null ? "refused" : "plan")} custom=0x{request.PixelCustomInterpolationMask:X} " +
                        $"addr=0x{request.PixelInputAddress:X} interpolants={interpolation?.Interpolants.Count ?? 0} reason={interpReason}");
                }
            }

            // SHARPEMU_CORPUS_LANES=1: whether each pixel record runs fragment by fragment, a compute one keeps lane bits, or why it needs its wave.
            if (Environment.GetEnvironmentVariable("SHARPEMU_CORPUS_LANES") == "1" &&
                request.Stage is SharpEmu.ShaderCompiler.Resources.ShaderStage.Pixel or SharpEmu.ShaderCompiler.Resources.ShaderStage.Compute)
            {
                Console.WriteLine($"lanes {Path.GetFileNameWithoutExtension(file)} 0x{request.Hash:X16}: " +
                    (shader.RunsSingleLanes ? "single" : shader.MasksHoldLaneBits ? "bits" : $"wave: {shader.WaveLanesReason ?? "not analysed"}"));
            }

            // SHARPEMU_CORPUS_MSL_OUT=<dir>: each record's translated MSL, for reading a program's code.
            if (Environment.GetEnvironmentVariable("SHARPEMU_CORPUS_MSL_OUT") is { Length: > 0 } mslDirectory)
            {
                Directory.CreateDirectory(mslDirectory);
                File.WriteAllText(Path.Combine(mslDirectory, Path.GetFileNameWithoutExtension(file) + ".metal"), shader.Source);
            }

            // SHARPEMU_CORPUS_PLAN_OUT=<dir>: each record's image plan - class, first use and descriptor source - for
            // telling a table-selected image the planner bound directly from one it selects at run time.
            if (Environment.GetEnvironmentVariable("SHARPEMU_CORPUS_PLAN_OUT") is { Length: > 0 } planDirectory)
            {
                Directory.CreateDirectory(planDirectory);
                var info = request.Resources.Info;
                var ownPixel = SharpEmu.ShaderCompiler.Ir.Gen5OwnPixelImageAnalysis.RasterOrderedImages(request);
                File.WriteAllLines(Path.Combine(planDirectory, Path.GetFileNameWithoutExtension(file) + ".txt"),
                    info.Images.Select((image, index) =>
                        $"image {index} pc=0x{image.FirstUsePc:X} class={image.ResourceClass} numeric={image.NumericClass} own_pixel={ownPixel[index]} " +
                        $"dim={image.Dimension} bindless={image.BindlessSlot} root={image.IndirectRoot} source={image.Source} " +
                        $"indirect=[{string.Join(",", image.IndirectResources)}] search={image.IndirectSearchIterations}")
                    .Concat(info.Buffers.Select((buffer, index) =>
                        $"buffer {index} pc=0x{buffer.FirstUsePc:X} source={buffer.Source} read={buffer.Read} written={buffer.Written} " +
                        $"formatted={buffer.Formatted} extent=0x{buffer.MaxByteExtent:X}")));
            }

            return !metal || TryCompileMsl(shader, out error);
        }
        catch (Exception exception)
        {
            error = $"{exception.GetType().Name}: {exception.Message}";
            return false;
        }
    }

    private static bool TryCompileMsl(Gen5MslShader shader, out string error)
    {
        error = string.Empty;
        var source = Path.Combine(Path.GetTempPath(), $"sharpemu-corpus-{Environment.ProcessId}.metal");
        File.WriteAllText(source, shader.Source);
        try
        {
            // The options the render host compiles with: fast math off, MSL 3.2, 4.0 for per-vertex pixel inputs.
            var standard = shader.UsesPerVertexInputs ? "metal4.0" : "metal3.2";
            var start = new ProcessStartInfo("xcrun")
            {
                RedirectStandardError = true,
                RedirectStandardOutput = true,
            };
            foreach (var argument in new[] { "-sdk", "macosx", "metal", $"-std={standard}", "-fno-fast-math", "-c", source, "-o", "/dev/null" })
            {
                start.ArgumentList.Add(argument);
            }

            using var process = Process.Start(start) ?? throw new InvalidOperationException("xcrun did not start");
            var output = process.StandardError.ReadToEndAsync();
            process.StandardOutput.ReadToEnd();
            process.WaitForExit();
            if (process.ExitCode == 0)
            {
                return true;
            }

            var text = output.Result.Split('\n');
            var first = text.FirstOrDefault(line => line.Contains("error:", StringComparison.Ordinal)) ?? text.FirstOrDefault() ?? "unknown error";
            error = "MSL: " + MslLocation().Replace(first, string.Empty);
            return false;
        }
        finally
        {
            File.Delete(source);
        }
    }

    // Keeps the failure class and drops what varies per program: addresses, pcs, register numbers, counts.
    // The opcode stays, since it is the gap.
    private static string Normalize(string message)
    {
        var line = message.Split('\n', 2)[0].Trim();
        line = Hex().Replace(line, "0x#");
        line = Register().Replace(line, "$1#");
        line = Range().Replace(line, "[#:#]");
        line = Number().Replace(line, "#");
        return line;
    }

    [GeneratedRegex(@"^.*?\.metal:\d+:\d+: ")]
    private static partial Regex MslLocation();

    [GeneratedRegex(@"0x[0-9A-Fa-f]+")]
    private static partial Regex Hex();

    [GeneratedRegex(@"\b(v|s|ttmp|attr)\d+\b")]
    private static partial Regex Register();

    [GeneratedRegex(@"\[\d+:\d+\]")]
    private static partial Regex Range();

    [GeneratedRegex(@"\b\d+\b")]
    private static partial Regex Number();
}
