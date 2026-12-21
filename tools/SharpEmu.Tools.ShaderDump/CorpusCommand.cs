// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Text.RegularExpressions;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.ShaderCompiler;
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
        // SHARPEMU_CORPUS_PIXEL_READS=1: the corpus records no vertex/pixel link pairs, so each vertex record is also
        // translated (and compiled with --metal) once per distinct param read mask (Gen5ParameterReads) of the pixel
        // records whose input count equals its required output count: the trimmed variants a game could build.
        var pixelReads = Environment.GetEnvironmentVariable("SHARPEMU_CORPUS_PIXEL_READS") == "1" ? CollectPixelReads(files) : null;
        var variants = 0;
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

            if (pixelReads is not null && name.StartsWith("vertex-", StringComparison.Ordinal))
            {
                var required = ShaderCorpus.Load(file).Options?.RequiredVertexOutputCount ?? -1;
                foreach (var reads in pixelReads.TryGetValue(required, out var masks) ? masks : [])
                {
                    variants++;
                    var suffix = $"r{Gen5ParameterReads.LocationMask(reads):X}-{(ulong)(reads >> 64):X16}{(ulong)reads:X16}";
                    if (!TryTranslate(file, metal, out var variantError, reads, suffix))
                    {
                        failures.Add(new Failure(Normalize(variantError), $"{name} reads {Gen5ParameterReads.Describe(reads)}"));
                    }
                    else
                    {
                        succeeded++;
                    }
                }
            }
        }

        if (pixelReads is not null)
        {
            Console.WriteLine($"pixel reads: {pixelReads.Sum(pair => pair.Value.Count)} distinct masks over {pixelReads.Count} input counts; " +
                $"{variants} trimmed vertex variants translated");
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

    // Distinct param read masks of the pixel records, by input count (SHARPEMU_CORPUS_PIXEL_READS).
    private static Dictionary<int, HashSet<UInt128>> CollectPixelReads(string[] files)
    {
        var reads = new Dictionary<int, HashSet<UInt128>>();
        foreach (var file in files.Where(file => Path.GetFileName(file).StartsWith("pixel-", StringComparison.Ordinal)))
        {
            var record = ShaderCorpus.Load(file);
            if (record.Options?.PixelInfo is not { } pixel || !ShaderCorpus.TryBuildRequest(record, out var request, out _) || request is null ||
                !Gen5MslTranslator.TryCompileProgram(request, out var shader, out _) || shader.ParameterReadComponents is not { } mask)
            {
                continue;
            }

            if (!reads.TryGetValue((int)pixel.InputCount, out var masks)) reads[(int)pixel.InputCount] = masks = [];
            masks.Add(mask);
        }

        return reads;
    }

    private static bool TryTranslate(string file, bool metal, out string error, UInt128? pixelReads = null, string? variantSuffix = null)
    {
        error = string.Empty;
        try
        {
            var record = ShaderCorpus.Load(file);
            if (pixelReads is not null && record.Options is { } readOptions)
            {
                readOptions.PixelReadComponents = pixelReads;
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
            if (!ShaderCorpus.TryBuildRequest(record, out var request, out error))
            {
                return false;
            }

            if (request is null)
            {
                return true;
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
                    request.Program, controls, request.PixelCustomInterpolationMask, request.PixelInputAddress, out var interpReason);
                if (interpReason != "no per-vertex input")
                {
                    Console.WriteLine($"interp {Path.GetFileNameWithoutExtension(file)}: " +
                        $"{(interpolation is null ? "refused" : "plan")} custom=0x{request.PixelCustomInterpolationMask:X} " +
                        $"addr=0x{request.PixelInputAddress:X} interpolants={interpolation?.Interpolants.Count ?? 0} reason={interpReason}");
                }
            }

            // SHARPEMU_CORPUS_MSL_OUT=<dir>: each record's translated MSL, for reading a program's code.
            if (Environment.GetEnvironmentVariable("SHARPEMU_CORPUS_MSL_OUT") is { Length: > 0 } mslDirectory)
            {
                Directory.CreateDirectory(mslDirectory);
                File.WriteAllText(Path.Combine(mslDirectory, Path.GetFileNameWithoutExtension(file) +
                    (variantSuffix is null ? string.Empty : "-" + variantSuffix) + ".metal"), shader.Source);
            }

            // SHARPEMU_CORPUS_LIST_OUT=<dir>: each record's instructions by pc, for aiming SHARPEMU_MSL_PC_PROBE.
            if (Environment.GetEnvironmentVariable("SHARPEMU_CORPUS_LIST_OUT") is { Length: > 0 } listDirectory)
            {
                Directory.CreateDirectory(listDirectory);
                File.WriteAllLines(Path.Combine(listDirectory, Path.GetFileNameWithoutExtension(file) + ".txt"),
                    request.Program.Instructions.Select(instruction =>
                        $"{instruction.Pc:X5} [{string.Join(" ", instruction.Words.Select(word => word.ToString("X8")))}] {instruction.Opcode} {string.Join(",", instruction.Destinations)} <- " +
                        $"{string.Join(",", instruction.Sources)}{(instruction.Control is { } control ? " " + control : string.Empty)}"));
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
