// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.ShaderCompiler.Metal;

// The bindless heap accesses of a program with many of them, out of line. An access finds its record's element, reports a
// record past the view, marks the element and, for a load, reads the texel through each of the three numeric classes an
// element can have. Inline that is about 7,000 characters of MSL a load, and Metal compiles every copy: a kernel of 200
// loads took 2.6 s for its library and 2.7 s for its pipeline on an M4, and 0.7 s and 0.5 s with the same code in one
// function that is called. On the GPU the two take the same time from about 30 accesses on; a call costs a few percent
// in a program of eight. A program with few accesses keeps them inline, where nothing is paid for a call
// (Gen5MslCodegenOptions.HeapHelperThreshold).
public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        private const string HeapRecordFunction = "sharpemu_heap_record";
        private const string HeapMarkFunction = "sharpemu_heap_mark";
        private const string HeapLoadFunction = "sharpemu_heap_load";
        private const string HeapFunctionElement = "sharpemu_heap_element";
        private const string HeapFunctionAddress = "sharpemu_heap_address";
        private const string OutOfLine = "__attribute__((noinline)) static";

        // Registers of a load function: the address dwords, then the data dwords.
        private const uint HeapFunctionAddressDwords = 4;
        private const uint HeapFunctionDataDwords = 4;

        private bool _usesHeapRecordFunction;
        private bool _usesHeapMarkFunction;

        // The body of each load function, by its text: accesses that need the same code share one.
        private readonly Dictionary<string, string> _heapLoadFunctions = new(StringComparer.Ordinal);

        private bool? _heapOutOfLine;

        // While the body of a load function is emitted: it marks its element in place, not by another call.
        private bool _insideHeapFunction;

        // A pixel program: its feedback takes no atomics (Gen5MslCodegenOptions.PerPixelHeapReads).
        private bool ReadsHeapPerPixel => _stage == Gen5MslStage.Pixel && _options.PerPixelHeapReads;

        private bool HeapOutOfLine => _heapOutOfLine ??= _options.HeapHelperThreshold > 0 &&
            !(ReadsHeapPerPixel && _request.PixelPerPixelSampleInputs) &&
            _request.HeapImageByMemoryIndex.Count + _request.HeapSamplerByMemoryIndex.Count +
            _request.CallRecordImageByMemoryIndex.Count >= _options.HeapHelperThreshold;

        private static string HeapFeedback => $"{ResourcesName}.{Gen5MslArgumentLayout.HeapFeedbackName}";

        // This lane's EXEC as an argument.
        private string ExecArgument => _execKnownFull ? "true" : "exec";

        // NewHeapRecordIndex as a call: the view's two words are read here, where the program has them.
        private string HeapRecordCall(string offset, uint viewDword, bool sampler)
        {
            _usesHeapRecordFunction = true;
            var requestBase = HeapLiteral(sampler ? BindlessHeap.SamplerRequestWordBase : BindlessHeap.ImageRequestWordBase);
            return Temp("uint",
                $"{HeapRecordFunction}({HeapFeedback}, {offset}, {ShaderDataDword(viewDword)}, {ShaderDataDword(viewDword + 1)}, " +
                $"{requestBase}, {ExecArgument})");
        }

        private void EmitHeapMarkCall(int slot, string index)
        {
            _usesHeapMarkFunction = true;
            Line($"{HeapMarkFunction}({HeapFeedback}, {HeapLiteral((uint)slot * BindlessHeap.FeedbackWordsPerArray)}, {index}, {ExecArgument});");
        }

        // A load or size query of a heap or call record element as a call: the function reads the element of its element
        // argument through the numeric class it has and returns the data dwords the instruction writes, which are stored
        // here. Its body is what emitClasses emits for the instruction, over registers of the function.
        private bool TryEmitHeapLoadCall(
            Gen5ShaderInstruction instruction,
            Gen5ImageControl image,
            string element,
            Func<Gen5ImageControl, string, bool> emitClasses)
        {
            // A D16 load packs the components its mask names; any other load is given all four, so loads that differ only
            // in their mask share a function.
            var inside = image with
            {
                VectorAddress = 0,
                AddressRegisters = [0, 1, 2, 3],
                VectorData = HeapFunctionAddressDwords,
                Dmask = image.D16 ? image.Dmask : 0xFu,
                A16 = false,
            };
            if (!TryCaptureHeapFunction(() => emitClasses(inside, HeapFunctionElement), out var body))
            {
                return false;
            }

            if (!_heapLoadFunctions.TryGetValue(body, out var function))
            {
                function = $"{HeapLoadFunction}_{_heapLoadFunctions.Count.ToString(CultureInfo.InvariantCulture)}";
                _heapLoadFunctions.Add(body, function);
            }

            // Only the address dwords the instruction has are read; the program may not declare the registers after them.
            var address = Enumerable.Range(0, (int)HeapFunctionAddressDwords)
                .Select(dword => body.Contains($"v[{dword}]", StringComparison.Ordinal) ? ImageIntegerAddress(image, dword) : "0u");
            var data = Temp("uint4", $"{function}({ResourcesName}, {element}, uint4({string.Join(", ", address)}), {ExecArgument})");
            var register = image.VectorData;
            for (var component = 0; component < 4; component++)
            {
                if (image.D16)
                {
                    if (component * 2 < System.Numerics.BitOperations.PopCount(image.Dmask & 0xFu))
                    {
                        StoreVector(register++, $"{data}[{component}]");
                    }
                }
                else if ((image.Dmask & (1u << component)) != 0)
                {
                    StoreVector(register++, $"{data}[{component}]");
                }
            }

            return true;
        }

        // The text emit writes for the body of a function: with names of its own, EXEC an argument, and none of the
        // marks and indexes kept for the block around the call, which are as they were afterwards.
        private bool TryCaptureHeapFunction(Func<bool> emit, out string text)
        {
            var (nextTemp, execKnownFull, unobserved, execSerial) = (_nextTemp, _execKnownFull, _unobservedAluWrites, _heapExecSerial);
            var marks = _heapMarks.ToArray();
            var records = _heapRecordIndexes.ToArray();
            var classes = _heapClassIndexes.ToArray();
            var scopes = _heapScopes.ToArray();
            _nextTemp = 0;
            _execKnownFull = false;
            _unobservedAluWrites = default;
            _insideHeapFunction = true;
            try
            {
                var lines = CaptureLines(emit, out var emitted);
                text = string.Join('\n', lines);
                return emitted;
            }
            finally
            {
                _insideHeapFunction = false;
                (_nextTemp, _execKnownFull, _unobservedAluWrites, _heapExecSerial) = (nextTemp, execKnownFull, unobserved, execSerial);
                foreach (var (key, value) in marks) _heapMarks[key] = value;
                foreach (var (key, value) in records) _heapRecordIndexes[key] = value;
                foreach (var (key, value) in classes) _heapClassIndexes[key] = value;
                _heapScopes.Clear();
                _heapScopes.AddRange(scopes);
            }
        }

        // After the argument struct, which the load functions take.
        private void EmitHeapFunctions(StringBuilder source)
        {
            if (_usesHeapRecordFunction)
            {
                var elementBits = HeapLiteral((uint)HeapView.ElementBits);
                var elementMask = HeapLiteral(HeapView.ElementMask);
                var nullIndex = HeapLiteral(BindlessHeap.CallRecordNullIndex);
                source.AppendLine($"{OutOfLine} uint {HeapRecordFunction}(device atomic_uint* feedback, uint offset, uint word0, uint word1, uint request_base, bool exec)");
                source.AppendLine("{");
                source.AppendLine($"    uint stride = max(word0 >> {elementBits}, 1u);");
                source.AppendLine("    uint record = offset / stride;");
                source.AppendLine($"    bool at_field = offset - record * stride == (word1 >> {elementBits});");
                source.AppendLine($"    uint records = word1 & {elementMask};");
                source.AppendLine($"    uint first = word0 & {elementMask};");
                if (HeapRequestsEnabled)
                {
                    source.AppendLine($"    if (exec && at_field && record >= records && records != 0u && first < {HeapLiteral(BindlessHeap.Capacity)})");
                    source.AppendLine("    {");
                    source.AppendLine("        atomic_fetch_max_explicit(&feedback[request_base + first], record + 1u, memory_order_relaxed);");
                    source.AppendLine($"        atomic_fetch_or_explicit(&feedback[{HeapLiteral(BindlessHeap.RequestFlagWord)}], 1u, memory_order_relaxed);");
                    source.AppendLine("    }");
                }

                source.AppendLine($"    return at_field && record < records ? min(first + record, {nullIndex}) : {nullIndex};");
                source.AppendLine("}");
                source.AppendLine();
            }

            if (_usesHeapMarkFunction)
            {
                source.AppendLine($"{OutOfLine} void {HeapMarkFunction}(device atomic_uint* feedback, uint array, uint element, bool exec)");
                source.AppendLine("{");
                source.AppendLine("    uint word = array + (element >> 5u);");
                source.AppendLine("    uint bit = 1u << (element & 31u);");
                source.AppendLine("    if (exec && (atomic_load_explicit(&feedback[word], memory_order_relaxed) & bit) == 0u)");
                source.AppendLine("    {");
                source.AppendLine("        atomic_fetch_or_explicit(&feedback[word], bit, memory_order_relaxed);");
                source.AppendLine("    }");
                source.AppendLine("}");
                source.AppendLine();
            }

            foreach (var (body, function) in _heapLoadFunctions.OrderBy(static entry => entry.Value.Length).ThenBy(static entry => entry.Value, StringComparer.Ordinal))
            {
                source.AppendLine(
                    $"{OutOfLine} uint4 {function}(constant {Gen5MslArgumentLayout.StructName}& {ResourcesName}, uint {HeapFunctionElement}, " +
                    $"uint4 {HeapFunctionAddress}, bool exec)");
                source.AppendLine("{");
                var address = string.Join(", ", Enumerable.Range(0, (int)HeapFunctionAddressDwords).Select(static dword => $"{HeapFunctionAddress}[{dword}]"));
                source.AppendLine($"    uint v[{HeapFunctionAddressDwords + HeapFunctionDataDwords}] = {{ {address}, 0u, 0u, 0u, 0u }};");
                foreach (var line in body.Split('\n'))
                {
                    source.Append("    ").AppendLine(line);
                }

                source.AppendLine("    return uint4(v[4], v[5], v[6], v[7]);");
                source.AppendLine("}");
                source.AppendLine();
            }
        }
    }
}
