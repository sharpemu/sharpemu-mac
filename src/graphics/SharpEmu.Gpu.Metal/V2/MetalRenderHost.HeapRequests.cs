// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.VideoOut;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// Heap views grow on demand (upstream 458c18e18, VulkanVideoPresenter.ResolveRequestedRecords): a shader that reads a
// record past its view raises the request word of the view's first element to the record count it needs and sets the
// request flag (Gen5MslTranslator.ReportHeapRecordRequest). With the marks of completed submissions the host reads the
// words of the views it holds, and the next view of that program view (BindlessHeapDescriptor.Demand) holds that many
// records (BindlessHeapViewTable.Request). The words start over once read: a shader that still reads past its view
// between the read and the clear reports again at its next draw. Worker only, as every heap field.
internal sealed partial class MetalRenderHost
{
    // Tests set it; SHARPEMU_MSL_HEAP_REQUESTS=0 turns off both the shaders' reports and this.
    internal bool HeapRequestsEnabled { get; set; } = Gen5MslTranslator.HeapRequestsEnabled;

    private int _heapRequestReports;

    // Report counters (worker): views whose program asked for more records, and asks from a view no demand names (an
    // immediate or placeholder view: BindlessHeapViewTable.Request keeps nothing for demand 0, so nothing grows).
    internal long HeapViewRequests;
    internal long HeapViewRequestsUnattributed;

    private void ResolveRequestedRecords()
    {
        var feedback = FeedbackWords;
        if (Volatile.Read(ref feedback[(int)BindlessHeap.RequestFlagWord]) == 0)
        {
            return;
        }

        Volatile.Write(ref feedback[(int)BindlessHeap.RequestFlagWord], 0);
        if (!HeapRequestsEnabled)
        {
            return;
        }

        for (var table = 0; table < 2; table++)
        {
            var views = table == 0 ? _heapImageViews : _heapSamplerViews;
            var baseWord = (int)(table == 0 ? BindlessHeap.ImageRequestWordBase : BindlessHeap.SamplerRequestWordBase);
            foreach (var region in views.Regions)
            {
                var word = baseWord + (int)region.View.First;
                var records = Volatile.Read(ref feedback[word]);
                if (records == 0)
                {
                    continue;
                }

                Volatile.Write(ref feedback[word], 0);
                // A pointer past the table's V# reads zero, so a view of pointers holds every record it can lead to.
                if (region.Heap.PointeeOffset is not null)
                {
                    continue;
                }

                if (region.Demand == 0)
                {
                    HeapViewRequestsUnattributed++;
                    continue;
                }

                views.Request(region.Demand, records);
                HeapViewRequests++;
                if (_heapRequestReports++ < 32)
                {
                    Console.Error.WriteLine(
                        $"[METAL-V2][INFO] Heap view grows on demand: view=0x{region.Demand:X16} heap=0x{region.Heap.Base:X16} " +
                        $"records={region.View.Records}->{records}");
                }
            }
        }
    }

    // What the shaders asked for through a run's first element is not the next view's to inherit.
    private void ClearHeapRequest(BindlessHeapViewTable.Region region)
    {
        var baseWord = region.Heap.Sampler ? BindlessHeap.SamplerRequestWordBase : BindlessHeap.ImageRequestWordBase;
        Volatile.Write(ref FeedbackWords[(int)(baseWord + region.View.First)], 0);
    }

    private readonly long[] _heapReported = new long[15];

    // The heap counters since the last report (upstream's TakeHeapReport, [PERF][SLICES] heap=...). The worker counts;
    // the report reads totals and keeps the last ones it printed, so nothing is reset across threads.
    internal string TakeHeapReport()
    {
        Span<long> totals =
        [
            Volatile.Read(ref HeapMarked), Volatile.Read(ref HeapResolved), Volatile.Read(ref HeapUnbacked),
            Volatile.Read(ref HeapRejected), Volatile.Read(ref HeapInvalid), Volatile.Read(ref HeapViewMismatch),
            Volatile.Read(ref HeapUnsupported), Volatile.Read(ref HeapWrittenEntries), Volatile.Read(ref HeapWrittenDeferred),
            Volatile.Read(ref HeapWrittenDropped), Volatile.Read(ref HeapRescans), Volatile.Read(ref HeapRescanChanged),
            Volatile.Read(ref HeapScanGpuDirty), Volatile.Read(ref HeapViewRequests),
            Volatile.Read(ref HeapViewRequestsUnattributed),
        ];
        Span<long> delta = stackalloc long[totals.Length];
        for (var index = 0; index < totals.Length; index++)
        {
            delta[index] = totals[index] - _heapReported[index];
            _heapReported[index] = totals[index];
        }

        return FormattableString.Invariant(
            $"heap=marked:{delta[0]},resolved:{delta[1]},unbacked:{delta[2]},rejected:{delta[3]},invalid:{delta[4]},view:{delta[5]},") +
            FormattableString.Invariant(
            $"unsupported:{delta[6]},written:{delta[7]},written_deferred:{delta[8]},written_dropped:{delta[9]},fresh:{delta[10]},") +
            FormattableString.Invariant($"fresh_changed:{delta[11]},gpu_dirty:{delta[12]},grown:{delta[13]},grown_unattributed:{delta[14]}");
    }
}
