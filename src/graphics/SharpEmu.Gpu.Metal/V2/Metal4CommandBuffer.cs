// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>A step of a <see cref="Metal4CommandBuffer"/>, in the order the queue takes them.</summary>
internal readonly record struct Metal4Part(
    Metal4PartKind Kind, nint Handle, ulong Value = 0, Metal4Commands? Commands = null, Metal4Mappings? Mappings = null);

/// <summary>Tiles of a heap that a sparse texture gains or loses in one step.</summary>
internal sealed record Metal4Mappings(nint Heap, MetalSparseMapping[] Operations);

internal enum Metal4PartKind
{
    /// <summary>An MTL4CommandBuffer.</summary>
    Commands,

    /// <summary>An MTLCommandBuffer of the classic queue. It waits for the value of the recording's own event and signals the next.</summary>
    Classic,

    /// <summary>Tile mappings of a sparse texture. The queue makes them once the work before them is over.</summary>
    Mappings,
    Signal,
    Wait,
}

/// <summary>
/// One submission in Metal 4: what <see cref="MetalCommandBuffer"/> promises, from an API whose command buffers only hold
/// commands. Events are the queue's there, so one in the middle ends the native command buffer before it and starts
/// another behind it. Nothing reaches the queue before <see cref="Commit"/>.
/// </summary>
internal sealed unsafe class Metal4CommandBuffer
{
    // MTLCommandBufferStatus.
    private const nuint StatusNotEnqueued = 0;
    private const nuint StatusCommitted = 2;

    private readonly Metal4Queue _queue;
    private Metal4Recording? _recording;
    private nint _open;
    private nint _openClassic;
    private nint _drawable;
    private nint _label;
    private int _running;
    private nuint _status;
    private nint _error;
    private long _errorCode;
    private double _start;
    private double _end;
    private bool _reports;
    private (nint Event, ulong Value) _lastSignal;

    public Metal4CommandBuffer(Metal4Queue queue, Metal4Recording recording)
    {
        _queue = queue;
        _recording = recording;
    }

    // One that is dropped without a commit still has its recording, and what that keeps alive; one that failed, its error.
    ~Metal4CommandBuffer()
    {
        if (_status == StatusNotEnqueued && _recording is { } recording)
        {
            Abandon(recording);
        }

        if (_error != 0)
        {
            MetalNative.SendVoid(_error, Sel.Release);
        }
    }

    private void Abandon(Metal4Recording recording)
    {
        recording.Encoder.Abandon();
        if (_open != 0)
        {
            MetalNative.SendVoid(_open, Sel.End);
        }

        foreach (var part in recording.Parts)
        {
            if (part.Kind == Metal4PartKind.Classic)
            {
                MetalNative.SendVoid(part.Handle, Sel.Release);
            }

            if (part.Commands is { } commands)
            {
                _queue.ReturnCommands(commands);
            }
        }

        ReleaseDrawable();
        _queue.Recycle(recording);
    }

    private void ReleaseDrawable()
    {
        if (_drawable != 0)
        {
            MetalNative.SendVoid(_drawable, Sel.Release);
            _drawable = 0;
        }
    }

    private Metal4Recording Recording => _status == StatusNotEnqueued
        ? _recording!
        : throw GpuFatal.Fatal("A Metal 4 command buffer was recorded into after its commit.");

    // The native command buffer that takes commands now.
    private nint Open()
    {
        if (_open == 0)
        {
            CloseClassic();
            var recording = Recording;
            var commands = _queue.TakeCommands();
            _open = commands.Handle;
            recording.Parts.Add(new Metal4Part(Metal4PartKind.Commands, _open, Commands: commands));
            lock (MetalResidencySets.Gate)
            {
                foreach (var set in Recording.ResidencySets)
                {
                    MetalNative.SendVoid(_open, Sel.UseResidencySet, set);
                }
            }

            if (_label != 0)
            {
                MetalNative.SendVoid(_open, Sel.SetLabel, _label);
            }
        }

        return _open;
    }

    private void Close()
    {
        if (_open != 0)
        {
            MetalNative.SendVoid(_open, Sel.End);
            _open = 0;
        }

        CloseClassic();
    }

    private void CloseClassic()
    {
        if (_openClassic != 0)
        {
            var part = Recording.Parts[^1];
            MetalV2Native.SendEventValue(_openClassic, Sel.EncodeSignal, Recording.Order, part.Value + 1);
            _openClassic = 0;
        }
    }

    /// <summary>
    /// A command buffer of the classic API whose work runs in this one's order: for the few passes Metal 4 has no form of.
    /// It costs two waits between queues.
    /// </summary>
    public MetalCommandBuffer ClassicPart()
    {
        if (_openClassic == 0)
        {
            Close();
            var classic = MetalNative.Send(_queue.ClassicQueue(), Sel.NewClassicCommandBuffer);
            if (classic == 0)
            {
                throw GpuFatal.Fatal("A classic command buffer could not be made for a Metal 4 one.");
            }

            MetalNative.SendVoid(classic, Sel.Retain);
            lock (MetalResidencySets.Gate)
            {
                foreach (var set in Recording.ResidencySets)
                {
                    MetalNative.SendVoid(classic, Sel.UseResidencySet, set);
                }
            }

            var value = Recording.NextOrder();
            MetalV2Native.SendEventValue(classic, Sel.EncodeWait, Recording.Order, value);
            Recording.Parts.Add(new Metal4Part(Metal4PartKind.Classic, classic, value));
            _openClassic = classic;
        }

        return new MetalCommandBuffer(_openClassic);
    }

    /// <summary>Has the queue change what heap tiles a sparse texture has, between the work before and the work after.</summary>
    public void UpdateTextureMappings(nint texture, nint heap, ReadOnlySpan<MetalSparseMapping> operations)
    {
        Close();
        var recording = Recording;
        recording.Name(texture, Metal4ResourceKind.Texture);
        recording.Name(heap, Metal4ResourceKind.Resident);
        recording.Parts.Add(new Metal4Part(
            Metal4PartKind.Mappings, texture, recording.NextOrder(), Mappings: new Metal4Mappings(heap, operations.ToArray())));
    }

    /// <summary>A compute encoder. Metal 4 has one kind for dispatches and copies; a serial one runs them in turn.</summary>
    public MetalEncoder ComputeEncoder(bool serial, MetalTimestamps times = default)
    {
        var encoder = Recording.Encoder;
        var commands = Open();
        encoder.Begin(commands, MetalNative.Send(commands, Sel.ComputeEncoder), render: false, serial, times);
        return new MetalEncoder(encoder);
    }

    /// <summary>A render encoder of an MTL4RenderPassDescriptor, or of an MTLRenderPassDescriptor that is read into one.</summary>
    public MetalEncoder RenderEncoder(nint descriptor, MetalTimestamps times)
    {
        var modern = Metal4RenderPass.From(descriptor);
        Metal4RenderPass.Name(modern, Recording);
        var encoder = Recording.Encoder;
        var commands = Open();
        encoder.Begin(commands, MetalNative.Send(commands, Sel.RenderEncoder, modern), render: true, serial: false, times);
        if (modern != descriptor)
        {
            MetalNative.SendVoid(modern, Sel.Release);
        }

        return new MetalEncoder(encoder);
    }

    /// <summary>A MetalFX scaler encodes itself, with encoders of its own.</summary>
    public void EncodeScaler(nint scaler, nint fence, ReadOnlySpan<nint> textures)
    {
        var recording = Recording;
        recording.Name(scaler, Metal4ResourceKind.State);
        recording.Name(fence, Metal4ResourceKind.State);
        foreach (var texture in textures)
        {
            if (texture != 0)
            {
                recording.Name(texture, Metal4ResourceKind.Resident);
            }
        }

        MetalNative.SendVoid(scaler, MetalFxNative.SelEncode, Open());
    }

    public void SignalEvent(nint @event, ulong value)
    {
        Close();
        Recording.Name(@event, Metal4ResourceKind.State);
        Recording.Parts.Add(new Metal4Part(Metal4PartKind.Signal, @event, value));
    }

    public void WaitForEvent(nint @event, ulong value)
    {
        Close();
        Recording.Name(@event, Metal4ResourceKind.State);
        Recording.Parts.Add(new Metal4Part(Metal4PartKind.Wait, @event, value));
    }

    /// <summary>
    /// Shows the drawable once everything recorded has run. It is kept only until then: the layer hands it out again when
    /// nobody holds it.
    /// </summary>
    public void PresentDrawable(nint drawable)
    {
        _ = Recording;
        MetalNative.SendVoid(drawable, Sel.Retain);
        _drawable = drawable;
    }

    /// <summary>
    /// Has the command buffer use the set, whose contents are read at the commit. Asked for before any work, it costs
    /// next to nothing; the parts already recorded by then can only get it from the queue, for the length of the commit.
    /// </summary>
    public void UseResidencySet(nint set)
    {
        var recording = Recording;
        recording.Name(set, Metal4ResourceKind.State);
        recording.ResidencySets.Add(set);
        if (recording.Parts.Count > (_open != 0 || _openClassic != 0 ? 1 : 0))
        {
            recording.LateResidencySets.Add(set);
        }

        if (_open != 0)
        {
            MetalNative.SendVoid(_open, Sel.UseResidencySet, set);
        }

        // The classic ones take it until their commit, which is this one's.
        foreach (var part in recording.Parts)
        {
            if (part.Kind == Metal4PartKind.Classic)
            {
                MetalNative.SendVoid(part.Handle, Sel.UseResidencySet, set);
            }
        }
    }

    /// <summary>Has <see cref="MetalCompletionSignal"/> told once this command buffer is done.</summary>
    public void SignalCompletion() => _reports = true;

    public void SetLabel(nint label)
    {
        _label = label;
        Recording.Name(label, Metal4ResourceKind.State);
        if (_open != 0)
        {
            MetalNative.SendVoid(_open, Sel.SetLabel, label);
        }
    }

    public void Commit()
    {
        var recording = Recording;
        Close();
        var parts = recording.Parts;
        // Something has to report the end, and what the queue does last by itself has to be over by then.
        if (!parts.Exists(IsWork) || parts[^1].Kind is Metal4PartKind.Wait or Metal4PartKind.Mappings)
        {
            Open();
            Close();
        }

        // One more than the parts that report: the recording is this loop's too.
        _running = 1;
        foreach (var part in parts)
        {
            _running += IsWork(part) ? 1 : 0;
        }

        _lastSignal = parts[^1].Kind == Metal4PartKind.Signal ? (parts[^1].Handle, parts[^1].Value) : default;
        Volatile.Write(ref _status, StatusCommitted);
        GC.SuppressFinalize(this);
        var queue = _queue.Handle;
        lock (_queue.CommitGate)
        {
            _queue.Resources.Publish();
            if (_drawable != 0)
            {
                MetalNative.SendVoid(queue, Sel.WaitForDrawable, _drawable);
            }

            foreach (var set in recording.LateResidencySets)
            {
                MetalNative.SendVoid(queue, Sel.AddResidencySet, set);
            }

            foreach (var part in parts)
            {
                CommitPart(queue, recording, part);
            }

            foreach (var set in recording.LateResidencySets)
            {
                MetalNative.SendVoid(queue, Sel.RemoveResidencySet, set);
            }

            if (_drawable != 0)
            {
                MetalNative.SendVoid(queue, Sel.SignalDrawable, _drawable);
                MetalNative.SendVoid(_drawable, Sel.Present);
            }
        }

        PartFinished(0);
    }

    private static bool IsWork(Metal4Part part) => part.Kind is Metal4PartKind.Commands or Metal4PartKind.Classic;

    private void CommitPart(nint queue, Metal4Recording recording, Metal4Part part)
    {
        switch (part.Kind)
        {
            case Metal4PartKind.Commands:
                var commands = part.Handle;
                // An options object reports the first commit it is given to only.
                var options = MetalNative.Send(Sel.CommitOptions, Sel.New);
                MetalNative.SendVoid(options, Sel.AddFeedbackHandler, Metal4Feedback.Lend(this, part.Commands));
                Metal4Native.SendCommit(queue, Sel.Commit, &commands, 1, options);
                MetalNative.SendVoid(options, Sel.Release);
                break;
            case Metal4PartKind.Classic:
                MetalV2Native.SendEventValue(queue, Sel.Signal, recording.Order, part.Value);
                MetalNative.SendVoid(part.Handle, Sel.AddCompletedHandler, Metal4Feedback.Lend(this));
                MetalNative.SendVoid(part.Handle, Sel.CommitClassic);
                MetalV2Native.SendEventValue(queue, Sel.Wait, recording.Order, part.Value + 1);
                break;
            case Metal4PartKind.Mappings:
                // No barrier of an encoder holds the update back, so the queue waits for its own earlier work first. The
                // encoders after it do so for the update themselves.
                MetalV2Native.SendEventValue(queue, Sel.Signal, recording.Order, part.Value);
                MetalV2Native.SendEventValue(queue, Sel.Wait, recording.Order, part.Value);
                fixed (MetalSparseMapping* operations = part.Mappings!.Operations)
                {
                    Metal4Native.SendUpdateTextureMappings(
                        queue, Sel.UpdateTextureMappings, part.Handle, part.Mappings.Heap, operations,
                        (nuint)part.Mappings.Operations.Length);
                }

                break;
            case Metal4PartKind.Signal:
                MetalV2Native.SendEventValue(queue, Sel.Signal, part.Handle, part.Value);
                break;
            case Metal4PartKind.Wait:
                MetalV2Native.SendEventValue(queue, Sel.Wait, part.Handle, part.Value);
                break;
        }
    }

    /// <summary>
    /// The GPU is done with a part: <paramref name="outcome"/> is its MTL4CommitFeedback or, for a classic part, its
    /// MTLCommandBuffer, which name what is read here alike. Zero: <see cref="Commit"/> is done with its own.
    /// <paramref name="commands"/> go back at once, for the next part anyone records.
    /// </summary>
    internal void PartFinished(nint outcome, Metal4Commands? commands = null)
    {
        if (commands is not null)
        {
            _queue.ReturnCommands(commands);
        }

        lock (this)
        {
            if (outcome != 0)
            {
                var start = MetalNative.SendDouble(outcome, Sel.GpuStartTime);
                _start = _start == 0 ? start : Math.Min(_start, start);
                _end = Math.Max(_end, MetalNative.SendDouble(outcome, Sel.GpuEndTime));
                var error = MetalNative.Send(outcome, Sel.Error);
                if (error != 0 && _error == 0)
                {
                    MetalNative.SendVoid(error, Sel.Retain);
                    _error = error;
                    _errorCode = ClassicErrorCode(error);
                    GC.ReRegisterForFinalize(this);
                }
            }

            if (--_running != 0)
            {
                return;
            }
        }

        AwaitLastSignal();
        var recording = _recording!;
        _recording = null;
        foreach (var part in recording.Parts)
        {
            if (part.Kind == Metal4PartKind.Classic)
            {
                MetalNative.SendVoid(part.Handle, Sel.Release);
            }
        }

        ReleaseDrawable();
        // Whoever waits for this may take away what the work read, so that is let go of first.
        recording.ReleaseUses();
        lock (this)
        {
            Volatile.Write(ref _status, _error == 0 ? MetalCommandBuffer.StatusCompleted : MetalCommandBuffer.StatusError);
            Monitor.PulseAll(this);
        }

        if (_reports)
        {
            MetalCompletionSignal.Notify(new MetalCommandBuffer(this));
        }

        _queue.Recycle(recording);
    }

    // A classic command buffer completes after the events it signals. The queue signals one that comes last on its own,
    // which a few microseconds separate from the report of the work before it.
    private void AwaitLastSignal()
    {
        var (@event, value) = _lastSignal;
        if (@event == 0 || !MetalNative.SendBool(@event, Sel.RespondsTo, Sel.SignaledValue))
        {
            return;
        }

        var wait = new SpinWait();
        var began = Environment.TickCount64;
        while (MetalV2Native.SendValue64(@event, Sel.SignaledValue) < value)
        {
            wait.SpinOnce();
            if (Environment.TickCount64 - began > 2000)
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][ERROR] A Metal 4 submission finished without the event signal behind it (value {value}).");
                return;
            }
        }
    }

    // The host acts on MTLCommandBufferError codes; the Metal 4 queue numbers the same causes differently.
    private static long ClassicErrorCode(nint error)
    {
        var code = (long)MetalNative.Send(error, Sel.Code);
        if (MetalNative.ReadNsString(MetalNative.Send(error, Sel.Domain)) is not "MTL4CommandQueueErrorDomain")
        {
            return code;
        }

        return code switch
        {
            1 => 2, // timeout
            2 => 7, // not permitted
            3 => 8, // out of memory
            5 => 4, // access revoked
            _ => 1, // internal
        };
    }

    public void WaitUntilCompleted()
    {
        lock (this)
        {
            if (Status() == StatusNotEnqueued)
            {
                throw GpuFatal.Fatal("A Metal 4 command buffer was waited for before its commit.");
            }

            while (Status() < MetalCommandBuffer.StatusCompleted)
            {
                Monitor.Wait(this);
            }
        }
    }

    public nuint Status() => Volatile.Read(ref _status);

    public nint Error() => _error;

    public long ErrorCode() => _errorCode;

    public double GpuStartTime() => _start;

    public double GpuEndTime() => _end;

    private static class Sel
    {
        public static readonly nint CommitOptions = MetalNative.Class("MTL4CommitOptions");
        public static readonly nint New = MetalNative.Selector("new");
        public static readonly nint Retain = MetalNative.Selector("retain");
        public static readonly nint Release = MetalNative.Selector("release");
        public static readonly nint RespondsTo = MetalNative.Selector("respondsToSelector:");
        public static readonly nint End = MetalNative.Selector("endCommandBuffer");
        public static readonly nint UseResidencySet = MetalNative.Selector("useResidencySet:");
        public static readonly nint AddResidencySet = MetalNative.Selector("addResidencySet:");
        public static readonly nint RemoveResidencySet = MetalNative.Selector("removeResidencySet:");
        public static readonly nint SetLabel = MetalNative.Selector("setLabel:");
        public static readonly nint NewClassicCommandBuffer = MetalNative.Selector("commandBuffer");
        public static readonly nint EncodeSignal = MetalNative.Selector("encodeSignalEvent:value:");
        public static readonly nint EncodeWait = MetalNative.Selector("encodeWaitForEvent:value:");
        public static readonly nint ComputeEncoder = MetalNative.Selector("computeCommandEncoder");
        public static readonly nint RenderEncoder = MetalNative.Selector("renderCommandEncoderWithDescriptor:");
        public static readonly nint AddFeedbackHandler = MetalNative.Selector("addFeedbackHandler:");
        public static readonly nint Commit = MetalNative.Selector("commit:count:options:");
        public static readonly nint AddCompletedHandler = MetalNative.Selector("addCompletedHandler:");
        public static readonly nint CommitClassic = MetalNative.Selector("commit");
        public static readonly nint UpdateTextureMappings = MetalNative.Selector("updateTextureMappings:heap:operations:count:");
        public static readonly nint Signal = MetalNative.Selector("signalEvent:value:");
        public static readonly nint Wait = MetalNative.Selector("waitForEvent:value:");
        public static readonly nint SignaledValue = MetalNative.Selector("signaledValue");
        public static readonly nint WaitForDrawable = MetalNative.Selector("waitForDrawable:");
        public static readonly nint SignalDrawable = MetalNative.Selector("signalDrawable:");
        public static readonly nint Present = MetalNative.Selector("present");
        public static readonly nint GpuStartTime = MetalNative.Selector("GPUStartTime");
        public static readonly nint GpuEndTime = MetalNative.Selector("GPUEndTime");
        public static readonly nint Error = MetalNative.Selector("error");
        public static readonly nint Code = MetalNative.Selector("code");
        public static readonly nint Domain = MetalNative.Selector("domain");
    }
}
