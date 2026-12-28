// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using SharpEmu.Core.Cpu.Debugging;
using SharpEmu.Core.Cpu;
using SharpEmu.HLE;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.DsTrace;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.SystemUi;

using SharpEmu.Core.Cpu.Native.Platform;

namespace SharpEmu.Core.Cpu.Native;

public sealed partial class DirectExecutionBackend
{
	// The native import trampoline keeps the original guest GPR stack layout at
	// argPackPtr and stores volatile SysV-only state immediately below it.  This
	// lets the managed gateway observe AL (the variadic vector-argument count)
	// and all eight vector argument registers without changing the return-slot
	// offsets used by the guest scheduler.
	//
	// Translated code has no trampoline: the pack is then in host memory, and what
	// the guest's stack held at the call is copied behind it (CallImport). So the
	// guest's stack pointer comes from ImportStackPointer, never from argPackPtr.
	private const int ImportSavedRaxOffset = -176;
	private const int ImportSavedR10Offset = -168;
	private const int ImportSavedR11Offset = -160;
	private const int ImportSavedMxcsrOffset = -152;
	private const int ImportSavedFpuControlOffset = -148;
	private const int ImportSavedXmmOffset = -128;
	private const int ImportVectorRegisterCount = 8;
	private const ulong StackCheckGuardValue = 0xC0DEC0DECAFEBA00UL;
	private static long _canaryReturnRecoveries;

	/// <summary>The guest's rsp at the import, which is the address of the return address.</summary>
	private static unsafe ulong ImportStackPointer(nint argPackPtr) =>
		RuntimeInformation.ProcessArchitecture == Architecture.X64
			? (ulong)argPackPtr + 96uL
			: *(ulong*)(argPackPtr + ImportPackStackPointerOffset);

	private readonly object _importResultLogSampleGate = new();
	private readonly Dictionary<string, int> _importResultLogSamples = new(StringComparer.Ordinal);
	private readonly UnresolvedImportLog _unresolvedImports = new();
	private int _il2CppExceptionDiagnosticCount;

	private static unsafe ulong ImportDispatchGatewayManaged(nint backendHandle, int importIndex, nint argPackPtr, nint transferStubAddress)
	{
        *(nint*)transferStubAddress = 0;
        // One thread-static read for the whole crossing: everything the gateway keeps per host thread
        // hangs off this object. A stub left by an abandoned crossing is cleared with it.
        var threadState = GuestThreadExecution.State;
        threadState.PreparedContextTransferStub = 0;
		// The in-game system menu holds guest execution at its next import (GuestExecutionPause).
		if (GuestExecutionPause.IsEngaged)
		{
			GuestExecutionPause.WaitWhileEngaged();
		}

		try
		{
			if (!(GCHandle.FromIntPtr(backendHandle).Target is DirectExecutionBackend directExecutionBackend))
			{
				Console.Error.WriteLine(
					$"[LOADER][ERROR] ImportDispatchGatewayManaged: invalid backend handle 0x{backendHandle:X16}");
				return 18446744071562199042uL;
			}

			if (DsTrace.Hle && DsTrace.Armed)
			{
				var traced = DispatchImportWithDsTrace(directExecutionBackend, importIndex, argPackPtr);
				CompleteImportContextTransfer(threadState, transferStubAddress);
				return traced;
			}

			if (_perfHleHistogram)
			{
				var profiledHle = DispatchImportWithProfile(directExecutionBackend, importIndex, argPackPtr);
				CompleteImportContextTransfer(threadState, transferStubAddress);
				return profiledHle;
			}

			if (ImportProfile.Enabled)
			{
				var profiled = ImportProfile.Begin();
				try
				{
					var profiledResult = directExecutionBackend.DispatchImport(importIndex, argPackPtr);
					directExecutionBackend.ClearActiveImportIndex();
					CompleteImportContextTransfer(threadState, transferStubAddress);
					return profiledResult;
				}
				finally
				{
					ImportProfile.End(importIndex, profiled);
				}
			}

			// The performance overlay: which host threads run guest code, and (only while a
			// widget shows it) what each import costs. One thread-static read when off.
			SharpEmu.Libs.VideoOut.Overlay.OverlayTelemetry.NoteGuestThread();
			if (SharpEmu.Libs.VideoOut.Overlay.OverlayTelemetry.IsHleTimingActive)
			{
				// The blocked mark splits time spent in host pacing (audio) off as a wait.
				var blockedMark = SharpEmu.Libs.VideoOut.Overlay.OverlayTelemetry.HleBlockedMark;
				var started = System.Diagnostics.Stopwatch.GetTimestamp();
				var outerCall = SharpEmu.Libs.VideoOut.Overlay.OverlayTelemetry.EnterHleCall(importIndex, started);
				var timedResult = directExecutionBackend.DispatchImport(importIndex, argPackPtr);
				directExecutionBackend.ClearActiveImportIndex();
				SharpEmu.Libs.VideoOut.Overlay.OverlayTelemetry.LeaveHleCall(outerCall);
				SharpEmu.Libs.VideoOut.Overlay.OverlayTelemetry.RecordHleCall(
					importIndex, started, System.Diagnostics.Stopwatch.GetTimestamp(), blockedMark);
				CompleteImportContextTransfer(threadState, transferStubAddress);
				return timedResult;
			}

			var result = directExecutionBackend.DispatchImport(importIndex, argPackPtr);
			directExecutionBackend.ClearActiveImportIndex();
			CompleteImportContextTransfer(threadState, transferStubAddress);
			return result;
		}
		catch (Exception ex)
		{
            GuestThreadExecution.CompleteCurrentContextTransfer(false);
			SharpEmu.Libs.VideoOut.Overlay.OverlayTelemetry.LeaveHleCall(default);
			Console.Error.WriteLine(
				$"[LOADER][ERROR] ImportDispatchGatewayManaged exception: {ex.GetType().Name}: {ex.Message}");
			return 18446744071562199298uL;
		}
	}

    private static unsafe void CompleteImportContextTransfer(GuestThreadExecution.ThreadState threadState, nint transferStubAddress)
    {
        var stub = threadState.PreparedContextTransferStub;
        threadState.PreparedContextTransferStub = 0;
        // The transfer exit uses only the host stack after this publication.
        // Keep every read of the outgoing guest pack before this point.
        threadState.CompleteContextTransfer(stub != 0);
        *(nint*)transferStubAddress = stub;
    }

	// DSTRACE: times the unchanged gateway body (PERF_HLE branch, ImportProfile
	// branch or the plain dispatch) and records HLEA / HLE / CPUPT. Only reached while
	// SHARPEMU_DSTRACE's hle group is armed.
	private static unsafe ulong DispatchImportWithDsTrace(DirectExecutionBackend backend, int importIndex, nint argPackPtr)
	{
		var entries = backend._importEntries;
		if (DsHle.Count != entries.Length)
		{
			backend.RegisterDsTraceImportNames();
		}

		var data = DsTrace.ThreadData;
		var previousImport = DsTrace.CurrentImport;
		var previousRa1 = DsTrace.CurrentRa1;
		var rdi = *(ulong*)argPackPtr;
		var rsi = *(ulong*)(argPackPtr + 8);
		var rdx = *(ulong*)(argPackPtr + 16);
		var rbp = *(ulong*)(argPackPtr + 56);
		var ra1 = *(ulong*)(argPackPtr + 96);
		var tracedIndex = (uint)importIndex < (uint)entries.Length ? importIndex : -1;
		DsTrace.CurrentImport = tracedIndex;
		DsTrace.CurrentRa1 = ra1;
		DsTrace.LastOutcome = 0;
		var allowListed = DsHle.IsAllowed(tracedIndex);
		var sampleCpu = allowListed || DsHle.ShouldSampleCpu(data);
		var cpu0 = sampleCpu ? DsTrace.SelfCpuNs() : 0UL;
		var t0 = Stopwatch.GetTimestamp();
		ulong result = 0;
		try
		{
			if (_perfHleHistogram)
			{
				result = DispatchImportWithProfile(backend, importIndex, argPackPtr);
			}
			else if (ImportProfile.Enabled)
			{
				var profiled = ImportProfile.Begin();
				try
				{
					result = backend.DispatchImport(importIndex, argPackPtr);
					backend.ClearActiveImportIndex();
				}
				finally
				{
					ImportProfile.End(importIndex, profiled);
				}
			}
			else
			{
				result = backend.DispatchImport(importIndex, argPackPtr);
				backend.ClearActiveImportIndex();
			}

			return result;
		}
		finally
		{
			var t1 = Stopwatch.GetTimestamp();
			var cpu1 = sampleCpu ? DsTrace.SelfCpuNs() : 0UL;
			DsHle.Record(data, tracedIndex, t0, t1, allowListed, sampleCpu, cpu0, cpu1, rdi, rsi, rdx, ra1, rbp, result);
			DsTrace.CurrentImport = previousImport;
			DsTrace.CurrentRa1 = previousRa1;
		}
	}

	private void RegisterDsTraceImportNames()
	{
		var entries = _importEntries;
		var names = new string?[entries.Length];
		for (var i = 0; i < entries.Length; i++)
		{
			names[i] = entries[i].Export?.Name ?? entries[i].Nid;
		}
		DsHle.SetImportNames(names);
	}

	// DSTRACE: a blocking import consumed the thread's block (outcome 1, BRA).
	private static void NoteDsTraceBlockConsumed(in ImportStubEntry importStubEntry, ulong returnRip, CpuContext cpuContext, nint argPackPtr)
	{
		if (DsTrace.Hle)
		{
			DsTrace.LastOutcome = 1;
		}
		if (DsTrace.Sched && DsTrace.Armed)
		{
			DsSched.BlockingReturn(
				GuestThreadExecution.CurrentGuestThreadHandle,
				DsTrace.Intern(importStubEntry.Export?.Name ?? importStubEntry.Nid),
				returnRip,
				cpuContext[CpuRegister.Rbp],
				ImportStackPointer(argPackPtr));
		}
	}

	// The enabled gateway branch owns a balanced scope even when an export throws.
	// Disabled dispatch never enters this helper or touches profiling TLS/timestamps.
	private static ulong DispatchImportWithProfile(DirectExecutionBackend backend, int importIndex, nint argPackPtr)
	{
		var name = backend.ActiveCpuContext is not null && (uint)importIndex < (uint)backend._importEntries.Length
			? backend._importEntries[importIndex].Export?.Name ?? backend._importEntries[importIndex].Nid : null;
		// The CPU clock is read outside the timed scope, so a sampled call's wall time
		// does not carry the clock's own cost.
		var cpuStart = HleDispatchTiming.ShouldSampleCpu(_perfHleCpuEvery) ? HleDispatchTiming.ThreadCpuNs() : -1;
		var scope = HleDispatchTiming.Begin(Stopwatch.GetTimestamp());
		if (name is not null) HleDispatchTiming.NameCurrent(name);
		try
		{
			var result = backend.DispatchImport(importIndex, argPackPtr);
			backend.ClearActiveImportIndex();
			return result;
		}
		finally
		{
			var elapsed = scope.Complete(Stopwatch.GetTimestamp());
			var cpuNs = cpuStart >= 0 ? HleDispatchTiming.ThreadCpuNs() - cpuStart : -1;
			try
			{
				RecordPerfHleThreadCost(elapsed, scope.Thread, cpuNs);
				RecordPerfHleDispatchTime(elapsed);
			}
			catch (Exception diagnosticFailure) when (diagnosticFailure is System.IO.IOException or ObjectDisposedException)
			{
				// A closed profiling sink cannot replace the export result/original exception.
			}
		}
	}

	private unsafe static int TryRecoverUnresolvedSentinel(void* exceptionInfo)
	{
		EXCEPTION_RECORD* exceptionRecord = ((EXCEPTION_POINTERS*)exceptionInfo)->ExceptionRecord;
		if (exceptionRecord->ExceptionCode != 3221225477u)
		{
			return 0;
		}
		void* contextRecord = ((EXCEPTION_POINTERS*)exceptionInfo)->ContextRecord;
		ulong value = ReadCtxU64(contextRecord, 248);
		ulong value2 = (ulong)exceptionRecord->ExceptionAddress;
		if (value == StackCheckGuardValue && TryRecoverCanaryReturn(contextRecord))
		{
			return -1;
		}
		if (!IsUnresolvedSentinel(value) && !IsUnresolvedSentinel(value2))
		{
			return 0;
		}
		ulong rsp = ReadCtxU64(contextRecord, 152);
		WriteCtxU64(contextRecord, 120, 0uL);
		if (TryGetPlausibleReturnFromStack(rsp, out var returnRip, out var nextRsp))
		{
			WriteCtxU64(contextRecord, 152, nextRsp);
			WriteCtxU64(contextRecord, 248, returnRip);
			Interlocked.Increment(ref _rawSentinelRecoveries);
			return -1;
		}
		return 0;
	}

	private unsafe static bool TryRecoverCanaryReturn(void* contextRecord)
	{
		var rsp = ReadCtxU64(contextRecord, CTX_RSP);
		var interruptedReturn = ReadCtxU64(contextRecord, CTX_RBP);
		var interruptedFrame = rsp + 0x18;
		if (!IsLikelyReturnAddress(interruptedReturn) ||
			rsp < sizeof(ulong) ||
			!TryReadStackU64(interruptedFrame, out var callerRbp) ||
			!TryReadStackU64(rsp + 0x20, out var callerReturn) ||
			callerRbp <= rsp || callerRbp - rsp > 0x10000 ||
			!IsLikelyReturnAddress(callerReturn))
		{
			return false;
		}

		// The guest unwind reached this callback return one stack slot late: the
		// final pop loaded the interrupted return into rbp and ret consumed the
		// stack guard. Resume at that return with the outer frame pointer rebuilt
		// from the still-intact caller frame on the stack.
		WriteCtxU64(contextRecord, CTX_RBP, interruptedFrame);
		WriteCtxU64(contextRecord, CTX_RSP, rsp - sizeof(ulong));
		WriteCtxU64(contextRecord, CTX_RIP, interruptedReturn);
		var recoveryCount = Interlocked.Increment(ref _canaryReturnRecoveries);
		if (recoveryCount <= 4 || recoveryCount % 1000 == 0)
		{
			Console.Error.WriteLine(
				$"[LOADER][WARN] Recovered malformed canary return #{recoveryCount}: " +
				$"resume=0x{interruptedReturn:X16} rsp=0x{rsp - sizeof(ulong):X16} " +
				$"rbp=0x{interruptedFrame:X16} caller_rbp=0x{callerRbp:X16} " +
				$"caller=0x{callerReturn:X16}");
			Console.Error.Flush();
		}
		return true;
	}

	[ThreadStatic]
	private static ulong _previousProbeRegister14;

	private unsafe void TraceImportAddressProbe(CpuContext cpuContext, in ImportStubEntry importStubEntry, nint argumentPacket)
	{
		if (_mutexTraceAddress != 0) return;
		if (_probeImportReturnAddress == 0) return;
		var returnAddress = *(ulong*)(argumentPacket + 96);
		var probeFramePointer = *(ulong*)(argumentPacket + 56);
		// A guest-library wrapper can place the requested return address in its saved frame.
		var matchesCaller = probeFramePointer != 0 &&
			probeFramePointer <= ulong.MaxValue - sizeof(ulong) &&
			TryReadStackU64(probeFramePointer + sizeof(ulong), out var callerReturnAddress) &&
			callerReturnAddress == _probeImportReturnAddress;
		if (returnAddress != _probeImportReturnAddress && !matchesCaller) return;
		var savedRdi = *(ulong*)argumentPacket;
		var savedRsi = *(ulong*)(argumentPacket + 8);
		var savedRbx = *(ulong*)(argumentPacket + 48);
		var savedFramePointer = *(ulong*)(argumentPacket + 56);
		var savedR12 = *(ulong*)(argumentPacket + 64);
		var savedR13 = *(ulong*)(argumentPacket + 72);
		var savedR14 = *(ulong*)(argumentPacket + 80);
		var savedR15 = *(ulong*)(argumentPacket + 88);
		var probeSequence = Interlocked.Increment(ref _probeImportReturnAddressCount);
		// Keep each targeted register record; limit only the larger memory snapshots.
		{
			var frameValue = TryReadStackU64(savedFramePointer, out var savedRbp) ? savedRbp : 0;
			var frameReturn = TryReadStackU64(savedFramePointer + sizeof(ulong), out var savedReturn)
				? savedReturn
				: 0;
			Console.Error.WriteLine(
				$"[LOADER][TRACE] import-return-address-probe " +
				$"thread=0x{GuestThreadExecution.CurrentGuestThreadHandle:X16} " +
				$"nid={importStubEntry.Nid} ret=0x{returnAddress:X16} " +
				$"rsp=0x{ImportStackPointer(argumentPacket):X16} rbp=0x{savedFramePointer:X16} " +
				$"saved_rbp=0x{frameValue:X16} saved_ret=0x{frameReturn:X16} " +
				$"sample={probeSequence} rdi=0x{savedRdi:X16} rsi=0x{savedRsi:X16} " +
				$"rbx=0x{savedRbx:X16} r12=0x{savedR12:X16} r13=0x{savedR13:X16} " +
				$"r14=0x{savedR14:X16} r15=0x{savedR15:X16}");
			if (probeSequence == 1 || savedR14 != _previousProbeRegister14)
			{
				_previousProbeRegister14 = savedR14;
				TraceImportProbeRegion(cpuContext, probeSequence, "stack", address: ImportStackPointer(argumentPacket), length: 512);
				TraceImportProbeRegion(cpuContext, probeSequence, "r15", address: savedR15, length: 128);
				TraceImportProbePointers(cpuContext, probeSequence, savedR15);
				if (_probeImportRootAddress != 0)
					TraceImportProbeRoot(cpuContext, probeSequence);
			}
			if (probeSequence <= 2048 || (probeSequence & 65535) == 0)
			{
				// Read through the checked memory interface; a register need not contain a pointer.
				Span<byte> probeMemory = stackalloc byte[0x190];
				var readable = savedR12 <= ulong.MaxValue - (ulong)probeMemory.Length &&
					cpuContext.Memory.TryRead(savedR12, probeMemory);
				Console.Error.WriteLine(
					$"[LOADER][TRACE] import-probe-memory sample={probeSequence} " +
					$"thread=0x{GuestThreadExecution.CurrentGuestThreadHandle:X16} " +
					$"address=0x{savedR12:X16} readable={readable} " +
					$"bytes={(readable ? Convert.ToHexString(probeMemory) : string.Empty)}");
				// Capture a bounded secondary region without dereferencing guest pointers directly.
				var secondaryMemory = new byte[8192];
				var secondaryReadable = savedR13 <= ulong.MaxValue - (ulong)secondaryMemory.Length &&
					cpuContext.Memory.TryRead(savedR13, secondaryMemory);
				Console.Error.WriteLine(
					$"[LOADER][TRACE] import-probe-secondary-memory sample={probeSequence} " +
					$"thread=0x{GuestThreadExecution.CurrentGuestThreadHandle:X16} " +
					$"address=0x{savedR13:X16} readable={secondaryReadable} " +
					$"bytes={(secondaryReadable ? Convert.ToHexString(secondaryMemory) : string.Empty)}");
			}
		}
	}

	private void TraceImportProbeRoot(CpuContext context, long sequence)
	{
		var paths = Environment.GetEnvironmentVariable("SHARPEMU_PROBE_IMPORT_ROOT_PATHS");
		if (string.IsNullOrWhiteSpace(paths))
		{
			TraceImportProbePointers(context, sequence, _probeImportRootAddress, 512, 5);
			return;
		}
		Span<byte> pointerBytes = stackalloc byte[sizeof(ulong)];
		foreach (var path in paths.Split(';').Take(16))
		{
			var address = _probeImportRootAddress;
			var offsets = path.Split('/');
			var readable = offsets.Length <= 8;
			foreach (var offsetText in offsets.Take(8))
			{
				if (!readable || !ulong.TryParse(offsetText,
					System.Globalization.NumberStyles.AllowHexSpecifier,
					System.Globalization.CultureInfo.InvariantCulture, out var offset) ||
					address == 0 || offset > ulong.MaxValue - address ||
					address + offset > ulong.MaxValue - sizeof(ulong) ||
					!context.Memory.TryRead(address + offset, pointerBytes))
				{
					readable = false;
					break;
				}
				address = System.Buffers.Binary.BinaryPrimitives.ReadUInt64LittleEndian(pointerBytes);
			}
			Console.Error.WriteLine($"[LOADER][TRACE] import-probe-path sample={sequence} " +
				$"path={path} readable={readable} address=0x{address:X16}");
			if (readable)
			{
				TraceImportProbeRegion(context, sequence, "path", address, 512);
				TraceImportProbePointers(context, sequence, address, 512, 3);
			}
		}
	}

	private static void TraceImportProbeRegion(CpuContext context, long sequence, string region,
		ulong address, int length)
	{
		Span<byte> bytes = stackalloc byte[length];
		var readable = address != 0 && address <= ulong.MaxValue - (ulong)length &&
			context.Memory.TryRead(address, bytes);
		Console.Error.WriteLine($"[LOADER][TRACE] import-probe-region sample={sequence} region={region} " +
			$"address=0x{address:X16} readable={readable} bytes={(readable ? Convert.ToHexString(bytes) : string.Empty)}");
	}

	private static void TraceImportProbePointers(CpuContext context, long sequence, ulong rootAddress,
		int regionLength = 128, int maximumDepth = 3)
	{
		var pending = new Queue<(ulong Address, int Depth)>();
		var visited = new HashSet<ulong>();
		pending.Enqueue((rootAddress, 0));
		var readableRegions = 0;
		Span<byte> bytes = stackalloc byte[regionLength];
		while (pending.Count != 0 && visited.Count < 4096 && readableRegions < 128)
		{
			var (address, depth) = pending.Dequeue();
			if (address < 0x10000 || (address & 7) != 0 ||
				address > ulong.MaxValue - (ulong)bytes.Length || !visited.Add(address) ||
				!context.Memory.TryRead(address, bytes))
				continue;
			readableRegions++;
			Console.Error.WriteLine($"[LOADER][TRACE] import-probe-pointers sample={sequence} " +
				$"depth={depth} address=0x{address:X16} bytes={Convert.ToHexString(bytes)}");
			if (depth == maximumDepth) continue;
			for (var offset = 0; offset < bytes.Length; offset += sizeof(ulong))
				pending.Enqueue((System.Buffers.Binary.BinaryPrimitives.ReadUInt64LittleEndian(bytes[offset..]), depth + 1));
		}
	}

	// Ownership and mutex traces wrap the core dispatch; the fault-thread
	// diagnostics in DispatchImport sit outside them.
	private unsafe ulong DispatchImportWithGuestTraces(int importIndex, nint argPackPtr)
	{
		if (_ownershipTrace is { } ownership && (uint)importIndex < (uint)_importEntries.Length)
		{
			var importName = _importEntries[importIndex].Export?.Name ?? _importEntries[importIndex].Nid;
			if (!ownership.IncludesImport(importName)) return DispatchImportCore(importIndex, argPackPtr);
			var ownershipCaller = ResolveMutexTraceCaller(argPackPtr);
			if (!ownership.IncludesCaller(ownershipCaller)) return DispatchImportCore(importIndex, argPackPtr);
			RecordOwnershipTrace(importName, argPackPtr, ownershipCaller, false, 0);
			var ownershipResult = DispatchImportCore(importIndex, argPackPtr);
			RecordOwnershipTrace(importName, argPackPtr, ownershipCaller, true, ownershipResult);
			return ownershipResult;
		}
		if (_mutexTraceAddress == 0 || (uint)importIndex >= (uint)_importEntries.Length)
			return DispatchImportCore(importIndex, argPackPtr);
		var name = _importEntries[importIndex].Export?.Name ?? _importEntries[importIndex].Nid;
		if (*(ulong*)argPackPtr != _mutexTraceAddress &&
			(_mutexMemoryCallers.Count == 0 || !IsMutexTraceSynchronizationImport(name)))
			return DispatchImportCore(importIndex, argPackPtr);
		var caller = ResolveMutexTraceCaller(argPackPtr);
		if (*(ulong*)argPackPtr != _mutexTraceAddress && !_mutexMemoryCallers.Contains(caller))
			return DispatchImportCore(importIndex, argPackPtr);
		RecordMutexTrace(name, argPackPtr, caller, false, 0);
		var result = DispatchImportCore(importIndex, argPackPtr);
		RecordMutexTrace(name, argPackPtr, caller, true, result);
		return result;
	}

	private unsafe ulong DispatchImportCore(int importIndex, nint argPackPtr)
	{
		var guestState = GuestThreadExecution.State;
		long num = NextImportDispatchIndex(guestState);
		if ((num & 0x3F) == 0)
		{
			MarkExecutionProgress();
		}
		var cpuContext = ActiveCpuContext;
		if (cpuContext == null)
		{
			LastError = "Import dispatch called without active CPU context";
			return 18446744071562199298uL;
		}
		if ((uint)importIndex >= (uint)_importEntries.Length)
		{
			LastError = $"Import dispatch index out of range: {importIndex}";
			return 18446744071562199042uL;
		}
		// Any HLE entry ends this thread's polling streak in the spin-nap locked-op probe.
		SharpEmu.Core.Loader.SpinNapRuntime.NoteHleEntry((nint)ImportStackPointer(argPackPtr));
		// Every managed import path, including leaves, is a shutdown safe point.
		// The full-path check below remains for a request racing this earlier check.
		if (Volatile.Read(ref _forcedGuestExit) && TryEndGuestSliceForShutdown(argPackPtr))
		{
			cpuContext[CpuRegister.Rax] = 1uL;
			return 1uL;
		}
		// A memory stub asking to release its watched destination, not a guest call (DirectExecutionBackend.CopyRelease.cs),
		// or asking for the export where the guest may make the copy (DirectExecutionBackend.CopyWatch.cs).
		if (*(ulong*)(argPackPtr + 24) == CopyReleaseRequest && _copyReleaseReturns.ContainsKey(*(ulong*)(argPackPtr + 96)))
		{
			if ((*(ulong*)(argPackPtr + 32) & CopyRequestThroughExport) == 0)
			{
				return ReleaseCopyDestination(argPackPtr);
			}

			if (!GuestMayCopy(argPackPtr))
			{
				return CopyRequestRunStub;
			}
		}
		// By reference: the entry is 48 bytes of per-import classification that
		// nothing here mutates, and copying it was pure cost on every guest call.
		ref readonly ImportStubEntry importStubEntry = ref _importEntries[importIndex];
		// The session counters can be armed while the guest runs, so they are read on every call.
		Volatile.Read(ref _activeImportSessionCounters)?.Record(importIndex, importStubEntry.Nid);
		int num2 = Volatile.Read(in _rawSentinelRecoveries);
		if (num2 != _lastReportedRawSentinelRecoveries)
		{
			Console.Error.WriteLine($"[LOADER][TRACE] Raw sentinel recoveries: {num2} (last import index={importIndex})");
			_lastReportedRawSentinelRecoveries = num2;
		}

		// With no per-call diagnostic on for the session (decided once, at configuration), one test
		// skips all of them and the call goes straight to the leaf dispatches below.
		var diagnostics = !_leafDiagnosticsOff;
		if (diagnostics)
		{
			TraceImportAddressProbe(cpuContext, in importStubEntry, argPackPtr);
		}
		using var registerPacketImport = diagnostics
			? SharpEmu.Libs.Diagnostics.AgcRegisterPacketProfile.MeasureImport(importStubEntry.Nid)
			: default;
		if (diagnostics && _perfHleHistogram)
		{
			try { RecordPerfHleCall(importStubEntry.Export?.Name ?? importStubEntry.Nid); }
			catch (Exception diagnosticFailure) when (diagnosticFailure is System.IO.IOException or ObjectDisposedException)
			{
				// Profiling output is optional; a closed sink must not skip the export.
			}
		}
		if (diagnostics && _profileGuestRip)
		{
			EnsureGuestRipSampler();
		}
		// The leaf paths answer the guest and return from this gateway before the
		// [LOADER][TRACE] Import# block further down, so SHARPEMU_LOG_ALL_IMPORTS
		// shows nothing at all for an import dispatched as a leaf. Reading that
		// silence as "the title never calls it" is wrong, and it is an easy mistake
		// to make: Quake reads scePadReadState roughly two hundred thousand times a
		// second and an all-imports log of a Quake run contains not one line of it.
		// Say so once, and name the counter that does see them.
		if (diagnostics && _logAllImports &&
			(importStubEntry.IsLeaf || importStubEntry.IsTrivialLeaf) &&
			Interlocked.Exchange(ref _leafTraceGapAnnounced, 1) == 0)
		{
			Console.Error.WriteLine(
				"[LOADER][WARNING] SHARPEMU_LOG_ALL_IMPORTS does not trace leaf-dispatched imports; " +
				$"the first one was {importStubEntry.Export?.Name ?? importStubEntry.Nid}. " +
				"Absence of an import from this log is not evidence the title never called it. " +
				"SHARPEMU_PERF_HLE=1 counts every dispatch, leaves included.");
		}
		// SHARPEMU_LOG_IMPORT_FILTER does reach the leaf paths, because a filtered
		// trace stays small enough to be worth the branch and because the questions
		// that need it - is this status import ever called, and what does it answer -
		// are about imports the all-imports log cannot see. The arguments are read
		// before the dispatch: the leaf paths write results through the same pack.
		var traceLeaf = diagnostics && _importFilterSet &&
			(importStubEntry.IsLeaf || importStubEntry.IsTrivialLeaf) &&
			MatchesImportFilter(in importStubEntry);
		ulong leafArg0 = 0, leafArg1 = 0, leafArg2 = 0, leafArg3 = 0, leafReturnRip = 0;
		if (traceLeaf)
		{
			leafArg0 = *(ulong*)argPackPtr;
			leafArg1 = *(ulong*)(argPackPtr + 8);
			leafArg2 = *(ulong*)(argPackPtr + 16);
			leafArg3 = *(ulong*)(argPackPtr + 24);
			leafReturnRip = *(ulong*)(argPackPtr + 96);
		}

		if (importStubEntry.IsBuilderLeaf &&
			TryDispatchBuilderLeaf(cpuContext, in importStubEntry, argPackPtr, num, out var builderResult))
		{
			if (traceLeaf)
			{
				TraceLeafImport(
					in importStubEntry, num,
					leafArg0, leafArg1, leafArg2, leafArg3, leafReturnRip, builderResult);
			}
			return CompleteLeafImportShutdown(cpuContext, argPackPtr, builderResult);
		}

		// The leaf paths skip the rest of the gateway entirely, so they mark
		// their own body: without this the profile charges a memcpy's whole cost
		// to "transition" and hides the work it actually did.
		if (importStubEntry.IsLeaf)
		{
			ImportProfile.MarkBodyStart();
			var hotMemoryHandled = TryDispatchHotMemoryLeaf(
				cpuContext,
				importStubEntry,
				argPackPtr,
				out var hotMemoryResult);
			ImportProfile.MarkBodyEnd();
			if (hotMemoryHandled)
			{
				if (traceLeaf)
				{
					TraceLeafImport(
						in importStubEntry, num,
						leafArg0, leafArg1, leafArg2, leafArg3, leafReturnRip, hotMemoryResult);
				}
				return CompleteLeafImportShutdown(cpuContext, argPackPtr, hotMemoryResult);
			}
		}

		if (importStubEntry.IsTrivialLeaf && !_disableTrivialLeafDispatch)
		{
			ImportProfile.MarkBodyStart();
			var trivialResult = DispatchTrivialLeaf(cpuContext, in importStubEntry, argPackPtr, num);
			ImportProfile.MarkBodyEnd();
			if (traceLeaf)
			{
				TraceLeafImport(
					in importStubEntry, num,
					leafArg0, leafArg1, leafArg2, leafArg3, leafReturnRip, trivialResult);
			}
			return CompleteLeafImportShutdown(cpuContext, argPackPtr, trivialResult);
		}

		if (importStubEntry.IsLeaf)
		{
			ImportProfile.MarkBodyStart();
			var leafHandled = TryDispatchLeafImport(
				cpuContext,
				importStubEntry,
				argPackPtr,
				num,
				out var leafResult);
			ImportProfile.MarkBodyEnd();
			if (leafHandled)
			{
				if (traceLeaf)
				{
					TraceLeafImport(
						in importStubEntry, num,
						leafArg0, leafArg1, leafArg2, leafArg3, leafReturnRip, leafResult);
				}
				return CompleteLeafImportShutdown(cpuContext, argPackPtr, leafResult);
			}
		}

		cpuContext.Rip = importStubEntry.Address;
		if (_profileGuestRip)
		{
			cpuContext.ActiveImportIndex = importIndex;
		}
		LoadImportVolatileArguments(cpuContext, argPackPtr);
		// Read the trampoline's register pack once into locals and publish it in
		// one pass. Writing twelve registers through the indexer and then
		// reading all twelve back out of the context - which is what this did -
		// is 24 bounds-checked array accesses plus a Rax-write test each, for
		// values already in hand.
		ulong value = *(ulong*)argPackPtr;
		ulong value2 = *(ulong*)(argPackPtr + 8);
		ulong num3 = *(ulong*)(argPackPtr + 16);
		ulong num4 = *(ulong*)(argPackPtr + 24);
		ulong num5 = *(ulong*)(argPackPtr + 32);
		ulong num6 = *(ulong*)(argPackPtr + 40);
		ulong value3 = *(ulong*)(argPackPtr + 48);
		ulong value4 = *(ulong*)(argPackPtr + 56);
		ulong value5 = *(ulong*)(argPackPtr + 64);
		ulong value6 = *(ulong*)(argPackPtr + 72);
		ulong value7 = *(ulong*)(argPackPtr + 80);
		ulong value8 = *(ulong*)(argPackPtr + 88);
		cpuContext.LoadImportRegisters(
			value,
			value2,
			num3,
			num4,
			num5,
			num6,
			value3,
			value4,
			value5,
			value6,
			value7,
			value8,
			ImportStackPointer(argPackPtr));
		// Read once and reuse: the guest-thread snapshot below wanted the same
		// six slots, and recomputing them there read the guest stack twice per
		// dispatch.
		var stackArg0 = ReadImportStackArgument(argPackPtr, 0);
		var stackArg1 = ReadImportStackArgument(argPackPtr, 1);
		var stackArg2 = ReadImportStackArgument(argPackPtr, 2);
		var stackArg3 = ReadImportStackArgument(argPackPtr, 3);
		var stackArg4 = ReadImportStackArgument(argPackPtr, 4);
		var stackArg5 = ReadImportStackArgument(argPackPtr, 5);
		cpuContext.SetImportStackArguments(
			stackArg0,
			stackArg1,
			stackArg2,
			stackArg3,
			stackArg4,
			stackArg5);
		ulong num7 = *(ulong*)(argPackPtr + 96);
		var probeTarget = _probeImportReturnAddress != 0 && num7 == _probeImportReturnAddress;
		var isGuestWorker = guestState.GuestThreadHandle != 0;
		if (!IsLikelyReturnAddress(num7))
		{
			for (int i = 1; i <= 4; i++)
			{
				ulong num8 = *(ulong*)(argPackPtr + 96 + i * 8);
				if (IsLikelyReturnAddress(num8))
				{
					*(ulong*)(argPackPtr + 96) = num8;
					num7 = num8;
					Console.Error.WriteLine($"[LOADER][WARNING] Import#{num}: corrected suspicious return RIP using stack slot +0x{i * 8:X} -> 0x{num7:X16}");
					break;
				}
			}
		}
		// Diagnostic compatibility escape hatch for a guest stack-protector
		// failure whose noreturn call is immediately followed by UD2.  Returning
		// normally from the HLE export would execute that UD2; redirect this one
		// well-known compiler epilogue back through its register/stack unwind.
		// Keep the byte-pattern check strict so the opt-in cannot guess at an
		// unrelated function layout.
		if ((importStubEntry.Traits & ImportTraits.StackCheckFail) != 0 &&
			_ignoreStackCheck &&
			num7 >= 0x20)
		{
			var returnCode = (byte*)num7;
			if (returnCode[0] == 0x0F && returnCode[1] == 0x0B &&
				returnCode[-22] == 0x75 && returnCode[-21] == 0x0F &&
				returnCode[-20] == 0x48 && returnCode[-19] == 0x83 &&
				returnCode[-18] == 0xC4)
			{
				var recoveredReturn = num7 - 20;
				*(ulong*)(argPackPtr + 96) = recoveredReturn;
				cpuContext[CpuRegister.Rax] = 0;
				Console.Error.WriteLine(
					$"[LOADER][WARN] Recovered guest stack-check epilogue " +
					$"ret=0x{num7:X16} -> 0x{recoveredReturn:X16}");
				return 0;
			}
		}
		if (_activeGuestThreadState is { } activeGuestThreadState)
		{
			// Only the host thread running this guest thread writes its count, so a plain increment
			// is exact; readers use Interlocked.Read. The locked add was ~20 cycles per crossing.
			activeGuestThreadState.ImportCount++;
			activeGuestThreadState.LastImportRdi = value;
			activeGuestThreadState.LastImportRsi = value2;
			activeGuestThreadState.LastImportRdx = num3;
			activeGuestThreadState.LastImportRcx = num4;
			activeGuestThreadState.LastImportR8 = num5;
			activeGuestThreadState.LastImportR9 = num6;
			activeGuestThreadState.LastImportStack0 = stackArg0;
			activeGuestThreadState.LastImportStack1 = stackArg1;
			activeGuestThreadState.LastImportStack2 = stackArg2;
			activeGuestThreadState.LastImportStack3 = stackArg3;
			activeGuestThreadState.LastImportStack4 = stackArg4;
			activeGuestThreadState.LastImportStack5 = stackArg5;
			Volatile.Write(ref activeGuestThreadState.LastImportResultValid, 0);
			Volatile.Write(ref activeGuestThreadState.LastReturnRip, num7);
			// Publish the NID last so readers cannot pair a new import name with
			// the preceding import's argument snapshot.
			Volatile.Write(ref activeGuestThreadState.LastImportNid, importStubEntry.Nid);
		}
		if (_logStrlenBursts)
		{
			TrackDistinctImportNid(importStubEntry.Nid);
			TrackStrlenPrelude(importStubEntry.Nid, num, num7);
		}
		if (!string.IsNullOrWhiteSpace(_probeImportReturn) &&
			(string.Equals(_probeImportReturn, "*", StringComparison.Ordinal) ||
			 string.Equals(_probeImportReturn, importStubEntry.Nid, StringComparison.Ordinal)) &&
			Interlocked.Increment(ref _probeImportReturnAddressCount) <= 8)
		{
			ProbeReturnRip(num7, num);
		}
		if (_logGuestContext)
		{
			TraceGuestContext(
				$"import dispatch={num} nid={importStubEntry.Nid} ret=0x{num7:X16} managed={Environment.CurrentManagedThreadId} guest=0x{GuestThreadExecution.CurrentGuestThreadHandle:X16} fiber=0x{GuestThreadExecution.CurrentFiberAddress:X16} active={HasActiveExecutionThread}");
		}
		if (_logBootstrap && (importStubEntry.Traits & ImportTraits.BootstrapBridge) != 0)
		{
			string symbolText = "<unreadable>";
			if (TryReadAsciiZ(value2, 256, out var sym))
			{
				symbolText = sym;
			}
			Console.Error.WriteLine(
				$"[LOADER][TRACE] bootstrap_call#{num}: op=0x{value:X16} sym_ptr=0x{value2:X16} sym='{symbolText}' out_ptr=0x{num3:X16} ret=0x{num7:X16}");
		}
		// Once the host is shutting down, a guest thread still running reaches no more HLE: the
		// services behind the imports are being torn down, and a title that sees them fail (a null
		// command buffer from the GPU library, say) crashes the process on its way out.
		if (Volatile.Read(ref _forcedGuestExit) && TryEndGuestSliceForShutdown(argPackPtr))
		{
			cpuContext[CpuRegister.Rax] = 1uL;
			return 1uL;
		}
		if (!isGuestWorker &&
			!ActiveForcedGuestExit &&
			ShouldForceGuestExitOnImportLoop(in importStubEntry, num7, num, value, value2))
		{
			// Break before the forced exit so the loop state is still live.
			NotifyDebuggerStall(CpuStallKind.ImportLoop, in importStubEntry, num7, num, value, value2);
			if (TryForceGuestExitToHostStub(argPackPtr, num, num7, importStubEntry.Nid))
			{
				cpuContext[CpuRegister.Rax] = 1uL;
				return 1uL;
			}
		}
		bool flag0 = importStubEntry.SuppressStrlenTrace;
		bool flag = num7 >= 2156221920u && num7 <= 2156225024u;
		bool flag2 = num7 >= 2156351360u && num7 <= 2156352080u;
		bool flag3 = num >= 1020 && num <= 1040;
		bool flag4 = !string.IsNullOrWhiteSpace(_importFilter);
		bool flag5 = false;
		ExportedFunction? matchedExport = importStubEntry.Export;
		bool periodicTrace = _logImportPeriodic &&
			(num <= 128 ||
			(num >= 240 && num <= 400) ||
			(num >= 900 && num <= 1300) ||
			num % 100000 == 0L ||
			((importStubEntry.Traits & ImportTraits.TraceCxaAtexit) != 0 && (num <= 256 || num % 1000 == 0L)) ||
			((importStubEntry.Traits & ImportTraits.TracePeriodicFrequent) != 0 && (num <= 256 || num % 128 == 0)) ||
			flag ||
			flag2 ||
			flag3);
		if (matchedExport is not null)
		{
			if (flag4)
			{
				flag5 = matchedExport.LibraryName.Contains(_importFilter!, StringComparison.OrdinalIgnoreCase)
					|| matchedExport.Name.Contains(_importFilter!, StringComparison.OrdinalIgnoreCase)
					|| importStubEntry.Nid.Contains(_importFilter!, StringComparison.OrdinalIgnoreCase);
			}
		}
		else if (flag4)
		{
			flag5 = importStubEntry.Nid.Contains(_importFilter!, StringComparison.OrdinalIgnoreCase);
		}
		bool flag6 = _logAllImports || flag5;
		if (!flag0 && (flag6 || periodicTrace))
		{
			if (matchedExport != null)
			{
				if (flag6)
				{
					Console.Error.WriteLine(
						$"[LOADER][TRACE] Import#{num}: {matchedExport.LibraryName}:{matchedExport.Name} ({importStubEntry.Nid}) " +
						$"rdi=0x{value:X16} rsi=0x{value2:X16} rdx=0x{num3:X16} rcx=0x{num4:X16} ret=0x{num7:X16}");
				}
				else
				{
					Console.Error.WriteLine($"[LOADER][TRACE] Import#{num}: {matchedExport.LibraryName}:{matchedExport.Name} ({importStubEntry.Nid})");
				}
			}
			else
			{
				if (flag6)
				{
					Console.Error.WriteLine(
						$"[LOADER][TRACE] Import#{num}: {importStubEntry.Nid} " +
						$"rdi=0x{value:X16} rsi=0x{value2:X16} rdx=0x{num3:X16} rcx=0x{num4:X16} ret=0x{num7:X16}");
				}
				else
				{
					Console.Error.WriteLine($"[LOADER][TRACE] Import#{num}: {importStubEntry.Nid}");
				}
			}
			if (flag6)
			{
				Console.Error.Flush();
			}
		}
		if (!flag0 && !isGuestWorker)
		{
			RecordRecentImportTrace(
				num,
				importStubEntry.Nid,
				num7,
				cpuContext[CpuRegister.Rdi],
				cpuContext[CpuRegister.Rsi],
				cpuContext[CpuRegister.Rdx]);
		}
		// One bitmask test stands in for the four NID string comparisons these
		// startup traces used to make on every guest call.
		if ((importStubEntry.Traits & ImportTraits.PrologueWork) != 0)
		{
			if ((importStubEntry.Traits & ImportTraits.TraceMemset) != 0 && num <= 256)
			{
				Console.Error.WriteLine($"[LOADER][TRACE] memset#{num}: dst=0x{cpuContext[CpuRegister.Rdi]:X16} val=0x{cpuContext[CpuRegister.Rsi] & 0xFF:X2} len=0x{cpuContext[CpuRegister.Rdx]:X16} ret=0x{num7:X16}");
			}
			if ((importStubEntry.Traits & ImportTraits.TraceCxaAtexit) != 0 && num <= 64)
			{
				Console.Error.WriteLine($"[LOADER][TRACE] __cxa_atexit#{num}: func=0x{cpuContext[CpuRegister.Rdi]:X16} arg=0x{cpuContext[CpuRegister.Rsi]:X16} dso=0x{cpuContext[CpuRegister.Rdx]:X16} ret=0x{num7:X16}");
			}
			if ((importStubEntry.Traits & ImportTraits.TraceEnvSetup) != 0)
			{
				Console.Error.WriteLine($"[LOADER][TRACE] {importStubEntry.Nid}#{num}: rdi=0x{cpuContext[CpuRegister.Rdi]:X16} rsi=0x{cpuContext[CpuRegister.Rsi]:X16} rdx=0x{cpuContext[CpuRegister.Rdx]:X16} ret=0x{num7:X16}");
			}
		}
		if (flag6 || flag || flag2 || flag3)
		{
			Console.Error.WriteLine($"[LOADER][TRACE] ImportCtx#{num}: nid={importStubEntry.Nid} ret=0x{num7:X16} rdi=0x{cpuContext[CpuRegister.Rdi]:X16} rsi=0x{cpuContext[CpuRegister.Rsi]:X16} rdx=0x{cpuContext[CpuRegister.Rdx]:X16} rcx=0x{cpuContext[CpuRegister.Rcx]:X16}");
			if (flag6)
			{
				Console.Error.WriteLine(
					$"[LOADER][TRACE] ImportArgs#{num}: " +
					$"r8=0x{cpuContext[CpuRegister.R8]:X16} r9=0x{cpuContext[CpuRegister.R9]:X16} " +
					$"stack0=0x{ReadImportStackArgument(argPackPtr, 0):X16} " +
					$"stack1=0x{ReadImportStackArgument(argPackPtr, 1):X16} " +
					$"stack2=0x{ReadImportStackArgument(argPackPtr, 2):X16} " +
					$"stack3=0x{ReadImportStackArgument(argPackPtr, 3):X16} " +
					$"stack4=0x{ReadImportStackArgument(argPackPtr, 4):X16} " +
					$"stack5=0x{ReadImportStackArgument(argPackPtr, 5):X16}");
			}
			Console.Error.WriteLine($"[LOADER][TRACE] ImportNV#{num}: rbx=0x{value3:X16} rbp=0x{value4:X16} r12=0x{value5:X16} r13=0x{value6:X16} r14=0x{value7:X16} r15=0x{value8:X16}");
			if (flag3)
			{
				ulong num9 = cpuContext[CpuRegister.Rsp];
				if (cpuContext.TryReadUInt64(num9, out var value9) && cpuContext.TryReadUInt64(num9 + 8, out var value10) && cpuContext.TryReadUInt64(num9 + 16, out var value11) && cpuContext.TryReadUInt64(num9 + 24, out var value12) && cpuContext.TryReadUInt64(num9 + 32, out var value13) && cpuContext.TryReadUInt64(num9 + 40, out var value14) && cpuContext.TryReadUInt64(num9 + 48, out var value15) && cpuContext.TryReadUInt64(num9 + 56, out var value16) && cpuContext.TryReadUInt64(num9 + 64, out var value17))
				{
					Console.Error.WriteLine($"[LOADER][TRACE] ImportStackHead#{num}: rsp=0x{num9:X16} [0]=0x{value9:X16} [20]=0x{value13:X16} [40]=0x{value17:X16}");
					Console.Error.WriteLine($"[LOADER][TRACE] ImportStack#{num}: rsp=0x{num9:X16} [0]=0x{value9:X16} [8]=0x{value10:X16} [10]=0x{value11:X16} [18]=0x{value12:X16} [20]=0x{value13:X16} [28]=0x{value14:X16} [30]=0x{value15:X16} [38]=0x{value16:X16} [40]=0x{value17:X16}");
				}
			}
			if (flag6 && _logImportFrames)
			{
				TraceImportFrameChain(cpuContext, num);
			}
			if (flag6 && _logImportRecent)
			{
				DumpRecentImportTrace();
			}
			if (flag3)
			{
				Console.Error.Flush();
			}
		}
		if ((importStubEntry.Traits & ImportTraits.StackCheckFail) != 0)
		{
			if (_logStackCheck)
			{
				var rbxGuardKnown = TryReadUInt64Compat(value3, out var rbxGuardValue);
				var r12GuardKnown = TryReadUInt64Compat(value5, out var r12GuardValue);
				Console.Error.WriteLine(
					$"[LOADER][TRACE] stack_chk_diag#{num}: ret=0x{num7:X16} " +
					$"rbx=0x{value3:X16}:{(rbxGuardKnown ? $"0x{rbxGuardValue:X16}" : "?")} " +
					$"r12=0x{value5:X16}:{(r12GuardKnown ? $"0x{r12GuardValue:X16}" : "?")} " +
					$"rbp=0x{value4:X16} rsp=0x{ImportStackPointer(argPackPtr):X16}");

				// Stack-protector layouts vary by compiler and function. Emit the
				// bounded caller-frame tail instead of assuming a fixed canary
				// offset; this also exposes an adjacent ABI output buffer overwrite.
				for (var frameOffset = 0x10; frameOffset <= 0x80; frameOffset += sizeof(ulong))
				{
					var slotAddress = value4 >= (ulong)frameOffset ? value4 - (ulong)frameOffset : 0;
					if (slotAddress != 0 && TryReadUInt64Compat(slotAddress, out var slotValue))
					{
						Console.Error.WriteLine(
							$"[LOADER][TRACE] stack_chk_frame#{num}: [rbp-0x{frameOffset:X}]=0x{slotValue:X16}");
					}
				}
			}
			try
			{
				byte[] array = new byte[64];
				Marshal.Copy((nint)(num7 - 32), array, 0, array.Length);
				Console.Error.WriteLine($"[LOADER][TRACE] __stack_chk_fail return-site @0x{num7:X16}: {BitConverter.ToString(array).Replace("-", " ")}");
			}
			catch
			{
			}
		}
		try
		{
			OrbisGen2Result orbisGen2Result;
			bool dispatchResolved = true;
			var previousImportCallFrame = guestState.EnterImportCallFrame(
				num7,
				ImportStackPointer(argPackPtr) + 8,
				ActiveGuestReturnSlotAddress);
			try
			{
				// The common case is the final branch; checking the three special
				// routes as one bitmask keeps their NID comparisons off it.
				if ((importStubEntry.Traits & ImportTraits.SpecialDispatch) != 0)
				{
					orbisGen2Result = (importStubEntry.Traits & ImportTraits.BootstrapBridge) != 0
						? DispatchBootstrapBridge()
						: (importStubEntry.Traits & ImportTraits.DynlibDlsym) != 0
							? DispatchKernelDynlibDlsym()
							: DispatchIl2CppApiLookupSymbol();
				}
				else if (importStubEntry.Export is { } cachedExport &&
					(cachedExport.Target & cpuContext.TargetGeneration) != 0)
				{
					cpuContext.ClearRaxWriteFlag();
					ImportProfile.MarkBodyStart();
					var returnValue = cachedExport.Function(cpuContext);
					ImportProfile.MarkBodyEnd();
					if (!cpuContext.WasRaxWritten)
					{
						cpuContext[CpuRegister.Rax] = unchecked((ulong)returnValue);
					}
					orbisGen2Result = (OrbisGen2Result)returnValue;
				}
				else
				{
					dispatchResolved = false;
					orbisGen2Result = OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
					cpuContext[CpuRegister.Rax] = unchecked((ulong)(int)orbisGen2Result);
				}
			}
			finally
			{
				guestState.RestoreImportCallFrame(previousImportCallFrame);
			}
			if (Volatile.Read(ref _pendingGuestExceptionCount) != 0)
			{
				DeliverPendingGuestExceptionAtSafePoint(
					cpuContext,
					CaptureImportBoundaryContinuation(cpuContext, argPackPtr, num7));
			}
			StoreImportVectorReturn(cpuContext, argPackPtr);
			if (dispatchResolved &&
				orbisGen2Result == OrbisGen2Result.ORBIS_GEN2_OK &&
				(importStubEntry.Traits & ImportTraits.PrtLazyCommit) != 0)
			{
				RegisterPrtLazyCommitRange(value2, num3);
			}
			if (!dispatchResolved)
			{
				var logUnresolvedCall = _unresolvedImports.Record(importStubEntry.Nid, out var unresolvedOccurrence, out var unresolvedError);
				LastError = unresolvedError;
				_failedImports.Record(importStubEntry.Nid, (int)orbisGen2Result, num7, value, value2, num3, num4, num5, num6);
				if ((importStubEntry.Traits & ImportTraits.Il2CppExceptionDiagnostic) != 0 &&
					_logIl2CppException &&
					Interlocked.Increment(ref _il2CppExceptionDiagnosticCount) <= 4)
				{
					DumpIl2CppExceptionDiagnostic(cpuContext, value, num7);
				}
				if (logUnresolvedCall)
				{
					Console.Error.WriteLine(
						$"[LOADER][WARN] Import#{num} unresolved occurrence={unresolvedOccurrence}: nid={importStubEntry.Nid} name={UnresolvedImportLog.Describe(importStubEntry.Nid)} ret=0x{num7:X16} " +
						$"rdi=0x{value:X16} rsi=0x{value2:X16} rdx=0x{num3:X16} rcx=0x{num4:X16} r8=0x{num5:X16} r9=0x{num6:X16}");
				}
				if ((importStubEntry.Traits & ImportTraits.MapDirectDiagnostic) != 0)
				{
					string value18 = string.Join(" ", importStubEntry.Nid.Select(delegate (char c)
					{
						int num10 = c;
						return num10.ToString("X2");
					}));
					Console.Error.WriteLine($"[LOADER][WARN] map_direct nid raw len={importStubEntry.Nid.Length} chars=[{value18}]");
					Delegate function;
					bool value19 = _moduleManager.TryGetFunction(importStubEntry.Nid, out function);
					ExportedFunction export2;
					bool value20 = _moduleManager.TryGetExport(importStubEntry.Nid, out export2);
					Console.Error.WriteLine($"[LOADER][WARN] map_direct lookup with import nid: function={value19}, export={value20}");
					Console.Error.WriteLine(_moduleManager.TryGetExport("L-Q3LEjIbgA", out ExportedFunction export3) ? $"[LOADER][WARN] Canonical map_direct exists as {export3.LibraryName}:{export3.Name}, target={export3.Target}, ctx_target={cpuContext.TargetGeneration}" : "[LOADER][WARN] Canonical map_direct export lookup also missing");
				}
			}
			else if (orbisGen2Result != OrbisGen2Result.ORBIS_GEN2_OK)
			{
				if ((int)orbisGen2Result < 0 && (int)orbisGen2Result != importStubEntry.ExpectedBenignResult)
				{
					_failedImports.Record(importStubEntry.Nid, (int)orbisGen2Result, num7, value, value2, num3, num4, num5, num6);
				}
                if (ShouldLogImportResult(in importStubEntry, orbisGen2Result, out var mutexOccurrence))
				{
					Console.Error.WriteLine(
						$"[LOADER][WARN] Import#{num} result: {orbisGen2Result} ({importStubEntry.Nid}) " +
                        $"rdi=0x{value:X16} rsi=0x{value2:X16} rdx=0x{num3:X16} rcx=0x{num4:X16} ret=0x{num7:X16}" +
                        (mutexOccurrence != 0 ? $" occurrence={mutexOccurrence}" : string.Empty));
				}
			}
			cpuContext.RestoreImportCallerRegisters(
				value3,
				value4,
				value5,
				value6,
				value7,
				value8,
				value,
				value2);
			// Almost no import leaves a context transfer, an entry exit or a block pending; one flag read
			// replaces the three consume calls.
			if (guestState.HasPendingDispatchOutcome)
			{
				if (guestState.TryConsumeContextTransfer(out var transferTarget))
				{
					if (DsTrace.Hle)
					{
						DsTrace.LastOutcome = 2;
					}
					var dsPrepStarted = DsTrace.Fiber ? Stopwatch.GetTimestamp() : 0;
					if (!TryPrepareGuestContextTransfer(
							transferTarget,
							out var transferFrame,
							out var transferStub,
							out var transferError))
					{
						LastError = transferError ?? "failed to prepare guest context transfer";
						ActiveForcedGuestExit = true;
						cpuContext[CpuRegister.Rax] = 18446744071562199298uL;
						return cpuContext[CpuRegister.Rax];
					}
					if (DsTrace.Fiber)
					{
						DsFiber.OnTransferPrepared(cpuContext, dsPrepStarted);
					}

					if (_logFiber)
					{
						Console.Error.WriteLine(
							$"[LOADER][TRACE] fiber.context-transfer rip=0x{transferTarget.Rip:X16} " +
							$"rsp=0x{transferTarget.Rsp:X16} guest=0x{GuestThreadExecution.CurrentGuestThreadHandle:X16} " +
							$"fiber=0x{GuestThreadExecution.CurrentFiberAddress:X16}");
					}

					if (_activeGuestThreadState is { } transferGuestThreadState)
					{
						Volatile.Write(ref transferGuestThreadState.LastImportRax, transferTarget.Rax);
						Volatile.Write(ref transferGuestThreadState.LastImportResultValid, 1);
					}
					guestState.PreparedContextTransferStub = transferStub;
					return unchecked((ulong)transferFrame);
				}
				if (guestState.TryConsumeEntryExit(out var exitValue, out var exitReason))
				{
					if (DsTrace.Hle)
					{
						DsTrace.LastOutcome = 3;
					}
					if (TryCompleteGuestEntryToHostStub(argPackPtr, num, num7, importStubEntry.Nid, exitReason, exitValue))
					{
						cpuContext[CpuRegister.Rax] = exitValue;
					}
					else
					{
						LastError = $"Failed to complete guest entry after {importStubEntry.Nid}: missing host return sentinel";
						cpuContext[CpuRegister.Rax] = 18446744071562199298uL;
					}
				}
				var consumedThreadBlock = guestState.TryConsumeThreadBlock(
						out var blockReason,
						out var blockContinuation,
						out var hasBlockContinuation,
						out var blockWakeKey,
						out var blockWaiter,
						out var blockDeadlineTimestamp);
				if (consumedThreadBlock && (DsTrace.Hle || DsTrace.Sched))
				{
					NoteDsTraceBlockConsumed(in importStubEntry, num7, cpuContext, argPackPtr);
				}
				if (consumedThreadBlock &&
					YieldBlockedImport(argPackPtr, num, num7, importStubEntry.Nid, blockReason,
						blockContinuation, hasBlockContinuation, blockWakeKey, blockWaiter, blockDeadlineTimestamp))
				{
					cpuContext[CpuRegister.Rax] = 0uL;
				}
			}
			if (flag || flag2 || flag3)
			{
				Console.Error.WriteLine($"[LOADER][TRACE] ImportRet#{num}: nid={importStubEntry.Nid} result={orbisGen2Result} rax=0x{cpuContext[CpuRegister.Rax]:X16}");
				if (flag3)
				{
					Console.Error.Flush();
				}
			}
			var guestReturnValue = cpuContext[CpuRegister.Rax];
			if (probeTarget)
			{
				ulong finalReturnSlot;
				try
				{
					finalReturnSlot = *(ulong*)(argPackPtr + 96);
				}
				catch
				{
					finalReturnSlot = 0;
				}
				Console.Error.WriteLine(
					$"[LOADER][TRACE] import-return-address-probe-exit " +
					$"thread=0x{GuestThreadExecution.CurrentGuestThreadHandle:X16} " +
					$"nid={importStubEntry.Nid} original=0x{num7:X16} " +
					$"final=0x{finalReturnSlot:X16} rsp=0x{ImportStackPointer(argPackPtr):X16} " +
					$"yield={ActiveGuestThreadYieldRequested}");
			}
			if (_activeGuestThreadState is { } completedGuestThreadState)
			{
				Volatile.Write(ref completedGuestThreadState.LastImportRax, guestReturnValue);
				Volatile.Write(ref completedGuestThreadState.LastImportResultValid, 1);
			}
			return guestReturnValue;
		}
		catch (Exception ex)
		{
			LastError = $"HLE dispatch error for {importStubEntry.Nid}: {ex.GetType().Name}: {ex.Message}";
			Console.Error.WriteLine($"[LOADER][ERROR] {LastError}");
			Console.Error.WriteLine($"[LOADER][ERROR] {ex.StackTrace}");
			cpuContext[CpuRegister.Rax] = 18446744071562199298uL;
			if (_activeGuestThreadState is { } failedGuestThreadState)
			{
				Volatile.Write(ref failedGuestThreadState.LastImportRax, cpuContext[CpuRegister.Rax]);
				Volatile.Write(ref failedGuestThreadState.LastImportResultValid, 1);
			}
			return cpuContext[CpuRegister.Rax];
		}
	}

	private static void DumpIl2CppExceptionDiagnostic(
		CpuContext cpuContext,
		ulong wrapperAddress,
		ulong returnAddress)
	{
		Console.Error.WriteLine(
			$"[LOADER][TRACE] il2cpp_exception.wrapper=0x{wrapperAddress:X16} " +
			$"ret=0x{returnAddress:X16}");
		Console.Error.WriteLine(
			$"[LOADER][TRACE] il2cpp_exception.registers " +
			$"rbx=0x{cpuContext[CpuRegister.Rbx]:X16} " +
			$"r12=0x{cpuContext[CpuRegister.R12]:X16} " +
			$"r13=0x{cpuContext[CpuRegister.R13]:X16} " +
			$"r14=0x{cpuContext[CpuRegister.R14]:X16} " +
			$"r15=0x{cpuContext[CpuRegister.R15]:X16}");
		if (GuestThreadExecution.TryGetCurrentImportCallFrame(out var frame))
		{
			DumpGuestCodePointers(cpuContext, "stack", frame.ResumeRsp, 0x1000);
		}
		DumpGuestFramePointerChain(cpuContext, cpuContext[CpuRegister.Rbp]);
		if (string.Equals(
				Environment.GetEnvironmentVariable("SHARPEMU_LOG_PS5_USER_SLOTS"),
				"1",
				StringComparison.Ordinal))
		{
			for (var slot = 0; slot < 4; slot++)
			{
				DumpGuestQwords(
					cpuContext,
					$"ps5_user_slot[{slot}]",
					0x0000000801A73110 + (ulong)(slot * 0x51C8),
					0x60);
			}
		}

		if (!TryReadGuestU64(cpuContext, wrapperAddress, out var exceptionAddress))
		{
			Console.Error.WriteLine("[LOADER][TRACE] il2cpp_exception.wrapper unreadable");
			return;
		}

		Console.Error.WriteLine(
			$"[LOADER][TRACE] il2cpp_exception.object=0x{exceptionAddress:X16}");
		DumpGuestQwords(cpuContext, "exception", exceptionAddress, 0x90);

		// Il2CppException begins with Il2CppObject (klass, monitor), followed by
		// trace_ips, inner_ex and message.  Decode both the documented message
		// slot and nearby object pointers because Unity revisions have appended
		// fields without changing the wrapper itself.
		for (var offset = 0; offset <= 0x80; offset += 8)
		{
			if (!TryReadGuestU64(cpuContext, exceptionAddress + (ulong)offset, out var candidate) ||
				candidate < 0x10000)
			{
				continue;
			}

			if (TryReadIl2CppString(cpuContext, candidate, out var text))
			{
				Console.Error.WriteLine(
					$"[LOADER][TRACE] il2cpp_exception.string+0x{offset:X2}=" +
					$"'{text}'");
			}
		}

		if (TryReadGuestU64(cpuContext, exceptionAddress + 0x38, out var traceIpsAddress))
		{
			DumpIl2CppPointerArray(cpuContext, "trace_ips", traceIpsAddress);
		}

		if (TryReadGuestU64(cpuContext, exceptionAddress, out var klassAddress))
		{
			DumpGuestQwords(cpuContext, "exception_class", klassAddress, 0x100);
			for (var offset = 0; offset <= 0xF8; offset += 8)
			{
				if (!TryReadGuestU64(cpuContext, klassAddress + (ulong)offset, out var candidate) ||
					candidate < 0x10000)
				{
					continue;
				}

				if (TryReadGuestCString(cpuContext, candidate, out var text))
				{
					Console.Error.WriteLine(
						$"[LOADER][TRACE] il2cpp_exception.class_string+0x{offset:X2}=" +
						$"'{text}'");
				}
			}
		}
	}

	private static void DumpGuestCodePointers(
		CpuContext cpuContext,
		string label,
		ulong address,
		int byteCount)
	{
		var buffer = new byte[byteCount];
		if (!cpuContext.Memory.TryRead(address, buffer))
		{
			return;
		}

		var logged = 0;
		for (var offset = 0; offset <= buffer.Length - 8 && logged < 128; offset += 8)
		{
			var candidate = BinaryPrimitives.ReadUInt64LittleEndian(buffer.AsSpan(offset, 8));
			if (candidate < 0x0000000800000000 || candidate >= 0x0000001000000000)
			{
				continue;
			}

			Console.Error.WriteLine(
				$"[LOADER][TRACE] il2cpp_exception.{label}+0x{offset:X3}=0x{candidate:X16}");
			logged++;
		}
	}

	private static void DumpGuestFramePointerChain(CpuContext cpuContext, ulong framePointer)
	{
		for (var depth = 0; depth < 64 && framePointer >= 0x10000; depth++)
		{
			if (!TryReadGuestU64(cpuContext, framePointer, out var nextFrame) ||
				!TryReadGuestU64(cpuContext, framePointer + 8, out var returnRip))
			{
				break;
			}

			Console.Error.WriteLine(
				$"[LOADER][TRACE] il2cpp_exception.frame[{depth}] " +
				$"rbp=0x{framePointer:X16} ret=0x{returnRip:X16}");
			if (framePointer >= 0x40)
			{
				DumpGuestQwords(
					cpuContext,
					$"frame[{depth}]_locals",
					framePointer - 0x40,
					0x60);
				if (depth <= 10 &&
					TryReadGuestU64(cpuContext, framePointer - 0x20, out var savedRbx) &&
					savedRbx >= 0x0000000100000000 &&
					savedRbx < 0x0000000800000000)
				{
					DumpGuestQwords(
						cpuContext,
						$"frame[{depth}]_saved_rbx_object",
						savedRbx,
						0x50);
					if (depth is >= 4 and <= 12)
					{
						DumpIl2CppObjectGraph(
							cpuContext,
							$"frame[{depth}]_saved_rbx",
							savedRbx);
					}
				}
				DumpIl2CppStringsInRange(
					cpuContext,
					$"frame[{depth}]",
					framePointer >= 0x100 ? framePointer - 0x100 : 0,
					0x140);
				DumpIl2CppObjectsInRange(
					cpuContext,
					$"frame[{depth}]",
					framePointer >= 0x100 ? framePointer - 0x100 : 0,
					0x140);
			}
			if (nextFrame <= framePointer || nextFrame - framePointer > 0x100000)
			{
				break;
			}

			framePointer = nextFrame;
		}
	}

	private static void DumpIl2CppObjectsInRange(
		CpuContext cpuContext,
		string label,
		ulong address,
		int byteCount)
	{
		var buffer = new byte[byteCount];
		if (address == 0 || !cpuContext.Memory.TryRead(address, buffer))
		{
			return;
		}

		for (var offset = 0; offset <= buffer.Length - 8; offset += 8)
		{
			var candidate = BinaryPrimitives.ReadUInt64LittleEndian(buffer.AsSpan(offset, 8));
			if (candidate < 0x0000000100000000 ||
				candidate >= 0x0000000800000000 ||
				!TryReadGuestU64(cpuContext, candidate, out var klass) ||
				klass < 0x0000000100000000 ||
				klass >= 0x0000000800000000 ||
				!TryReadGuestU64(cpuContext, klass + 0x10, out var nameAddress) ||
				!TryReadGuestCString(cpuContext, nameAddress, out var name))
			{
				continue;
			}

			var nameSpace = string.Empty;
			if (TryReadGuestU64(cpuContext, klass + 0x18, out var namespaceAddress))
			{
				_ = TryReadGuestCString(cpuContext, namespaceAddress, out nameSpace);
			}
			Console.Error.WriteLine(
				$"[LOADER][TRACE] il2cpp_exception.{label}_object@{offset:X3}=" +
				$"0x{candidate:X16} {nameSpace}.{name}");
			if (string.Equals(name, "ControllerMap_Editor", StringComparison.Ordinal))
			{
				DumpGuestQwords(cpuContext, $"{label}_controller_map", candidate, 0x40);
				for (var fieldOffset = 0x20; fieldOffset <= 0x28; fieldOffset += 8)
				{
					if (TryReadGuestU64(cpuContext, candidate + (ulong)fieldOffset, out var stringAddress) &&
						TryReadIl2CppString(cpuContext, stringAddress, out var fieldText))
					{
						Console.Error.WriteLine(
							$"[LOADER][TRACE] il2cpp_exception.{label}_controller_map+0x{fieldOffset:X2}=" +
							$"'{fieldText}'");
					}
				}
			}
		}
	}

	private static void DumpIl2CppStringsInRange(
		CpuContext cpuContext,
		string label,
		ulong address,
		int byteCount)
	{
		var buffer = new byte[byteCount];
		if (address == 0 || !cpuContext.Memory.TryRead(address, buffer))
		{
			return;
		}

		for (var offset = 0; offset <= buffer.Length - 8; offset += 8)
		{
			var candidate = BinaryPrimitives.ReadUInt64LittleEndian(buffer.AsSpan(offset, 8));
			if (candidate < 0x0000000100000000 ||
				candidate >= 0x0000000800000000 ||
				!TryReadIl2CppString(cpuContext, candidate, out var text) ||
				text.Length == 0)
			{
				continue;
			}

			Console.Error.WriteLine(
				$"[LOADER][TRACE] il2cpp_exception.{label}_string@{offset:X3}=" +
				$"0x{candidate:X16} '{text}'");
		}
	}

	private static void DumpIl2CppObjectGraph(
		CpuContext cpuContext,
		string label,
		ulong objectAddress)
	{
		if (!TryReadGuestU64(cpuContext, objectAddress, out var klassAddress))
		{
			return;
		}

		DumpGuestQwords(cpuContext, $"{label}_class", klassAddress, 0x400);
		for (var offset = 0; offset <= 0xF8; offset += 8)
		{
			if (TryReadGuestU64(cpuContext, klassAddress + (ulong)offset, out var candidate) &&
				candidate >= 0x10000 &&
				TryReadGuestCString(cpuContext, candidate, out var text))
			{
				Console.Error.WriteLine(
					$"[LOADER][TRACE] il2cpp_exception.{label}_class_string+0x{offset:X2}='{text}'");
			}
		}
		for (var offset = 0x10; offset <= 0x48; offset += 8)
		{
			if (!TryReadGuestU64(cpuContext, objectAddress + (ulong)offset, out var candidate) ||
				candidate < 0x0000000100000000 ||
				candidate >= 0x0000000800000000)
			{
				continue;
			}

			DumpGuestQwords(
				cpuContext,
				$"{label}_field+0x{offset:X2}",
				candidate,
				0x80);
			if (TryReadGuestU64(cpuContext, candidate, out var candidateClass))
			{
				DumpGuestQwords(
					cpuContext,
					$"{label}_field+0x{offset:X2}_class",
					candidateClass,
					0x400);
				for (var classOffset = 0; classOffset <= 0xF8; classOffset += 8)
				{
					if (TryReadGuestU64(
							cpuContext,
							candidateClass + (ulong)classOffset,
							out var classCandidate) &&
						classCandidate >= 0x10000 &&
						TryReadGuestCString(cpuContext, classCandidate, out var text))
					{
						Console.Error.WriteLine(
							$"[LOADER][TRACE] il2cpp_exception.{label}_field+0x{offset:X2}" +
							$"_class_string+0x{classOffset:X2}='{text}'");
					}
				}
			}
		}
	}

	private static void DumpIl2CppPointerArray(
		CpuContext cpuContext,
		string label,
		ulong address)
	{
		if (address < 0x10000 ||
			!TryReadGuestU64(cpuContext, address + 0x18, out var rawLength))
		{
			return;
		}

		var length = (int)Math.Min(rawLength, 128);
		Console.Error.WriteLine(
			$"[LOADER][TRACE] il2cpp_exception.{label}=0x{address:X16} " +
			$"length={rawLength}");
		for (var index = 0; index < length; index++)
		{
			if (!TryReadGuestU64(cpuContext, address + 0x20 + (ulong)(index * 8), out var value))
			{
				break;
			}

			Console.Error.WriteLine(
				$"[LOADER][TRACE] il2cpp_exception.{label}[{index}]=0x{value:X16}");
		}
	}

	private static void DumpGuestQwords(
		CpuContext cpuContext,
		string label,
		ulong address,
		int byteCount)
	{
		var buffer = new byte[byteCount];
		if (!cpuContext.Memory.TryRead(address, buffer))
		{
			Console.Error.WriteLine(
				$"[LOADER][TRACE] il2cpp_exception.{label}=unreadable@0x{address:X16}");
			return;
		}

		for (var offset = 0; offset < buffer.Length; offset += 32)
		{
			var values = new string[Math.Min(4, (buffer.Length - offset) / 8)];
			for (var i = 0; i < values.Length; i++)
			{
				values[i] = $"{BinaryPrimitives.ReadUInt64LittleEndian(buffer.AsSpan(offset + i * 8, 8)):X16}";
			}

			Console.Error.WriteLine(
				$"[LOADER][TRACE] il2cpp_exception.{label}+0x{offset:X2}: " +
				string.Join(" ", values));
		}
	}

	private static bool TryReadGuestU64(CpuContext cpuContext, ulong address, out ulong value)
	{
		Span<byte> buffer = stackalloc byte[8];
		if (!cpuContext.Memory.TryRead(address, buffer))
		{
			value = 0;
			return false;
		}

		value = BinaryPrimitives.ReadUInt64LittleEndian(buffer);
		return true;
	}

	private static bool TryReadIl2CppString(
		CpuContext cpuContext,
		ulong address,
		out string text)
	{
		text = string.Empty;
		Span<byte> header = stackalloc byte[20];
		if (!cpuContext.Memory.TryRead(address, header))
		{
			return false;
		}

		var length = BinaryPrimitives.ReadInt32LittleEndian(header[16..]);
		if (length <= 0 || length > 2048)
		{
			return false;
		}

		var bytes = new byte[length * 2];
		if (!cpuContext.Memory.TryRead(address + 20, bytes))
		{
			return false;
		}

		text = SanitizeDiagnosticText(Encoding.Unicode.GetString(bytes));
		return text.Length != 0;
	}

	private static bool TryReadGuestCString(
		CpuContext cpuContext,
		ulong address,
		out string text)
	{
		text = string.Empty;
		var buffer = new byte[256];
		if (!cpuContext.Memory.TryRead(address, buffer))
		{
			return false;
		}

		var length = Array.IndexOf(buffer, (byte)0);
		if (length <= 0)
		{
			return false;
		}

		for (var i = 0; i < length; i++)
		{
			if (buffer[i] is < 0x20 or > 0x7E)
			{
				return false;
			}
		}

		text = Encoding.UTF8.GetString(buffer, 0, length);
		return true;
	}

	private static string SanitizeDiagnosticText(string text)
	{
		var builder = new StringBuilder(Math.Min(text.Length, 512));
		foreach (var character in text)
		{
			if (builder.Length >= 512)
			{
				break;
			}

			builder.Append(char.IsControl(character) ? ' ' : character);
		}

		return builder.ToString().Trim();
	}

	private unsafe static void LoadImportVolatileArguments(CpuContext cpuContext, nint argPackPtr)
	{
		cpuContext[CpuRegister.Rax] = *(ulong*)(argPackPtr + ImportSavedRaxOffset);
		cpuContext[CpuRegister.R10] = *(ulong*)(argPackPtr + ImportSavedR10Offset);
		cpuContext[CpuRegister.R11] = *(ulong*)(argPackPtr + ImportSavedR11Offset);
		cpuContext.Mxcsr = *(uint*)(argPackPtr + ImportSavedMxcsrOffset);
		cpuContext.FpuControlWord = *(ushort*)(argPackPtr + ImportSavedFpuControlOffset);
		for (var registerIndex = 0; registerIndex < ImportVectorRegisterCount; registerIndex++)
		{
			var registerAddress = argPackPtr + ImportSavedXmmOffset + (registerIndex * 16);
			cpuContext.SetXmmRegister(
				registerIndex,
				*(ulong*)registerAddress,
				*(ulong*)(registerAddress + 8));
		}
	}

	private unsafe static void StoreImportVectorReturn(CpuContext cpuContext, nint argPackPtr)
	{
		// AMD64 returns scalar/vector floating-point values in XMM0 and may use
		// XMM1 for the second eightbyte of a classified aggregate.
		//
		// Only what changed is written. On x64 the block is on the guest's stack, and a GPU cache
		// may have begun to watch that page during the call: .NET cannot resolve the fault of a
		// managed store there, and most imports return nothing in these registers. One that does
		// can still meet such a page.
		for (var registerIndex = 0; registerIndex < 2; registerIndex++)
		{
			cpuContext.GetXmmRegister(registerIndex, out var low, out var high);
			var saved = (ulong*)(argPackPtr + ImportSavedXmmOffset + (registerIndex * 16));
			if (saved[0] != low) saved[0] = low;
			if (saved[1] != high) saved[1] = high;
		}
	}

	// Every import reads its stack arguments. On POSIX a region query takes the global region lock,
	// so keep the last readable range per thread until any mapping changes. The signal handlers
	// use TryReadStackU64 instead: they must not touch thread-static storage.
	[ThreadStatic] private static ulong _importReadableStart;
	[ThreadStatic] private static ulong _importReadableEnd;
	[ThreadStatic] private static long _importReadableGeneration;

	private unsafe static bool TryReadImportStackU64(ulong address, out ulong value)
	{
		if ((ExecutionPlatform.Capabilities & DirectExecutionCapabilities.CheapHostRegionQueries) != 0)
		{
			return TryReadHostQword(address, out value);
		}

		// Stack arguments sit on the calling guest thread's own stack, which the backend mapped read-write
		// for the thread's lifetime and no tracker ever protects. Reading inside it needs no query: the
		// cached range below is keyed by a mapping generation that every tracker protection change bumps,
		// so falling through here cost a locked host region query per argument on nearly every import.
		if (_activeGuestThreadState is { StackSize: > 0 } thread &&
			address >= thread.StackBase && address <= thread.StackBase + thread.StackSize - sizeof(ulong))
		{
			value = *(ulong*)address;
			return true;
		}

		var generation = HostMemory.MappingGeneration;
		if (generation == _importReadableGeneration &&
			address >= _importReadableStart && address <= _importReadableEnd - 8)
		{
			value = *(ulong*)address;
			return true;
		}

		if (!TryQueryReadableRange(address, out var start, out var end))
		{
			value = 0;
			return false;
		}

		_importReadableStart = start;
		_importReadableEnd = end;
		_importReadableGeneration = generation;
		value = *(ulong*)address;
		return true;
	}

	private unsafe static ulong ReadImportStackArgument(nint argPackPtr, int index)
	{
		var returnSlot = ImportStackPointer(argPackPtr);
		var address = checked(returnSlot + 8 + (ulong)index * sizeof(ulong));
		if (RuntimeInformation.ProcessArchitecture != Architecture.X64)
		{
			return index < *(int*)(argPackPtr + ImportPackArgumentsOffset)
				? *(ulong*)(argPackPtr + 104 + (index * sizeof(ulong)))
				: NoteUnreadableImportStackArgument(argPackPtr, index, address);
		}

		// The guest's call wrote the return slot just below the arguments, so the page
		// holding it is mapped and readable. An argument on that page needs no host region
		// query: on a fiber's stack the thread-stack shortcut misses, and the query takes
		// the host mapping lock that every protection change also holds.
		const ulong PageMask = ~0xFFFUL;
		if ((address & PageMask) == (returnSlot & PageMask) && (address & 0xFFFUL) <= 0x1000UL - sizeof(ulong))
		{
			return *(ulong*)address;
		}

		if (TryReadImportStackU64(address, out var value))
		{
			return value;
		}

		return NoteUnreadableImportStackArgument(argPackPtr, index, address);
	}

	private unsafe static ulong NoteUnreadableImportStackArgument(nint argPackPtr, int index, ulong address)
	{
		// How many arguments an import takes is not known here, so the slots of a call close to the end of its
		// stack are asked for too. An import that does take them gets a wrong answer.
		if (Interlocked.Increment(ref _unreadableImportStackArguments) == 1)
		{
			Console.Error.WriteLine(
				$"[LOADER][WARN] Stack argument {index} at 0x{address:X} of the import called from 0x{*(ulong*)(argPackPtr + 96):X} cannot be read; " +
				"the import sees 0. Harmless if it takes no such argument. Further ones are only counted.");
		}

		return 0;
	}

	private static long _unreadableImportStackArguments;

	/// <summary>Stack arguments of imports that were passed on as 0 because their memory could not be read.</summary>
	internal static long UnreadableImportStackArguments => Interlocked.Read(ref _unreadableImportStackArguments);

	private static GuestCpuContinuation CaptureImportBoundaryContinuation(
		CpuContext context,
		nint argPackPtr,
		ulong returnRip) =>
		new(
			Rip: returnRip,
			Rsp: ImportStackPointer(argPackPtr) + 8,
			ReturnSlotAddress: ImportStackPointer(argPackPtr),
			Rflags: context.Rflags,
			FsBase: context.FsBase,
			GsBase: context.GsBase,
			Rax: context[CpuRegister.Rax],
			Rcx: context[CpuRegister.Rcx],
			Rdx: context[CpuRegister.Rdx],
			Rbx: context[CpuRegister.Rbx],
			Rbp: context[CpuRegister.Rbp],
			Rsi: context[CpuRegister.Rsi],
			Rdi: context[CpuRegister.Rdi],
			R8: context[CpuRegister.R8],
			R9: context[CpuRegister.R9],
			R10: context[CpuRegister.R10],
			R11: context[CpuRegister.R11],
			R12: context[CpuRegister.R12],
			R13: context[CpuRegister.R13],
			R14: context[CpuRegister.R14],
			R15: context[CpuRegister.R15],
			FpuControlWord: context.FpuControlWord,
			Mxcsr: context.Mxcsr,
			RestoreFullFpuState: false);

	/// <summary>
	/// Ultra-thin path for hot memcpy/memmove leaf imports: skip
	/// CpuContext register marshalling, import-call frames, and vector return
	/// stores when guest memory can satisfy the copy directly.
	/// </summary>
	private unsafe bool TryDispatchHotMemoryLeaf(
		CpuContext cpuContext,
		ImportStubEntry importStubEntry,
		nint argPackPtr,
		out ulong result)
	{
		result = 0;
		var nid = importStubEntry.Nid;
		if (nid is not ("Q3VBxCXhUHs" or "+P6FRGH4LfA"))
		{
			return false;
		}

		var destination = *(ulong*)argPackPtr;
		var source = *(ulong*)(argPackPtr + 8);
		var count = *(ulong*)(argPackPtr + 16);
		if (count > (ulong)int.MaxValue)
		{
			return false;
		}

		if (count != 0 && !cpuContext.Memory.TryCopy(destination, source, count))
		{
			return false;
		}

		result = destination;
		return true;
	}

	private unsafe bool TryDispatchLeafImport(
		CpuContext cpuContext,
		ImportStubEntry importStubEntry,
		nint argPackPtr,
		long dispatchIndex,
		out ulong result)
	{
		result = 0;
		if (importStubEntry.Export is not { } export ||
			(export.Target & cpuContext.TargetGeneration) == 0)
		{
			return false;
		}

		var leafGuestState = GuestThreadExecution.State;
		var arg0 = *(ulong*)argPackPtr;
		var returnRip = *(ulong*)(argPackPtr + 96);
		var leafStackPointer = ImportStackPointer(argPackPtr);
		var probeLeafReturn = _logAllImports &&
			string.Equals(importStubEntry.Nid, "2Z+PpY6CaJg", StringComparison.Ordinal) &&
			leafStackPointer >= FocusedTraceStackBase + GuestThreadStackSize - 0x1000UL &&
			leafStackPointer < FocusedTraceStackBase + GuestThreadStackSize;
		if (probeLeafReturn)
		{
			Console.Error.WriteLine(
				$"[LOADER][TRACE] leaf-return-probe-enter nid={importStubEntry.Nid} " +
				$"ret=0x{returnRip:X16} rsp=0x{leafStackPointer:X16} " +
				$"active_slot=0x{ActiveGuestReturnSlotAddress:X16}");
		}
		cpuContext.Rip = importStubEntry.Address;
		LoadImportVolatileArguments(cpuContext, argPackPtr);
		cpuContext[CpuRegister.Rdi] = arg0;
		cpuContext[CpuRegister.Rsi] = *(ulong*)(argPackPtr + 8);
		cpuContext[CpuRegister.Rdx] = *(ulong*)(argPackPtr + 16);
		cpuContext[CpuRegister.Rcx] = *(ulong*)(argPackPtr + 24);
		cpuContext[CpuRegister.R8] = *(ulong*)(argPackPtr + 32);
		cpuContext[CpuRegister.R9] = *(ulong*)(argPackPtr + 40);
		cpuContext[CpuRegister.Rbx] = *(ulong*)(argPackPtr + 48);
		cpuContext[CpuRegister.Rbp] = *(ulong*)(argPackPtr + 56);
		cpuContext[CpuRegister.R12] = *(ulong*)(argPackPtr + 64);
		cpuContext[CpuRegister.R13] = *(ulong*)(argPackPtr + 72);
		cpuContext[CpuRegister.R14] = *(ulong*)(argPackPtr + 80);
		cpuContext[CpuRegister.R15] = *(ulong*)(argPackPtr + 88);
		cpuContext[CpuRegister.Rsp] = ImportStackPointer(argPackPtr);
		cpuContext.SetImportStackArguments(
			ReadImportStackArgument(argPackPtr, 0),
			ReadImportStackArgument(argPackPtr, 1),
			ReadImportStackArgument(argPackPtr, 2),
			ReadImportStackArgument(argPackPtr, 3),
			ReadImportStackArgument(argPackPtr, 4),
			ReadImportStackArgument(argPackPtr, 5));

		if (_activeGuestThreadState is { } activeGuestThreadState)
		{
			// Only the host thread running this guest thread writes its count, so a plain increment
			// is exact; readers use Interlocked.Read. The locked add was ~20 cycles per crossing.
			activeGuestThreadState.ImportCount++;
			activeGuestThreadState.LastImportRdi = arg0;
			activeGuestThreadState.LastImportRsi = *(ulong*)(argPackPtr + 8);
			activeGuestThreadState.LastImportRdx = *(ulong*)(argPackPtr + 16);
			activeGuestThreadState.LastImportRcx = *(ulong*)(argPackPtr + 24);
			activeGuestThreadState.LastImportR8 = *(ulong*)(argPackPtr + 32);
			activeGuestThreadState.LastImportR9 = *(ulong*)(argPackPtr + 40);
			activeGuestThreadState.LastImportStack0 = ReadImportStackArgument(argPackPtr, 0);
			activeGuestThreadState.LastImportStack1 = ReadImportStackArgument(argPackPtr, 1);
			activeGuestThreadState.LastImportStack2 = ReadImportStackArgument(argPackPtr, 2);
			activeGuestThreadState.LastImportStack3 = ReadImportStackArgument(argPackPtr, 3);
			activeGuestThreadState.LastImportStack4 = ReadImportStackArgument(argPackPtr, 4);
			activeGuestThreadState.LastImportStack5 = ReadImportStackArgument(argPackPtr, 5);
			Volatile.Write(ref activeGuestThreadState.LastImportResultValid, 0);
			Volatile.Write(ref activeGuestThreadState.LastReturnRip, returnRip);
			Volatile.Write(ref activeGuestThreadState.LastImportNid, importStubEntry.Nid);
		}
		if (_logImportPeriodic && dispatchIndex % 100000 == 0)
		{
			Console.Error.WriteLine(
				$"[LOADER][TRACE] Import#{dispatchIndex}: {export.LibraryName}:{export.Name} ({importStubEntry.Nid}) " +
				$"rdi=0x{arg0:X16} rsi=0x{cpuContext[CpuRegister.Rsi]:X16} " +
				$"rdx=0x{cpuContext[CpuRegister.Rdx]:X16} rcx=0x{cpuContext[CpuRegister.Rcx]:X16} " +
				$"ret=0x{returnRip:X16}");
		}

		int returnValue;
		if (importStubEntry.IsNoBlockLeaf)
		{
			cpuContext.ClearRaxWriteFlag();
			returnValue = export.Function(cpuContext);
			if (!cpuContext.WasRaxWritten)
			{
				cpuContext[CpuRegister.Rax] = unchecked((ulong)returnValue);
			}
		}
		else
		{
			var previousImportCallFrame = leafGuestState.EnterImportCallFrame(
				returnRip,
				ImportStackPointer(argPackPtr) + 8,
				ActiveGuestReturnSlotAddress);
			try
			{
				cpuContext.ClearRaxWriteFlag();
				returnValue = export.Function(cpuContext);
				if (!cpuContext.WasRaxWritten)
				{
					cpuContext[CpuRegister.Rax] = unchecked((ulong)returnValue);
				}
			}
			finally
			{
				leafGuestState.RestoreImportCallFrame(previousImportCallFrame);
			}
		}
		if (Volatile.Read(ref _pendingGuestExceptionCount) != 0)
		{
			DeliverPendingGuestExceptionAtSafePoint(
				cpuContext,
				CaptureImportBoundaryContinuation(cpuContext, argPackPtr, returnRip));
		}
		StoreImportVectorReturn(cpuContext, argPackPtr);

		if (returnValue != (int)OrbisGen2Result.ORBIS_GEN2_OK)
		{
			var returnResult = (OrbisGen2Result)returnValue;
            if (ShouldLogImportResult(in importStubEntry, returnResult, out var mutexOccurrence))
			{
				Console.Error.WriteLine(
					$"[LOADER][WARN] Import#{dispatchIndex} result: {returnResult} ({importStubEntry.Nid}) " +
					$"rdi=0x{arg0:X16} rsi=0x{cpuContext[CpuRegister.Rsi]:X16} " +
					$"rdx=0x{cpuContext[CpuRegister.Rdx]:X16} rcx=0x{cpuContext[CpuRegister.Rcx]:X16} " +
					$"r8=0x{cpuContext[CpuRegister.R8]:X16} r9=0x{cpuContext[CpuRegister.R9]:X16} " +
                    $"ret=0x{returnRip:X16}" +
                    (mutexOccurrence != 0 ? $" occurrence={mutexOccurrence}" : string.Empty));
			}
		}

		var consumedThreadBlock = false;
		var blockReason = string.Empty;
		var blockContinuation = default(GuestCpuContinuation);
		var hasBlockContinuation = false;
		var blockWakeKey = string.Empty;
		IGuestThreadBlockWaiter? blockWaiter = null;
		var blockDeadlineTimestamp = 0L;
		if (leafGuestState.HasPendingDispatchOutcome)
		{
			consumedThreadBlock = leafGuestState.TryConsumeThreadBlock(
				out blockReason,
				out blockContinuation,
				out hasBlockContinuation,
				out blockWakeKey,
				out blockWaiter,
				out blockDeadlineTimestamp);
		}
		if (consumedThreadBlock && (DsTrace.Hle || DsTrace.Sched))
		{
			NoteDsTraceBlockConsumed(in importStubEntry, returnRip, cpuContext, argPackPtr);
		}
		if (consumedThreadBlock &&
			YieldBlockedImport(argPackPtr, dispatchIndex, returnRip, importStubEntry.Nid, blockReason,
				blockContinuation, hasBlockContinuation, blockWakeKey, blockWaiter, blockDeadlineTimestamp))
		{
			cpuContext[CpuRegister.Rax] = 0uL;
		}
		if (probeLeafReturn)
		{
			Console.Error.WriteLine(
				$"[LOADER][TRACE] leaf-return-probe-exit nid={importStubEntry.Nid} " +
				$"original=0x{returnRip:X16} final=0x{*(ulong*)(argPackPtr + 96):X16} " +
				$"rsp=0x{leafStackPointer:X16} active_slot=0x{ActiveGuestReturnSlotAddress:X16} " +
				$"block={consumedThreadBlock} yield={ActiveGuestThreadYieldRequested}");
		}

		result = cpuContext[CpuRegister.Rax];
		if (_activeGuestThreadState is { } completedGuestThreadState)
		{
			Volatile.Write(ref completedGuestThreadState.LastImportRax, result);
			Volatile.Write(ref completedGuestThreadState.LastImportResultValid, 1);
		}
		return true;
	}

	// SHARPEMU_AGC_BUILDER_LEAF=0 sends every sceAgc builder through the full import path.
	private static readonly bool _builderLeafEnabled = !string.Equals(
		Environment.GetEnvironmentVariable("SHARPEMU_AGC_BUILDER_LEAF"), "0", StringComparison.Ordinal);

	// The command-buffer builders a title calls thousands of times a frame. Each reads its
	// arguments from registers (and, for a few, the first stack slots, which the leaf publishes
	// through RSP), writes its packet into the guest command buffer and returns the packet's
	// address. None blocks or yields. The one thing they can do that a leaf may not is call the
	// buffer's "full" callback, which is guest code: a leaf runs them with
	// CpuContext.DeclineGuestCallbacks set, so they back out before writing anything and the full
	// path repeats the call. A builder that allocates in more than one step has to decline before
	// its first step (see TryDeclineLeaf's callers); the ones listed here were checked for that.
	internal static bool IsAgcBuilderLeafImport(string nid) =>
		nid is
			"q88lQ+GP5Yk" or // sceAgcDcbDrawIndex
			"Yw0jKSqop+E" or // sceAgcDcbDrawIndexAuto
			"B+aG9DUnTKA" or // sceAgcDcbDrawIndexOffset
			"t1vNu082-jM" or // sceAgcDcbDrawIndexIndirect
			"l4fM9K-Lyks" or // sceAgcDcbSetIndexBuffer
			"8N2tmT3jmC8" or // sceAgcDcbSetIndexCount
			"GIIW2J37e70" or // sceAgcDcbSetIndexSize
			"tSBxhAPyytQ" or // sceAgcDcbSetNumInstances
			"pFLArOT53+w" or // sceAgcDcbSetShRegisterDirect
			"LHFXRrlTPD8" or // sceAgcDcbSetCxRegisterDirect
			"w4-d0n60hdo" or // sceAgcDcbSetUcRegisterDirect
			"BVFg3CWU6Eo" or // sceAgcDcbSetCfRegisterRangeDirect
			"n2fD4A+pb+g" or // sceAgcCbSetShRegisterRangeDirect
			"-HOOCn0JY48" or // sceAgcDcbSetShRegistersIndirect
			"ZvwO9euwYzc" or // sceAgcDcbSetCxRegistersIndirect
			"hvUfkUIQcOE" or // sceAgcDcbSetUcRegistersIndirect
			"k3GhuSNmBLU" or // sceAgcCbDispatch
			"CtB+A9-VxO0" or // sceAgcDcbDispatchIndirect
			"j3EtxFkSIhQ" or // sceAgcAcbDispatchIndirect
			"RmaJwLtc8rY" or // sceAgcDcbSetBaseIndirectArgs
			"VmW0Tdpy420" or // sceAgcDcbWaitRegMem
			"htn36gPnBk4" or // sceAgcAcbWaitRegMem
			"i1jyy49AjXU" or // sceAgcDcbWriteData
			"eZ4+17OQz4Q" or // sceAgcAcbWriteData
			"aJf+j5yntiU" or // sceAgcDcbEventWrite
			"cFazmnXpJOE" or // sceAgcAcbEventWrite
			"57labkp+rSQ" or // sceAgcDcbAcquireMem
			"KT-hTp-Ch14" or // sceAgcAcbAcquireMem
			"wr23dPKyWc0";   // sceAgcCbReleaseMem

	/// <summary>
	/// Runs a command-buffer builder with the bookkeeping of a trivial leaf plus the stack pointer
	/// (some builders read their seventh and later arguments from the guest stack), declining -
	/// returning false with nothing written - when the builder would have to call the buffer's
	/// guest callback or when anything that needs the full path is pending.
	/// </summary>
	private unsafe bool TryDispatchBuilderLeaf(
		CpuContext cpuContext,
		in ImportStubEntry importStubEntry,
		nint argPackPtr,
		long dispatchIndex,
		out ulong result)
	{
		result = 0;
		// The full path delivers pending guest exceptions at its safe point and ends a guest that
		// is shutting down; the all-imports and filtered traces see only calls that take it.
		if (!_builderLeafEnabled ||
			_logAllImports ||
			_profileGuestRip ||
			_importFilterSet ||
			Volatile.Read(ref _pendingGuestExceptionCount) != 0 ||
			Volatile.Read(ref _forcedGuestExit) ||
			importStubEntry.Export is not { } export ||
			(export.Target & cpuContext.TargetGeneration) == 0)
		{
			return false;
		}

		cpuContext.Rip = importStubEntry.Address;
		cpuContext[CpuRegister.Rdi] = *(ulong*)argPackPtr;
		cpuContext[CpuRegister.Rsi] = *(ulong*)(argPackPtr + 8);
		cpuContext[CpuRegister.Rdx] = *(ulong*)(argPackPtr + 16);
		cpuContext[CpuRegister.Rcx] = *(ulong*)(argPackPtr + 24);
		cpuContext[CpuRegister.R8] = *(ulong*)(argPackPtr + 32);
		cpuContext[CpuRegister.R9] = *(ulong*)(argPackPtr + 40);
		cpuContext[CpuRegister.Rsp] = ImportStackPointer(argPackPtr);
		cpuContext.ClearRaxWriteFlag();
		cpuContext.GuestCallbackDeclined = false;
		cpuContext.DeclineGuestCallbacks = true;
		int returnValue;
		ImportProfile.MarkBodyStart();
		try
		{
			returnValue = export.Function(cpuContext);
		}
		finally
		{
			cpuContext.DeclineGuestCallbacks = false;
			ImportProfile.MarkBodyEnd();
		}

		if (cpuContext.GuestCallbackDeclined)
		{
			cpuContext.GuestCallbackDeclined = false;
			return false;
		}

		if (!cpuContext.WasRaxWritten)
		{
			cpuContext[CpuRegister.Rax] = unchecked((ulong)returnValue);
		}

		if (returnValue != (int)OrbisGen2Result.ORBIS_GEN2_OK &&
			ShouldLogImportResult(in importStubEntry, (OrbisGen2Result)returnValue, out var mutexOccurrence))
		{
			Console.Error.WriteLine(
				$"[LOADER][WARN] Import#{dispatchIndex} result: {(OrbisGen2Result)returnValue} ({importStubEntry.Nid}) " +
				$"rdi=0x{cpuContext[CpuRegister.Rdi]:X16} rsi=0x{cpuContext[CpuRegister.Rsi]:X16} " +
				$"ret=0x{*(ulong*)(argPackPtr + 96):X16}" +
				(mutexOccurrence != 0 ? $" occurrence={mutexOccurrence}" : string.Empty));
		}

		result = cpuContext[CpuRegister.Rax];
		return true;
	}

	private static readonly bool _disableTrivialLeafDispatch = string.Equals(
		Environment.GetEnvironmentVariable("SHARPEMU_DISABLE_TRIVIAL_LEAF"), "1", StringComparison.Ordinal);

	// Tiny exports called millions of times per second, where the ~250ns of full
	// import bookkeeping costs more than the export itself. Each one reads only
	// argument registers (RDI..R9) and thread-local state, returns in RAX, never
	// blocks, yields, calls back into the guest or reads the guest stack.
	// Exports that read only argument registers, never block, never read a
	// stack argument and never call back into guest code. DispatchTrivialLeaf
	// runs them without the import-boundary bookkeeping the general path owes a
	// call that might park the thread or unwind through it.
	//
	// Adding one here is worth real time: the import profile measures the
	// gateway around sceSystemGestureGetTouchEventsCount at 302 ns against a
	// 23 ns export body, over 12.4 million calls in a two-minute Quake run.
	// Every entry below was checked for those four properties - a poll that
	// takes a host lock still qualifies, because the lock is the emulator's own
	// and cannot park the guest thread.
	// Queue-level reads only inspect the context/device counters and write two register-
	// addressed outputs. They neither park the guest nor invoke guest callbacks. The
	// dispatch benchmark removes the gateway allocation; =0 retains the full path.
	private static readonly bool _audioQueueLeafEnabled =
		Environment.GetEnvironmentVariable("SHARPEMU_AUDIO_OUT2_QUEUE_LEAF") != "0";

	internal static bool IsTrivialLeafImport(string nid) =>
		(_audioQueueLeafEnabled && nid is "R7d0F1g2qsU" or "Q8DZkKQ-SYc") ||
		nid is
			"0-KXaS70xy4" or // pthread_getspecific
			"eoht7mQOCmo" or // scePthreadGetspecific
			"EI-5-jlq2dE" or // scePthreadGetthreadid
			"3eqs37G74-s" or // pthread_getthreadid_np
			"BNowx2l588E" or // sceKernelGetProcessTimeCounterFrequency
			"fgxnMeTNUtY" or // sceKernelGetProcessTimeCounter
			"4J2sUJmuHZQ" or // sceKernelGetProcessTime
			"-2IRUCO--PM" or // sceKernelReadTsc
			"1j3S3n-tTW4" or // sceKernelGetTscFrequency
			"ob5xAW4ln-0" or // strchr
			"9yDWMxEFdJU" or // strrchr
			"V++UgBtQhn0" or // sceAgcGetDataPacketPayloadAddress
			"d-6uF9sZDIU" or // sceAgcSetCxRegIndirectPatchAddRegisters
			"z2duB-hHQSM" or // sceAgcSetShRegIndirectPatchAddRegisters
			"vRoArM9zaIk" or // sceAgcSetUcRegIndirectPatchAddRegisters
			"D9sr1xGUriE" or // sceAgcCreatePrimState: register arguments, guest reads and writes only
			// Per-frame polls a title runs on every input and playback tick.
			"h8uongcBNVs" or // sceSystemGestureGetTouchEventsCount
			"n88vx3C5nW8" or // gettimeofday
			"lLMT9vJAck0" or // clock_gettime
			"UbQoYawOsfY" or // sceAvPlayerIsActive
			"JdksQu8pNdQ" or // sceAvPlayerGetVideoDataEx
			"YndgXqQVV7c";   // scePadReadState

	private unsafe ulong DispatchTrivialLeaf(
		CpuContext cpuContext,
		in ImportStubEntry importStubEntry,
		nint argPackPtr,
		long dispatchIndex)
	{
		// Polling loops on the host main thread use the time queries as loop-guard
		// boundaries; keep resetting the pattern so skipping the guard here cannot
		// turn a legitimate time-polling loop into a forced exit.
		if (importStubEntry.IsLoopGuardBoundary && !GuestThreadExecution.IsGuestThread)
		{
			ResetImportLoopPattern();
		}

		cpuContext.Rip = importStubEntry.Address;
		cpuContext[CpuRegister.Rdi] = *(ulong*)argPackPtr;
		cpuContext[CpuRegister.Rsi] = *(ulong*)(argPackPtr + 8);
		cpuContext[CpuRegister.Rdx] = *(ulong*)(argPackPtr + 16);
		cpuContext[CpuRegister.Rcx] = *(ulong*)(argPackPtr + 24);
		cpuContext[CpuRegister.R8] = *(ulong*)(argPackPtr + 32);
		cpuContext[CpuRegister.R9] = *(ulong*)(argPackPtr + 40);
		cpuContext.ClearRaxWriteFlag();
		var returnValue = importStubEntry.Export!.Function(cpuContext);
		if (!cpuContext.WasRaxWritten)
		{
			cpuContext[CpuRegister.Rax] = unchecked((ulong)returnValue);
		}

        if (returnValue != (int)OrbisGen2Result.ORBIS_GEN2_OK &&
            ShouldLogImportResult(in importStubEntry, (OrbisGen2Result)returnValue, out var mutexOccurrence))
        {
            Console.Error.WriteLine(
                $"[LOADER][WARN] Import#{dispatchIndex} result: {(OrbisGen2Result)returnValue} ({importStubEntry.Nid}) " +
                $"rdi=0x{cpuContext[CpuRegister.Rdi]:X16} rsi=0x{cpuContext[CpuRegister.Rsi]:X16} " +
                $"ret=0x{*(ulong*)(argPackPtr + 96):X16}" +
                (mutexOccurrence != 0 ? $" occurrence={mutexOccurrence}" : string.Empty));
        }

		return cpuContext[CpuRegister.Rax];
	}

	private bool MatchesImportFilter(in ImportStubEntry entry)
	{
		var filter = _importFilter;
		if (string.IsNullOrWhiteSpace(filter))
		{
			return false;
		}

		if (entry.Export is { } export &&
			(export.LibraryName.Contains(filter, StringComparison.OrdinalIgnoreCase) ||
			export.Name.Contains(filter, StringComparison.OrdinalIgnoreCase)))
		{
			return true;
		}

		return entry.Nid.Contains(filter, StringComparison.OrdinalIgnoreCase);
	}

	// The leaf line carries rax as well as the arguments: what a status import
	// answers is usually the whole question being asked of it.
	private static void TraceLeafImport(
		in ImportStubEntry entry,
		long dispatchIndex,
		ulong arg0,
		ulong arg1,
		ulong arg2,
		ulong arg3,
		ulong returnRip,
		ulong result)
	{
		var library = entry.Export?.LibraryName ?? "?";
		var name = entry.Export?.Name ?? entry.Nid;
		Console.Error.WriteLine(
			$"[LOADER][TRACE] Import#{dispatchIndex}: {library}:{name} ({entry.Nid}) leaf " +
			$"rdi=0x{arg0:X16} rsi=0x{arg1:X16} rdx=0x{arg2:X16} rcx=0x{arg3:X16} " +
			$"ret=0x{returnRip:X16} rax=0x{result:X16}");
	}

	internal static bool IsNoBlockLeafImport(string nid) =>
		nid is
			"8aI7R7WaOlc" or // sceAmprCommandBufferConstructor
			"a8uLzYY--tM" or // sceAmprAprCommandBufferConstructor
			"Qs1xtplKo0U" or // sceAmprAprCommandBufferDestructor
			"GuchCTefuZw" or // sceAmprCommandBufferDestructor
			"N-FSPA4S3nI" or // sceAmprCommandBufferSetBuffer
			"baQO9ez2gL4" or // sceAmprCommandBufferReset
			"ULvXMDz56po" or // sceAmprCommandBufferClearBuffer
			"mQ16-QdKv7k" or // sceAmprAprCommandBufferReadFile
			"vWU-odnS+fU" or // sceAmprMeasureCommandSizeReadFile
			"sSAUCCU1dv4" or // sceAmprMeasureCommandSizeWriteKernelEventQueue_04_00
			"C+IEj+BsAFM" or // sceAmprMeasureCommandSizeWriteAddressOnCompletion
            "4fgtGfXDrFc" or // sceAmprMeasureCommandSizeWriteAddress_04_00
			"tZDDEo2tE5k" or // sceAmprCommandBufferGetSize
			"GnxKOHEawhk" or // sceAmprCommandBufferGetCurrentOffset
			"gzndltBEzWc" or // sceAmprCommandBufferGetNumCommands
			"H896Pt-yB4I" or // sceAmprCommandBufferWriteKernelEventQueue_04_00
			"sJXyWHjP-F8" or // sceAmprCommandBufferWriteAddressOnCompletion
            "j0+3uJMxYJY" or // sceAmprCommandBufferWriteAddress_04_00
			"mPpPxv5CZt4" or // sceSystemServiceGetHdrToneMapLuminance
			"1FZBKy8HeNU" or // sceVideoOutGetVblankStatus
			"ASoW5WE-UPo" or // sceKernelAprSubmitCommandBufferAndGetResult
			"eE4Szl8sil8" or // sceKernelAprSubmitCommandBuffer
			"qvMUCyyaCSI" or // sceKernelAprSubmitCommandBufferAndGetId
			"Q2V+iqvjgC0" or // vsnprintf
			"AV6ipCNa4Rw" or // strcasecmp
			"viiwFMaNamA" or // strstr
			"q1cHNfGycLI" or // scePadRead
			"xk0AcarP3V4" or // scePadOpen
			"yH17Q6NWtVg" or // sceUserServiceGetEvent
			"D-CzAxQL0XI" or // sceUserServiceGetPlatformPrivacySetting
			"K-jXhbt2gn4" or // scePthreadMutexTrylock
			// Hot memory leaves: skip non-NoBlock call-frame bookkeeping on top of TryCopy.
			"Q3VBxCXhUHs" or // memcpy
			"+P6FRGH4LfA" or // memmove
			"DfivPArhucg" or // memcmp
			"8zTFvBIAIN8";   // memset

	private bool ShouldLogImportResult(in ImportStubEntry entry, OrbisGen2Result result, out int mutexOccurrence)
	{
        mutexOccurrence = 0;
		var resultValue = unchecked((int)result);
		if (resultValue > 0)
		{
			return false;
		}

        // Preserve the first self-lock warnings and sample repeats without changing the guest result.
        var nid = entry.Nid;
        if (result == OrbisGen2Result.ORBIS_GEN2_ERROR_DEADLOCK && nid is "9UK1vLZQft4" or "7H0iTOciTLo")
        {
            return ShouldSampleImportResult(nid, resultValue, out mutexOccurrence);
        }

        if ((nid is "2Z+PpY6CaJg" or "tn3VlD0hG60") &&
            (result is OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT or OrbisGen2Result.ORBIS_GEN2_ERROR_PERMISSION_DENIED))
        {
            return ShouldSampleImportResult(nid, resultValue, out mutexOccurrence);
        }

		// Routine failures - a trylock reporting BUSY, a file probe reporting
		// NOT_FOUND, a timed wait timing out - are the common case on this path,
		// and deciding used to cost thirteen eagerly evaluated string comparisons
		// against the NID. The one code each of those imports expects is resolved
		// at stub setup, so the decision is now a single integer compare.
		// sceSaveDataConvert reports a save directory that is missing or already in the current format; titles
		// then mount it as usual. Two codes, so it stays outside the one-code table; the code is compared first.
		var expectedSaveDataNoConversion =
			(resultValue == unchecked((int)0x809F0008) || resultValue == unchecked((int)0x809F001E)) &&
			string.Equals(nid, "2mfSRGdshtk", StringComparison.Ordinal);
		if (resultValue != entry.ExpectedBenignResult && !expectedSaveDataNoConversion)
		{
			return ShouldSampleImportResult(nid, resultValue, out mutexOccurrence);
		}

		if (!_logExpectedImportResults)
		{
			return false;
		}

        return ShouldSampleImportResult(nid, resultValue, out _);
    }

    private bool ShouldSampleImportResult(string nid, int resultValue, out int count)
    {
		var key = nid + "\0" + resultValue;
		lock (_importResultLogSampleGate)
		{
			_importResultLogSamples.TryGetValue(key, out count);
			count++;
			_importResultLogSamples[key] = count;
		}

		return count <= 8 || count % 10000 == 0;
	}

	// Read once: these gate per-dispatch work, so a getenv on the call itself
	// cost more than the diagnostic it guards.
	private static readonly bool _logExpectedImportResults =
		string.Equals(
			Environment.GetEnvironmentVariable("SHARPEMU_LOG_EXPECTED_IMPORT_RESULTS"),
			"1",
			StringComparison.Ordinal);

	private static readonly bool _ignoreStackCheck =
		string.Equals(
			Environment.GetEnvironmentVariable("SHARPEMU_IGNORE_STACK_CHK"),
			"1",
			StringComparison.Ordinal);

	private static readonly bool _logIl2CppException =
		string.Equals(
			Environment.GetEnvironmentVariable("SHARPEMU_LOG_IL2CPP_EXCEPTION"),
			"1",
			StringComparison.Ordinal);

	private bool IsLeafImport(string nid)
	{
		if (nid == "1jfXLRVzisc")
		{
			return !_logUsleep;
		}

		// These leaf operations cannot park the current guest thread. Unlocks may
		// wake another cooperative thread, but the scheduler drain is independent
		// of the caller's import-boundary bookkeeping.
		return nid is
			"tn3VlD0hG60" or // scePthreadMutexUnlock
			"2Z+PpY6CaJg" or // pthread_mutex_unlock
			"EgmLo6EWgso" or // scePthreadRwlockUnlock
			"+L98PIbGttk" or // pthread_rwlock_unlock
			"8aI7R7WaOlc" or // sceAmprCommandBufferConstructor
			"zgXifHT9ErY" or // sceVideoOutIsFlipPending
			"V++UgBtQhn0" or // sceAgcGetDataPacketPayloadAddress
			"qj7QZpgr9Uw" or // Graphics context-state operation
			"LtTouSCZjHM" or // sceAgcCbNop
			"k3GhuSNmBLU" or // sceAgcCbDispatch
			"UZbQjYAwwXM" or // sceAgcCbSetShRegistersDirect
			"n2fD4A+pb+g" or // sceAgcCbSetShRegisterRangeDirect
			"t1vNu082-jM" or // sceAgcDcbDrawIndexIndirect
			"JrtiDtKeS38" or // sceAgcAcbResetQueue
			"cFazmnXpJOE" or // sceAgcAcbEventWrite
			"KT-hTp-Ch14" or // sceAgcAcbAcquireMem
			"htn36gPnBk4" or // sceAgcAcbWaitRegMem
			"eZ4+17OQz4Q" or // sceAgcAcbWriteData
			"j3EtxFkSIhQ" or // sceAgcAcbDispatchIndirect
			"gSRnr79F8tQ" or // sceAgcDriverSubmitAcb
			"i1jyy49AjXU" or // sceAgcDcbWriteData
			"VmW0Tdpy420" or // sceAgcDcbWaitRegMem
			"WmAc2MEj6Io" or // sceAgcDcbDmaData
			"rUuVjyR+Rd4" or // sceAgcDcbGetLodStatsGetSize
			"vuSXe69VILM" or // sceAgcDcbGetLodStats
			"RmaJwLtc8rY" or // sceAgcDcbSetBaseIndirectArgs
			"CtB+A9-VxO0" or // sceAgcDcbDispatchIndirect
			"+kSrjIVxKFE" or // sceAgcDcbPushMarker
			"H7uZqCoNuWk" or // sceAgcDcbPopMarker
			"IxYiarKlXxM" or // sceAgcDmaDataPatchSetDstAddressOrOffset
			"3KDcnM3lrcU" or // sceAgcWaitRegMemPatchAddress
			"n485EBnIWmk" or // sceAgcWaitRegMemPatchCompareFunction
			"7nOoijNPvEU" or // sceAgcWaitRegMemPatchReference
			"hXAnLgDHCoI" or // sceAgcWaitRegMemPatchMask
			"0fWWK5uG9rQ" or // sceAgcQueueEndOfPipeActionPatchAddress
			"J8YCgfKAMQs" or // sceAgcQueueEndOfPipeActionPatchGcrCntl
			"MlEw1feXcjg" or // sceAgcQueueEndOfPipeActionPatchData
			"T9fjQIINoeE" or // sceAgcQueueEndOfPipeActionPatchType
			"a8uLzYY--tM" or
			"Qs1xtplKo0U" or
			"GuchCTefuZw" or
			"N-FSPA4S3nI" or
			"baQO9ez2gL4" or
			"ULvXMDz56po" or
			"mQ16-QdKv7k" or
			"vWU-odnS+fU" or
			"sSAUCCU1dv4" or
			"C+IEj+BsAFM" or
            "4fgtGfXDrFc" or
			"tZDDEo2tE5k" or
			"GnxKOHEawhk" or
			"gzndltBEzWc" or
			"H896Pt-yB4I" or
			"sJXyWHjP-F8" or
            "j0+3uJMxYJY" or
			"mPpPxv5CZt4" or
			"1FZBKy8HeNU" or
			"ASoW5WE-UPo" or
			"eE4Szl8sil8" or
			"qvMUCyyaCSI" or
			"Vo5V8KAwCmk" or // sceSystemServiceHideSplashScreen
			"TywrFKCoLGY" or // sceSaveDataInitialize3
			"dyIhnXq-0SM" or // sceSaveDataDirNameSearch
			"ZP4e7rlzOUk" or // sceSaveDataMount3
			"ERKzksauAJA" or // sceSaveDataDialogGetStatus
			"KK3Bdg1RWK0" or // sceSaveDataDialogUpdateStatus
			"en7gNVnh878" or // sceSaveDataDialogIsReadyToDisplay
			"jO8DM8oyego" or // sceNpEntitlementAccessInitialize
			"TFyU+KFBv54" or // sceNpEntitlementAccessGetAddcontEntitlementInfoList
			"27bAgiJmOh0" or // pthread_cond_timedwait
			"iQw3iQPhvUQ" or // sceNetCtlCheckCallback
			"Q2V+iqvjgC0" or // vsnprintf
			"j4ViWNHEgww" or // strlen
			"5jNubw4vlAA" or // strnlen
			"LHMrG7e8G78" or // wcslen
			"WkkeywLJcgU" or // wcslen
			"Ovb2dSJOAuE" or // strcmp
			"aesyjrHVWy4" or // strncmp
			"AV6ipCNa4Rw" or // strcasecmp
			"viiwFMaNamA" or // strstr
			"pNtJdE3x49E" or // wcscmp
			"fV2xHER+bKE" or // wcscoll
			"E8wCoUEbfzk" or // wcsncmp
			"Q3VBxCXhUHs" or // memcpy
			"+P6FRGH4LfA" or // memmove
			"DfivPArhucg" or // memcmp
			"ytQULN-nhL4" or // pthread_rwlock_init
			"6ULAa0fq4jA" or // scePthreadRwlockInit
			"1471ajPzxh0" or // pthread_rwlock_destroy
			"BB+kb08Tl9A" or // scePthreadRwlockDestroy
			// rwlock rd/wr lock removed (can block); init/destroy/unlock stay.
			"aI+OeCz8xrQ" or // scePthreadSelf
			"EotR8a3ASf4" or // pthread_self
			"eoht7mQOCmo" or // scePthreadGetspecific
			"0-KXaS70xy4" or // pthread_getspecific
			"+BzXYkqYeLE" or // scePthreadSetspecific
			"WrOLvHU0yQM" or // pthread_setspecific
			"vz+pg2zdopI" or // sceKernelGetEventUserData
			"mJ7aghmgvfc" or // sceKernelGetEventId
			"23CPPI1tyBY" or // sceKernelGetEventFilter
			"kwGyyjohI50";   // sceKernelGetEventData
	}

	private long NextImportDispatchIndex(GuestThreadExecution.ThreadState state)
	{
		if (!ReferenceEquals(state.ImportCounterOwner, this) ||
			state.NextImportDispatchIndex >= state.ImportDispatchBlockEnd)
		{
			var blockEnd = Interlocked.Add(ref _importDispatchCount, ImportDispatchBlockSize);
			state.ImportCounterOwner = this;
			state.NextImportDispatchIndex = blockEnd - ImportDispatchBlockSize + 1;
			state.ImportDispatchBlockEnd = blockEnd + 1;
		}

		return state.NextImportDispatchIndex++;
	}

	private void TraceImportFrameChain(CpuContext context, long dispatchIndex)
	{
		var frame = context[CpuRegister.Rbp];
		for (int i = 0; i < 16; i++)
		{
			if (!context.TryReadUInt64(frame, out var next) ||
				!context.TryReadUInt64(frame + sizeof(ulong), out var returnRip))
			{
				break;
			}

			var symbol = TryFormatNearestRuntimeSymbol(returnRip, out var formatted)
				? $" [{formatted}]"
				: string.Empty;
			Console.Error.WriteLine(
				$"[LOADER][TRACE] ImportFrame#{dispatchIndex}.{i}: rbp=0x{frame:X16} ret=0x{returnRip:X16}{symbol} next=0x{next:X16}");
			if (next <= frame || next - frame > 0x100000)
			{
				break;
			}

			frame = next;
		}
	}

	// A stop can arrive while a leaf body runs. Only ordinary guest returns may
	// be redirected here: preserve already prepared exits, blocks and context transfers.
	// Failed redirects retain the existing behavior; this is not a quiescence fence.
	private unsafe ulong CompleteLeafImportShutdown(CpuContext context, nint argPackPtr, ulong result)
	{
		if (!Volatile.Read(ref _forcedGuestExit)) return result;
		var state = GuestThreadExecution.State;
		if (ActiveGuestThreadYieldRequested || state.HasPendingDispatchOutcome || state.PreparedContextTransferStub != 0)
			return result;
		if (!TryEndGuestSliceForShutdown(argPackPtr)) return result;
		context[CpuRegister.Rax] = 1uL;
		return 1uL;
	}

	// Returns the import straight to the host entry stub, which ends this guest slice.
	private unsafe bool TryEndGuestSliceForShutdown(nint argPackPtr)
	{
		// The session-wide request also makes ActiveForcedGuestExit true;
		// check whether this particular slice has redirected separately.
		if (!Volatile.Read(ref _forcedGuestExit) || !HasActiveExecutionThread || _activeForcedGuestExit)
		{
			return false;
		}

		ulong sentinel = ActiveEntryReturnSentinelRip;
		if (sentinel < 65536 || !TryPatchActiveGuestReturnSlot(sentinel))
		{
			return false;
		}

		*(ulong*)(argPackPtr + 96) = sentinel;
		// A worker/nested callback redirect alone cannot certify the main entry's return.
		if (Volatile.Read(ref _hostShutdownEntryInFlight) != 0 && ReferenceEquals(_activeCpuContext, _cpuContext))
			Interlocked.Exchange(ref _hostShutdownEntryRedirected, 1);
		ActiveForcedGuestExit = true;
		return true;
	}

	private unsafe bool TryForceGuestExitToHostStub(nint argPackPtr, long dispatchIndex, ulong returnRip, string nid)
	{
		ulong num = ActiveEntryReturnSentinelRip;
		if (num < 65536 || !TryPatchActiveGuestReturnSlot(num))
		{
			return false;
		}
		try
		{
			*(ulong*)(argPackPtr + 96) = num;
		}
		catch
		{
			return false;
		}
		ActiveForcedGuestExit = true;
		LastError = $"Detected repeating import loop at import#{dispatchIndex} ({nid}) and forced guest exit.";
		Console.Error.WriteLine($"[LOADER][ERROR] Import-loop guard fired at import#{dispatchIndex}: nid={nid} ret=0x{returnRip:X16} -> host_exit=0x{num:X16}");
		DumpRecentImportTrace();
		return true;
	}

	private unsafe bool TryCompleteGuestEntryToHostStub(nint argPackPtr, long dispatchIndex, ulong returnRip, string nid, string reason, ulong value)
	{
		ulong hostExit = ActiveEntryReturnSentinelRip;
		if (hostExit < 65536 || !TryPatchActiveGuestReturnSlot(hostExit))
		{
			return false;
		}
		try
		{
			*(ulong*)(argPackPtr + 96) = hostExit;
		}
		catch
		{
			return false;
		}
		Console.Error.WriteLine(
			$"[LOADER][INFO] Guest entry exit at import#{dispatchIndex}: nid={nid} ret=0x{returnRip:X16} reason={reason} value=0x{value:X16}");
		return true;
	}

	private bool YieldBlockedImport(nint argPackPtr, long dispatchIndex, ulong returnRip, string nid, string reason,
		in GuestCpuContinuation continuation, bool hasContinuation, string wakeKey, IGuestThreadBlockWaiter? waiter, long deadline)
	{
		try
		{
			var yielded = TryYieldGuestThreadToHostStub(argPackPtr, dispatchIndex, returnRip, nid, reason);
			if (yielded && hasContinuation && RegisterBlockedGuestThreadContinuation(
				GuestThreadExecution.CurrentGuestThreadHandle, continuation, wakeKey, waiter, deadline))
			{
				waiter = null; // The thread table now owns the continuation.
			}
			return yielded;
		}
		finally
		{
			waiter?.Abandon();
		}
	}

	private unsafe bool TryYieldGuestThreadToHostStub(nint argPackPtr, long dispatchIndex, ulong returnRip, string nid, string reason)
	{
		ulong hostExit = ActiveEntryReturnSentinelRip;
		if (hostExit < 65536 || !TryPatchActiveGuestReturnSlot(hostExit))
		{
			return false;
		}
		try
		{
			*(ulong*)(argPackPtr + 96) = hostExit;
		}
		catch
		{
			return false;
		}

		ActiveGuestThreadYieldRequested = true;
		ActiveGuestThreadYieldReason = string.IsNullOrWhiteSpace(reason) ? nid : reason;
		if (_logGuestThreads)
		{
			Console.Error.WriteLine(
				$"[LOADER][INFO] Guest thread yield at import#{dispatchIndex}: nid={nid} ret=0x{returnRip:X16} reason={ActiveGuestThreadYieldReason}");
		}
		return true;
	}

	private bool TryPatchActiveGuestReturnSlot(ulong hostExit)
	{
		ulong returnSlotAddress = ActiveGuestReturnSlotAddress;
		return returnSlotAddress != 0 &&
			ActiveCpuContext is not null &&
			ActiveCpuContext.TryWriteUInt64(returnSlotAddress, hostExit);
	}

	private bool ShouldForceGuestExitOnImportLoop(in ImportStubEntry entry, ulong returnRip, long dispatchIndex, ulong arg0, ulong arg1)
	{
		if (dispatchIndex < 1200)
		{
			return false;
		}
		if (_disableImportLoopGuard || _importLoopGuardSeconds <= 0)
		{
			return false;
		}
		if (entry.IsLoopGuardBoundary)
		{
			ResetImportLoopPattern();
			return false;
		}
		var value = entry.NidHash;
		RecordImportLoopSignature(value, returnRip, BuildImportLoopSignature(value, returnRip, arg0, arg1));
		// The O(period x repeats) pattern scan is a boot/hang watchdog, not a
		// steady-state feature; sampling every 256th dispatch keeps its cost
		// off the hot path while still tripping within a couple of thousand
		// dispatches of a genuine import loop.
		if ((dispatchIndex & 0xFF) != 0)
		{
			return false;
		}
		if (!HasRepeatingImportLoopPattern())
		{
			if (_importLoopPatternHits > 0)
			{
				_importLoopPatternHits--;
			}
			if (_importLoopPatternHits == 0)
			{
				_importLoopPatternStartTimestamp = 0;
			}
			return false;
		}
		if (_importLoopPatternStartTimestamp == 0)
		{
			_importLoopPatternStartTimestamp = Stopwatch.GetTimestamp();
		}
		_importLoopPatternHits++;
		if (_importLoopPatternHits < 6)
		{
			return false;
		}

		var elapsedTicks = Stopwatch.GetTimestamp() - _importLoopPatternStartTimestamp;
		return elapsedTicks >= (long)(_importLoopGuardSeconds * Stopwatch.Frequency);
	}

	private static bool IsImportLoopGuardBoundary(string nid) =>
		nid is
			"1jfXLRVzisc" or // sceKernelUsleep
			"1j3S3n-tTW4" or // sceKernelGetTscFrequency (polling/time base query)
			"WKAXJ4XBPQ4" or // scePthreadCondWait
			"BmMjYxmew1w" or // scePthreadCondTimedwait
			"Op8TBGY5KHg" or // pthread_cond_wait
			"27bAgiJmOh0" or // pthread_cond_timedwait
			"Zxa0VhQVTsk" or // sceKernelWaitSema
			"n88vx3C5nW8" or // gettimeofday
			"lLMT9vJAck0" or // clock_gettime
			"-2IRUCO--PM" or // sceKernelReadTsc
			"4J2sUJmuHZQ" or // sceKernelGetProcessTime
			"fgxnMeTNUtY" or // sceKernelGetProcessTimeCounter
			"yH17Q6NWtVg";   // sceUserServiceGetEvent (non-blocking event poll)

	private void ResetImportLoopPattern()
	{
		_importLoopPatternHits = 0;
		_importLoopPatternStartTimestamp = 0;
		_importLoopSignatureCount = 0;
		_importLoopSignatureWriteIndex = 0;
	}

	private static int GetImportLoopGuardSeconds()
	{
		if (int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_IMPORT_LOOP_GUARD_SECONDS"), out var seconds))
		{
			return Math.Max(0, seconds);
		}

		return DefaultImportLoopGuardSeconds;
	}

	private ulong BuildImportLoopSignature(ulong nidHash, ulong returnRip, ulong arg0, ulong arg1)
	{
		ulong num = returnRip >> 2;
		ulong num2 = ((arg0 >> 4) * 11400714819323198485uL) ^ ((arg1 >> 4) * 14029467366897019727uL);
		return num ^ nidHash * 11400714819323198485uL ^ num2;
	}

	private void RecordImportLoopSignature(ulong nidHash, ulong returnRip, ulong signature)
	{
		_importLoopSignatures[_importLoopSignatureWriteIndex] = signature;
		_importLoopNidHashes[_importLoopSignatureWriteIndex] = nidHash;
		_importLoopReturnRips[_importLoopSignatureWriteIndex] = returnRip;
		_importLoopSignatureWriteIndex = (_importLoopSignatureWriteIndex + 1) % _importLoopSignatures.Length;
		if (_importLoopSignatureCount < _importLoopSignatures.Length)
		{
			_importLoopSignatureCount++;
		}
	}

	private bool HasRepeatingImportLoopPattern()
	{
		int num = _importLoopSignatureCount;
		if (num < 96)
		{
			return false;
		}
		int num2 = Math.Min(48, num / 4);
		for (int i = 6; i <= num2; i++)
		{
			if (HasRepeatingImportLoopPattern(i, 4))
			{
				return true;
			}
		}
		return false;
	}

	private bool HasRepeatingImportLoopPattern(int period, int repeats)
	{
		int num = period * repeats;
		if (period <= 0 || repeats < 2 || _importLoopSignatureCount < num)
		{
			return false;
		}
		for (int i = 0; i < period; i++)
		{
			ulong importLoopSignatureFromTail = GetImportLoopSignatureFromTail(i);
			for (int j = 1; j < repeats; j++)
			{
				if (GetImportLoopSignatureFromTail(i + j * period) != importLoopSignatureFromTail)
				{
					return false;
				}
			}
		}
		return IsSevereImportLoopPattern(num);
	}

	private ulong GetImportLoopSignatureFromTail(int offset)
	{
		int num = _importLoopSignatureWriteIndex - 1 - offset;
		while (num < 0)
		{
			num += _importLoopSignatures.Length;
		}
		return _importLoopSignatures[num % _importLoopSignatures.Length];
	}

	private bool IsSevereImportLoopPattern(int sampleCount)
	{
		int num = CountDistinctImportLoopValuesFromTail(_importLoopNidHashes, sampleCount, 3);
		if (num > 2)
		{
			return false;
		}
		int num2 = CountDistinctImportLoopValuesFromTail(_importLoopReturnRips, sampleCount, 3);
		if (num2 > 2)
		{
			return false;
		}
		int num3 = Math.Min(_importLoopSignatureCount, Math.Max(sampleCount * 8, ImportLoopWideDiversityWindow));
		if (num3 <= sampleCount)
		{
			return true;
		}
		if (CountDistinctImportLoopValuesFromTail(_importLoopNidHashes, num3, 3) > 2)
		{
			return false;
		}
		return CountDistinctImportLoopValuesFromTail(_importLoopReturnRips, num3, 3) <= 2;
	}

	private int CountDistinctImportLoopValuesFromTail(ulong[] source, int sampleCount, int stopAfter)
	{
		int num = Math.Min(sampleCount, _importLoopSignatureCount);
		int num2 = 0;
		for (int i = 0; i < num; i++)
		{
			ulong importLoopValueFromTail = GetImportLoopValueFromTail(source, i);
			bool flag = false;
			for (int j = 0; j < i; j++)
			{
				if (GetImportLoopValueFromTail(source, j) == importLoopValueFromTail)
				{
					flag = true;
					break;
				}
			}
			if (!flag && ++num2 >= stopAfter)
			{
				return num2;
			}
		}
		return num2;
	}

	private ulong GetImportLoopValueFromTail(ulong[] source, int offset)
	{
		int num = _importLoopSignatureWriteIndex - 1 - offset;
		while (num < 0)
		{
			num += source.Length;
		}
		return source[num % source.Length];
	}

	private bool ShouldSuppressStrlenTrace(string nid)
	{
		return string.Equals(nid, "j4ViWNHEgww", StringComparison.Ordinal) && !_logStrlenImports;
	}

	private void TrackDistinctImportNid(string nid)
	{
		if (string.IsNullOrWhiteSpace(nid) || string.Equals(_lastDistinctImportNid, nid, StringComparison.Ordinal))
		{
			return;
		}
		_lastDistinctImportNid = nid;
		_distinctImportNidHistory[_distinctImportNidHistoryWriteIndex] = nid;
		_distinctImportNidHistoryWriteIndex = (_distinctImportNidHistoryWriteIndex + 1) % _distinctImportNidHistory.Length;
		if (_distinctImportNidHistoryCount < _distinctImportNidHistory.Length)
		{
			_distinctImportNidHistoryCount++;
		}
	}

	private void TrackStrlenPrelude(string nid, long dispatchIndex, ulong returnRip)
	{
		if (!string.Equals(nid, "j4ViWNHEgww", StringComparison.Ordinal))
		{
			_consecutiveStrlenImports = 0;
			_strlenPreludeLogged = false;
			return;
		}
		_consecutiveStrlenImports++;
		if (_strlenPreludeLogged || _consecutiveStrlenImports < 24)
		{
			return;
		}
		_strlenPreludeLogged = true;
		List<string> list = GetRecentDistinctImportPrelude(maxCount: 5, skipNid: "j4ViWNHEgww");
		if (list.Count == 0)
		{
			Console.Error.WriteLine($"[LOADER][WARNING] Import#{dispatchIndex}: detected strlen burst (count={_consecutiveStrlenImports}) ret=0x{returnRip:X16}; no prelude NIDs recorded.");
			return;
		}
		Console.Error.WriteLine($"[LOADER][WARNING] Import#{dispatchIndex}: detected strlen burst (count={_consecutiveStrlenImports}) ret=0x{returnRip:X16}; last5_nids={string.Join(" -> ", list)}");
	}

	private List<string> GetRecentDistinctImportPrelude(int maxCount, string skipNid)
	{
		List<string> list = new List<string>(maxCount);
		if (maxCount <= 0 || _distinctImportNidHistoryCount == 0)
		{
			return list;
		}
		HashSet<string> hashSet = new HashSet<string>(StringComparer.Ordinal);
		for (int i = 0; i < _distinctImportNidHistoryCount && list.Count < maxCount; i++)
		{
			int num = _distinctImportNidHistoryWriteIndex - 1 - i;
			while (num < 0)
			{
				num += _distinctImportNidHistory.Length;
			}
			string text = _distinctImportNidHistory[num % _distinctImportNidHistory.Length];
			if (string.IsNullOrWhiteSpace(text) || string.Equals(text, skipNid, StringComparison.Ordinal) || !hashSet.Add(text))
			{
				continue;
			}
			if (_moduleManager.TryGetExport(text, out ExportedFunction export))
			{
				list.Add($"{export.LibraryName}:{export.Name}({text})");
			}
			else
			{
				list.Add(text);
			}
		}
		list.Reverse();
		return list;
	}

	private static ulong StableHash64(string text)
	{
		ulong num = 14695981039346656037uL;
		for (int i = 0; i < text.Length; i++)
		{
			num ^= text[i];
			num *= 1099511628211uL;
		}
		return num;
	}

	/// <summary>
	/// sceKernelDlsym(handle, symbol, void** addr): 0, EFAULT for a missing
	/// symbol or out pointer, ESRCH when the symbol is not found. With
	/// <paramref name="minusOneOnFailure"/> (the bootstrap bridge), failures
	/// keep the historical rax = -1.
	/// </summary>
	private OrbisGen2Result DispatchKernelDynlibDlsym(bool minusOneOnFailure = false)
	{
		var cpuContext = ActiveCpuContext;
		if (cpuContext == null)
		{
			return OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
		}

		OrbisGen2Result Fail(int errno)
		{
			if (minusOneOnFailure)
			{
				cpuContext[CpuRegister.Rax] = ulong.MaxValue;
				return OrbisGen2Result.ORBIS_GEN2_OK;
			}

			var code = OrbisErrno.ToSceKernelError(errno);
			cpuContext[CpuRegister.Rax] = unchecked((ulong)(long)code);
			return (OrbisGen2Result)code;
		}

		ulong symbolNameAddress = cpuContext[CpuRegister.Rsi];
		ulong outputAddress = cpuContext[CpuRegister.Rdx];
		if (symbolNameAddress == 0 || outputAddress == 0 ||
			!TryReadAsciiZ(symbolNameAddress, 512, out var symbolName))
		{
			return Fail(OrbisErrno.EFAULT);
		}
		var moduleHandle = unchecked((int)cpuContext[CpuRegister.Rdi]);
		if (!TryResolveDlsymAddress(moduleHandle, symbolName, out var resolvedAddress))
		{
			Console.Error.WriteLine(
				$"[LOADER][WARN] sceKernelDlsym failed: handle=0x{cpuContext[CpuRegister.Rdi]:X} symbol='{symbolName}'");
			return Fail(OrbisErrno.ESRCH);
		}
		if (string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_DLSYM"), "1", StringComparison.Ordinal))
		{
			Console.Error.WriteLine(
				$"[LOADER][TRACE] sceKernelDlsym: handle=0x{moduleHandle:X} symbol='{symbolName}' -> 0x{resolvedAddress:X16}");
		}
		if (!TryWriteUInt64Compat(outputAddress, resolvedAddress))
		{
			return Fail(OrbisErrno.EFAULT);
		}
		cpuContext[CpuRegister.Rax] = 0uL;
		return OrbisGen2Result.ORBIS_GEN2_OK;
	}

	/// <summary>
	/// The dlsym search. A mapped module's handle searches that module and
	/// the modules it needs (KernelModuleRegistry.TryResolveModuleSymbolInScope);
	/// handle 0 (the main program and everything it loaded) and handles of
	/// HLE-backed modules, which have no symbol table, search every loaded
	/// module. A handle nothing was registered under finds nothing.
	/// </summary>
	private bool TryResolveDlsymAddress(int moduleHandle, string symbolName, out ulong address)
	{
		address = 0;
		var lookupNames = DlsymLookupNames(symbolName);
		if (moduleHandle != 0 && !KernelModuleRegistry.TryGetModuleByHandle(moduleHandle, out _))
		{
			return false;
		}

		if (moduleHandle != 0 && KernelModuleRegistry.HasModuleSymbols(moduleHandle))
		{
			if (KernelModuleRegistry.TryResolveModuleSymbolInScope(moduleHandle, lookupNames, out address))
			{
				return true;
			}
		}
		else
		{
			foreach (var name in lookupNames)
			{
				if (TryResolveRuntimeSymbolAddress(name, out address))
				{
					return true;
				}
			}
		}

		// Named deviation: Unity's runtime allocator hooks.
		return TryResolveRuntimeSymbolAlias(symbolName, out address);
	}

	/// <summary>
	/// The names one dlsym request may be stored under: the symbol as given,
	/// with any "#library#module" NID suffix removed, and its NID.
	/// </summary>
	internal static string[] DlsymLookupNames(string symbolName)
	{
		var hash = symbolName.IndexOf('#');
		var bare = hash > 0 ? symbolName[..hash] : symbolName;
		return bare.Length == 11 && hash > 0
			? [bare]
			: [bare, ComputePsNid(bare)];
	}

	private static string ComputePsNid(string symbolName)
	{
		ReadOnlySpan<byte> salt =
		[
			0x51, 0x8D, 0x64, 0xA6, 0x35, 0xDE, 0xD8, 0xC1,
			0xE6, 0xB0, 0x39, 0xB1, 0xC3, 0xE5, 0x52, 0x30,
		];
		var nameBytes = Encoding.UTF8.GetBytes(symbolName);
		var input = new byte[nameBytes.Length + salt.Length];
		nameBytes.CopyTo(input, 0);
		salt.CopyTo(input.AsSpan(nameBytes.Length));
		Span<byte> digest = stackalloc byte[20];
		SHA1.HashData(input, digest);
		var value = BinaryPrimitives.ReadUInt64LittleEndian(digest);
		Span<byte> bigEndianValue = stackalloc byte[sizeof(ulong)];
		BinaryPrimitives.WriteUInt64BigEndian(bigEndianValue, value);
		return Convert.ToBase64String(bigEndianValue).TrimEnd('=').Replace('/', '-');
	}

	private bool TryResolveRuntimeSymbolAlias(string symbolName, out ulong address)
	{
		address = 0;
		var alias = symbolName switch
		{
			"scriptingGetMem" => "malloc",
			"scriptingFreeMem" => "free",
			"scriptingRealloc" => "realloc",
			"scriptingCalloc" => "calloc",
			_ => null,
		};

		return alias != null && TryResolveRuntimeSymbolAddress(alias, out address);
	}

	private OrbisGen2Result DispatchIl2CppApiLookupSymbol()
	{
		var cpuContext = ActiveCpuContext;
		if (cpuContext == null)
		{
			return OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
		}

		var symbolNameAddress = cpuContext[CpuRegister.Rdi];
		var outputAddress = cpuContext[CpuRegister.Rsi];
		if (!TryReadAsciiZ(symbolNameAddress, 512, out var symbolName) ||
			outputAddress == 0 ||
			!TryResolveIl2CppApiAddress(symbolName, out var resolvedAddress) ||
			!TryWriteUInt64Compat(outputAddress, resolvedAddress))
		{
			Console.Error.WriteLine(
				$"[LOADER][WARN] il2cpp_api_lookup_symbol failed: name='{symbolName}' out=0x{outputAddress:X16}");
			if (outputAddress != 0)
			{
				_ = TryWriteUInt64Compat(outputAddress, 0);
			}

			cpuContext[CpuRegister.Rax] = ulong.MaxValue;
			return OrbisGen2Result.ORBIS_GEN2_OK;
		}

		cpuContext[CpuRegister.Rax] = 0;
		return OrbisGen2Result.ORBIS_GEN2_OK;
	}

	private bool TryResolveIl2CppApiAddress(string symbolName, out ulong address)
	{
		if (TryResolveRuntimeSymbolAddress(symbolName, out address))
		{
			return true;
		}

		return Aerolib.Instance.TryGetByExportName(symbolName, out var symbol) &&
			TryResolveRuntimeSymbolAddress(symbol.Nid, out address);
	}

	private OrbisGen2Result DispatchBootstrapBridge()
	{
		var cpuContext = ActiveCpuContext;
		if (cpuContext == null)
		{
			return OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
		}

		ulong bridgeHandle = cpuContext[CpuRegister.Rdi];
		ulong symbolNameAddress = cpuContext[CpuRegister.Rsi];
		ulong outputAddress = cpuContext[CpuRegister.Rdx];
		_ = TryReadAsciiZ(symbolNameAddress, 512, out var symbolName);

		OrbisGen2Result result = DispatchKernelDynlibDlsym(minusOneOnFailure: true);
		if (result != OrbisGen2Result.ORBIS_GEN2_OK)
		{
			return result;
		}
		if (_logBootstrap)
		{
			Console.Error.WriteLine(
				$"[LOADER][TRACE] bootstrap_dispatch: handle=0x{bridgeHandle:X16} symbol='{symbolName}' out=0x{outputAddress:X16} rax=0x{cpuContext[CpuRegister.Rax]:X16}");
		}

		if (cpuContext[CpuRegister.Rax] == 0uL)
		{
			return OrbisGen2Result.ORBIS_GEN2_OK;
		}

		Console.Error.WriteLine(
			$"[LOADER][WARN] bootstrap_bridge unresolved: handle=0x{bridgeHandle:X} symbol='{symbolName}' out=0x{outputAddress:X16}");
		return OrbisGen2Result.ORBIS_GEN2_OK;
	}

	private bool TryResolveRuntimeSymbolAddress(string symbolName, out ulong address)
	{
		address = 0uL;
		if (string.IsNullOrWhiteSpace(symbolName))
		{
			return false;
		}
		var runtimeSymbolsByName = Volatile.Read(ref _runtimeSymbolsByName);
		if (runtimeSymbolsByName.TryGetValue(symbolName, out var value) && IsRuntimeSymbolAddressUsable(value))
		{
			address = value;
			return true;
		}
		if (symbolName.StartsWith("_", StringComparison.Ordinal) && runtimeSymbolsByName.TryGetValue(symbolName[1..], out value) && IsRuntimeSymbolAddressUsable(value))
		{
			address = value;
			return true;
		}
		if (runtimeSymbolsByName.TryGetValue("_" + symbolName, out value) && IsRuntimeSymbolAddressUsable(value))
		{
			address = value;
			return true;
		}
		return false;
	}

	private static bool IsRuntimeSymbolAddressUsable(ulong value)
	{
		return value != 0 && !IsUnresolvedSentinel(value);
	}

	private bool TryReadAsciiZ(ulong address, int maxLength, out string value)
	{
		value = string.Empty;
		if (ActiveCpuContext == null || address == 0L || maxLength <= 0)
		{
			return false;
		}

		const int StackBufferLength = 512;
		byte[]? rented = maxLength > StackBufferLength
			? System.Buffers.ArrayPool<byte>.Shared.Rent(maxLength)
			: null;
		Span<byte> buffer = rented is null ? stackalloc byte[StackBufferLength] : rented;
		try
		{
			for (var i = 0; i < maxLength; i++)
			{
				if (!TryReadByteCompat(address + (ulong)i, buffer.Slice(i, 1)))
				{
					return false;
				}
				if (buffer[i] == 0)
				{
					value = System.Text.Encoding.ASCII.GetString(buffer[..i]);
					return true;
				}
			}
			value = System.Text.Encoding.ASCII.GetString(buffer[..maxLength]);
			return true;
		}
		finally
		{
			if (rented is not null)
			{
				System.Buffers.ArrayPool<byte>.Shared.Return(rented);
			}
		}
	}

	private bool TryReadByteCompat(ulong address, Span<byte> destination)
	{
		var cpuContext = ActiveCpuContext;
		if (cpuContext == null || destination.Length == 0)
		{
			return false;
		}
		if (cpuContext.Memory.TryRead(address, destination))
		{
			return true;
		}
		try
		{
			destination[0] = Marshal.ReadByte((nint)GuestAddressWindow.ToHost(address));
			return true;
		}
		catch
		{
			return false;
		}
	}

	private bool TryReadUInt64Compat(ulong address, out ulong value)
	{
		value = 0;
		var cpuContext = ActiveCpuContext;
		if (cpuContext == null || address == 0L)
		{
			return false;
		}
		if (cpuContext.TryReadUInt64(address, out value))
		{
			return true;
		}
		try
		{
			value = unchecked((ulong)Marshal.ReadInt64((nint)GuestAddressWindow.ToHost(address)));
			return true;
		}
		catch
		{
			value = 0;
			return false;
		}
	}

	private bool TryWriteUInt64Compat(ulong address, ulong value)
	{
		var cpuContext = ActiveCpuContext;
		if (cpuContext == null || address == 0L)
		{
			return false;
		}
		if (cpuContext.TryWriteUInt64(address, value))
		{
			return true;
		}
		try
		{
			Marshal.WriteInt64((nint)GuestAddressWindow.ToHost(address), unchecked((long)value));
			return true;
		}
		catch
		{
			return false;
		}
	}

	private unsafe void TryPatchEa020eLookupCall(long dispatchIndex, ulong returnRip)
	{
		if (_patchedEa020eLookupCall || returnRip != 0x0000000800EA01A6uL)
		{
			return;
		}
		const ulong num = 0x0000000800EA020EuL;
		nint num2 = unchecked((nint)num);
		try
		{
			if (Marshal.ReadByte(num2) != 232 || !HostMemory.WriteCode((void*)num, [0x90, 0x90, 0x90, 0x90, 0x90]))
			{
				return;
			}
			_patchedEa020eLookupCall = true;
			Console.Error.WriteLine($"[LOADER][WARNING] Import#{dispatchIndex}: patched hash-lookup call at 0x{num:X16} -> NOP*5");
		}
		catch
		{
		}
	}
}
