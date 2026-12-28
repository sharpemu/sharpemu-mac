// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System;
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using Iced.Intel;
using SharpEmu.Core.Cpu;
using SharpEmu.Core.Cpu.Debugging;
using SharpEmu.Core.Loader;
using SharpEmu.Core.Memory;
using SharpEmu.HLE;
using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.HLE.Host;
using SharpEmu.HLE.DsTrace;
using SharpEmu.Libs.Diagnostics;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.SystemUi;

namespace SharpEmu.Core.Cpu.Native;

public sealed unsafe partial class DirectExecutionBackend :
	INativeCpuBackend,
	INativeCpuSessionStatisticsProvider,
	IGuestThreadScheduler,
	IDisposable
{
	private static readonly SharpEmu.Logging.SharpEmuLogger Log = SharpEmu.Logging.SharpEmuLog.For("Native");

	private static readonly bool LogThreadMode =
		string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_THREAD_MODE"), "1", StringComparison.Ordinal);

	private static void TraceThreadMode(string message)
	{
		Console.Error.WriteLine(
			$"[THREADMODE] {message} tid={GetCurrentThreadId()} managed={Environment.CurrentManagedThreadId}");
		Console.Error.Flush();
	}

	private const int ImportLoopHistoryLength = 2048;

	private const int ImportLoopWideDiversityWindow = 768;

	private const int DefaultImportLoopGuardSeconds = 5;

	// The profile keeps its costs per import slot, so it needs the slot names
	// once rather than a string per dispatch.
	private void PublishImportProfileNames()
	{
		// The overlay names import slots lazily, from whatever table is current.
		SharpEmu.Libs.VideoOut.Overlay.OverlayTelemetry.SetHleNameResolver(index =>
		{
			var entries = _importEntries;
			if ((uint)index >= (uint)entries.Length)
			{
				return null;
			}

			var entry = entries[index];
			return entry.Export is { } export
				? $"{export.LibraryName}:{export.Name}"
				: UnresolvedImportLog.Describe(entry.Nid) is var name && name != "?" ? name : entry.Nid;
		});

		if (!ImportProfile.Enabled)
		{
			return;
		}

		var names = new string[_importEntries.Length];
		for (var i = 0; i < names.Length; i++)
		{
			var entry = _importEntries[i];
			names[i] = entry.Export is { } export
				? $"{export.LibraryName}:{export.Name}"
				: entry.Nid;
		}

		ImportProfile.Configure(names);
	}

	// Every NID-keyed decision the dispatch path makes, as one bit each.
	// DispatchImportCore used to re-derive these with string comparisons on
	// every guest call - about twenty of them, several unconditional - for
	// diagnostics that are off in a normal run and for a handful of specially
	// routed imports. The NID of an import slot never changes, so the whole set
	// is decided once at stub setup and tested as a bitmask afterwards.
	[Flags]
	private enum ImportTraits : uint
	{
		None = 0,
		BootstrapBridge = 1 << 0,
		DynlibDlsym = 1 << 1,
		Il2CppApiLookupSymbol = 1 << 2,
		PrtLazyCommit = 1 << 3,
		Il2CppExceptionDiagnostic = 1 << 4,
		MapDirectDiagnostic = 1 << 5,
		StackCheckFail = 1 << 6,
		ReturnAddressProbe = 1 << 7,
		TraceMemset = 1 << 8,
		TraceCxaAtexit = 1 << 9,
		TraceEnvSetup = 1 << 10,
		TracePeriodicFrequent = 1 << 11,

		/// <summary>Any trait that makes the prologue do more than the common case.</summary>
		PrologueWork = StackCheckFail | ReturnAddressProbe | TraceMemset |
			TraceCxaAtexit | TraceEnvSetup,

		/// <summary>Any trait that routes the call away from Export.Function.</summary>
		SpecialDispatch = BootstrapBridge | DynlibDlsym | Il2CppApiLookupSymbol,
	}

	private readonly struct ImportStubEntry
	{
		public ulong Address { get; }

		public string Nid { get; }

		public ExportedFunction? Export { get; }

		// Precomputed per-import classification: DispatchImport runs for
		// every guest HLE call, so per-call string pattern matches and NID
		// hashing are hoisted to stub-setup time.
		public bool IsLeaf { get; }

		public bool IsNoBlockLeaf { get; }

		// Argument-register-only exports that never block or touch the guest
		// stack; DispatchImport runs them without the full import bookkeeping.
		public bool IsTrivialLeaf { get; }

		// A sceAgc command-buffer builder that DispatchBuilderLeaf may run without the
		// import-boundary bookkeeping; it declines (and the full path runs) when it would
		// have to call back into the guest.
		public bool IsBuilderLeaf { get; }

		public bool SuppressStrlenTrace { get; }

		public bool IsLoopGuardBoundary { get; }

		public ulong NidHash { get; }

		public ImportTraits Traits { get; }

		/// <summary>
		/// The one failure code this import returns in normal operation, or 0 if
		/// it has none. A trylock reporting BUSY and a file probe reporting
		/// NOT_FOUND are routine; logging them would drown the log and cost a
		/// string-keyed sample lookup per call. Each of these NIDs expects
		/// exactly one code, so one integer compare replaces the thirteen string
		/// comparisons the result check used to make.
		/// </summary>
		public int ExpectedBenignResult { get; }

		public ImportStubEntry(
			ulong address,
			string nid,
			ExportedFunction? export,
			bool isLeaf,
			bool isNoBlockLeaf,
			bool suppressStrlenTrace,
			bool isLoopGuardBoundary,
			ulong nidHash)
		{
			Address = address;
			Nid = nid;
			Export = export;
			IsLeaf = isLeaf;
			IsNoBlockLeaf = isNoBlockLeaf;
			IsTrivialLeaf = export is not null && IsTrivialLeafImport(nid);
			IsBuilderLeaf = export is not null && IsAgcBuilderLeafImport(nid);
			SuppressStrlenTrace = suppressStrlenTrace;
			IsLoopGuardBoundary = isLoopGuardBoundary;
			NidHash = nidHash;
			Traits = ClassifyImportTraits(nid);
			ExpectedBenignResult = ClassifyExpectedBenignResult(nid);
		}
	}

	private static ImportTraits ClassifyImportTraits(string nid)
	{
		var traits = ImportTraits.None;
		if (string.Equals(nid, RuntimeStubNids.BootstrapBridge, StringComparison.Ordinal))
		{
			traits |= ImportTraits.BootstrapBridge;
		}

		if (string.Equals(nid, RuntimeStubNids.KernelDynlibDlsym, StringComparison.Ordinal) ||
			string.Equals(nid, "LwG8g3niqwA", StringComparison.Ordinal))
		{
			traits |= ImportTraits.DynlibDlsym;
		}

		traits |= nid switch
		{
			"r8mvOaWdi28" => ImportTraits.Il2CppApiLookupSymbol,
			"BohYr-F7-is" => ImportTraits.PrtLazyCommit,
			"cfwBSQyr5Ys" => ImportTraits.Il2CppExceptionDiagnostic,
			"L-Q3LEjIbgA" => ImportTraits.MapDirectDiagnostic,
			"Ou3iL1abvng" => ImportTraits.StackCheckFail,
			"2Z+PpY6CaJg" => ImportTraits.ReturnAddressProbe,
			"8zTFvBIAIN8" => ImportTraits.TraceMemset,
			"tsvEmnenz48" => ImportTraits.TraceCxaAtexit | ImportTraits.TracePeriodicFrequent,
			"bzQExy189ZI" or "8G2LB+A3rzg" => ImportTraits.TraceEnvSetup,
			"rTXw65xmLIA" => ImportTraits.TracePeriodicFrequent,
			_ => ImportTraits.None,
		};

		return traits;
	}

	// internal for the classification tests: these tables decide what the
	// dispatch path does without consulting the NID again, so a wrong entry is
	// silent at runtime.
	internal static int ClassifyExpectedBenignResult(string nid) => nid switch
	{
		// sceKernelStat / sceKernelOpen / sceKernelAprResolveFilepathsToIdsAndFileSizes:
		// a title probing for an optional file.
		"eV9wAD2riIA" or "1G3lF1Gg1k8" or "gEpBkcwxUjw" =>
			unchecked((int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND),
		"27bAgiJmOh0" => 60,
		"fzyMKs9kim0" => unchecked((int)OrbisGen2Result.ORBIS_GEN2_ERROR_TIMED_OUT),
		// scePthreadCondTimedwait and sceKernelWaitEventFlag report an elapsed timeout.
		"BmMjYxmew1w" or "JTvBflhYazQ" =>
			unchecked((int)OrbisGen2Result.ORBIS_GEN2_ERROR_TIMED_OUT),
		// scePthreadMutexLock on an error-checking mutex the caller already owns;
		// titles use it to build their own recursive locks.
		"9UK1vLZQft4" => unchecked((int)OrbisGen2Result.ORBIS_GEN2_ERROR_DEADLOCK),
		// scePadReadState on a handle that is not open; titles poll every pad slot.
		"YndgXqQVV7c" => unchecked((int)0x80920003),
		"K-jXhbt2gn4" or "upoVrzMHFeE" =>
			unchecked((int)OrbisGen2Result.ORBIS_GEN2_ERROR_BUSY),
		"H2a+IN9TP0E" => unchecked((int)OrbisGen2Result.ORBIS_GEN2_ERROR_TRY_AGAIN),
		"12wOHk8ywb0" or "9lvj5DjHZiA" => unchecked((int)OrbisGen2Result.ORBIS_GEN2_ERROR_BUSY),
		"PIWqhn9oSxc" => unchecked((int)0x80410123),
		"yH17Q6NWtVg" => unchecked((int)0x80960007),
		"D-CzAxQL0XI" => unchecked((int)0x80960009),
		"uWIYLFkkwqk" => unchecked((int)0x80B2000C),
		_ => 0,
	};

	private readonly record struct RecentImportTraceEntry(
		long DispatchIndex,
		string Nid,
		ulong ReturnRip,
		ulong Arg0,
		ulong Arg1,
		ulong Arg2,
		ulong GuestThreadHandle,
		int ManagedThreadId);

#pragma warning disable CS0649
	// Visible to the per-OS execution integrations: a POSIX fault bridge
	// rebuilds exactly this view from its signal context so the recovery chain
	// below stays single-sourced. See the InternalsVisibleTo note in
	// SharpEmu.Core.csproj.
	internal struct EXCEPTION_POINTERS
	{
		public unsafe EXCEPTION_RECORD* ExceptionRecord;

		public unsafe void* ContextRecord;
	}

	internal struct EXCEPTION_RECORD
	{
		public uint ExceptionCode;

		public uint ExceptionFlags;

		public unsafe EXCEPTION_RECORD* ExceptionRecord;

		public unsafe void* ExceptionAddress;

		public uint NumberParameters;

		public unsafe fixed ulong ExceptionInformation[15];
	}
#pragma warning restore CS0649

#pragma warning disable CS0649
	private struct MEMORY_BASIC_INFORMATION64
	{
		public ulong BaseAddress;

		public ulong AllocationBase;

		public uint AllocationProtect;

		public uint __alignment1;

		public ulong RegionSize;

		public uint State;

		public uint Protect;

		public uint Type;

		public uint __alignment2;
	}
#pragma warning restore CS0649






	// See CpuDispatcher: which window is free differs by OS (the dyld shared
	// cache and the Rosetta 2 runtime sit where Windows leaves 0x7FFx free),
	// so the registered execution platform owns both bases. Read through a
	// property, not a static initializer: creating the platform must not be
	// forced by this type being loaded.
	private static ulong GuestThreadStackBaseAddress => ExecutionPlatform.GuestThreadStackBaseAddress;

	private static ulong GuestThreadTlsBaseAddress => ExecutionPlatform.GuestThreadTlsBaseAddress;

	private const ulong GuestThreadStackSize = 0x0020_0000UL;
	private const ulong GuestThreadStackHeadroom = 0x0010_0000UL;
	private const ulong GuestThreadStackSizeLimit = 0x0400_0000UL;

	// The stack the focused continuation and leaf-return traces look at: the 53rd one mapped.
	private static ulong FocusedTraceStackBase => GuestThreadStackBaseAddress - 52 * GuestThreadRegionStride;

	private const ulong GuestThreadTlsSize = 0x0001_0000UL;

	// Matches CpuDispatcher.TlsPrefixSize: static TLS blocks sit below the
	// thread pointer and PS5 modules can reach beyond one host page.
	private const ulong GuestThreadTlsPrefixSize = GuestTlsTemplate.StartupStaticTlsReservation;

	private const ulong GuestThreadRegionStride = 0x0100_0000UL;

	// Unity titles routinely create more than 64 workers once native plugins,
	// lighting, streaming, and audio are active at the same time. Keep a broad
	// deterministic address window for their stack and TLS regions.
	private const int GuestThreadRegionSlots = 1024;

	// Picking a free slot and mapping it must be one step. Thread creation and a
	// thread's first nested-callback stack map from different host threads, and
	// mapping over an existing range succeeds (zero-filling it), so two callers that
	// both saw a slot free would share one live stack.
	private static readonly object GuestThreadRegionMapGate = new();

	[ThreadStatic]
	private static List<(IVirtualMemory Memory, ulong Base)>? _nestedGuestCallbackStacks;

	// Nested-callback stacks are cached per host thread;
	// when an executor thread ends they return here instead of pinning a stack slot forever.
	private static readonly ConcurrentQueue<(IVirtualMemory Memory, ulong Base)> _reusableNestedCallbackStacks = new();

	private static void ReleaseNestedGuestCallbackStacks()
	{
		if (_nestedGuestCallbackStacks is not { } stacks)
			return;

		foreach (var stack in stacks)
			_reusableNestedCallbackStacks.Enqueue(stack);

		stacks.Clear();
	}

	private static bool TryTakeReusableNestedCallbackStack(IVirtualMemory memory, out ulong stackBase)
	{
		var count = _reusableNestedCallbackStacks.Count;
		for (var i = 0; i < count && _reusableNestedCallbackStacks.TryDequeue(out var stack); i++)
		{
			if (ReferenceEquals(stack.Memory, memory))
			{
				stackBase = stack.Base;
				return true;
			}

			_reusableNestedCallbackStacks.Enqueue(stack);
		}

		stackBase = 0;
		return false;
	}

	[ThreadStatic]
	private static int _nestedGuestCallbackDepth;

	private const uint PAGE_EXECUTE_READWRITE = 64u;


	private const uint PAGE_EXECUTE_READ = 32u;

	private const int TlsHandlerRegionSize = 16384;



	private readonly IModuleManager _moduleManager;

	private readonly object _tlsPatchRangeGate = new();

	private readonly HashSet<TlsPatchScanRange> _scannedTlsPatchRanges = [];

	private nint _tlsHandlerAddress;

	private nint _tlsBaseAddress;

	private nint _ownedTlsBaseAddress;

	private bool _ownsTlsBaseAddress;

	private uint _guestTlsBaseTlsIndex = uint.MaxValue;

	private uint _hostRspSlotTlsIndex = uint.MaxValue;

	private nint _tlsGetValueAddress;


	private int _tlsPatchStubOffset;

	private nint _unresolvedReturnStub;

	private nint _guestReturnStub;

	private nint _workerAbortStub;

	private uint _workerDoneEventTlsIndex = uint.MaxValue;

	private uint _tbbAbortEligibleTlsIndex = uint.MaxValue;

	private nint _setEventAddress;

	private nint _lowIndexedTableScratch;

	private nint _stackGuardCompareScratch;

	private nint _nullObjectStoreScratch;

	private readonly Dictionary<uint, nint> _tlsModuleBases = new Dictionary<uint, nint>();

	private ulong _entryPoint;

	private CpuContext? _cpuContext;

	// Debugger seam; both null when no debugger is attached.
	private ICpuDebugHook? _debugHook;

	private ICpuDebugFrame? _activeDebugFrame;

	[ThreadStatic]
	private static DirectExecutionBackend? _activeExecutionBackend;

	[ThreadStatic]
	private static CpuContext? _activeCpuContext;

	[ThreadStatic]
	private static ulong _activeEntryReturnSentinelRip;

	[ThreadStatic]
	private static ulong _activeGuestReturnSlotAddress;

	[ThreadStatic]
	private static bool _activeForcedGuestExit;

	[ThreadStatic]
	private static bool _activeGuestThreadYieldRequested;

	[ThreadStatic]
	private static string? _activeGuestThreadYieldReason;

	[ThreadStatic]
	private static GuestThreadState? _activeGuestThreadState;

	private ImportStubEntry[] _importEntries = Array.Empty<ImportStubEntry>();
	private readonly object _runtimeModuleGate = new object();

	private readonly List<nint> _importHandlerTrampolines = new List<nint>();

	private const int GuestContextTransferFrameQwords = 22;

	private readonly object _guestContextTransferStubGate = new();

	private readonly ThreadLocal<nint> _guestContextTransferFrames = new(
		static () => (nint)NativeMemory.AllocZeroed(GuestContextTransferFrameQwords, sizeof(ulong)),
		trackAllValues: true);

	private nint _guestContextTransferStub;

	private long _importDispatchCount;

	private NativeImportSessionCounters? _activeImportSessionCounters;

	private int _lastSessionImportsHit;

	private int _lastSessionUniqueNidsHit;

	private const int ImportDispatchBlockSize = 256;

	private KeyValuePair<string, ulong>[] _runtimeSymbolsByAddress = Array.Empty<KeyValuePair<string, ulong>>();

	private Dictionary<string, ulong> _runtimeSymbolsByName = new Dictionary<string, ulong>(StringComparer.Ordinal);

	private readonly RecentImportTraceEntry[] _recentImportTrace = new RecentImportTraceEntry[64];

	private int _recentImportTraceCount;

	private int _recentImportTraceWriteIndex;

	private readonly string[] _distinctImportNidHistory = new string[128];

	private int _distinctImportNidHistoryCount;

	private int _distinctImportNidHistoryWriteIndex;

	private string _lastDistinctImportNid = string.Empty;

	private int _consecutiveStrlenImports;

	private bool _strlenPreludeLogged;

	private bool _logStrlenImports;

	private bool _logStrlenBursts;

	private bool _logGuestContext;

	private bool _logGuestThreads;

	private bool _logUsleep;

	private bool _logFiber;

	private bool _logBootstrap;

	private bool _logAllImports;

	// Set once the all-imports trace has been told that it cannot see leaf dispatch.
	private int _leafTraceGapAnnounced;

	private bool _logImportPeriodic;

	private bool _logImportFrames;

	private bool _logImportRecent;

	private bool _logStackCheck;

	private string? _probeImportReturn;

	private ulong _probeImportReturnAddress;
	private ulong _probeImportRootAddress;

	private long _probeImportReturnAddressCount;

	private string? _importFilter;

	// !string.IsNullOrWhiteSpace(_importFilter), set with it.
	private bool _importFilterSet;

	// No per-call import diagnostic is on (all-imports and filtered traces, SHARPEMU_PERF_HLE, the
	// guest RIP sampler, the return-address probe, the register-packet profile): DispatchImportCore
	// skips straight to the leaf dispatch. False until the session configures it, which keeps
	// every diagnostic on the path.
	private bool _leafDiagnosticsOff;

	private bool _disableImportLoopGuard;

	private int _importLoopGuardSeconds;



	private readonly HashSet<ulong> _contextualUnresolvedReturnSites = new HashSet<ulong>();

	private readonly object _lazyCommitRangeGate = new object();

	private readonly List<LazyCommitRange> _prtLazyCommitRanges = new List<LazyCommitRange>();

	private ulong _returnFallbackTarget;

	private static int _rawSentinelRecoveries;

	private int _lastReportedRawSentinelRecoveries;

	private static ulong _globalFallbackTarget;

	private static ulong _globalUnresolvedReturnStub;

	private nint _hostRspSlotStorage;

	private bool _patchedEa020eLookupCall;

	private ulong _entryReturnSentinelRip;

	private readonly ulong[] _importLoopSignatures = new ulong[ImportLoopHistoryLength];

	private readonly ulong[] _importLoopNidHashes = new ulong[ImportLoopHistoryLength];

	private readonly ulong[] _importLoopReturnRips = new ulong[ImportLoopHistoryLength];

	private int _importLoopSignatureCount;

	private int _importLoopSignatureWriteIndex;

	private int _importLoopPatternHits;

	private long _importLoopPatternStartTimestamp;


	private enum GuestThreadRunState
	{
		Ready,
		Running,
		Blocked,
		Exited,
		Faulted,
		Parked,
	}

	private enum GuestNativeCallExitReason
	{
		Returned,
		Blocked,
		ForcedExit,
		Exception,
	}

	private sealed class GuestThreadState
	{
		// Under the frame trace: since when it is blocked, and since when it runs on its host thread (Stopwatch ticks, 0: untraced).
		public long TracedBlock;

		public long TracedRun;

		public ulong ThreadHandle { get; init; }

		public ulong EntryPoint { get; set; }

		public ulong Argument { get; set; }

		public IGuestThreadRecycler? Recycler { get; init; }

		public string Name { get; init; } = string.Empty;

		public int Priority { get; set; }

		public ulong AffinityMask { get; set; }

		public CpuContext Context { get; set; } = null!;

		public bool IsExternalExecutor { get; init; }

		public ulong StackBase { get; init; }

		public ulong StackSize { get; init; }

		public ulong ExceptionStackBase { get; set; }

		public GuestThreadRunState State { get; set; }

		public ulong ExitValue { get; set; }

		public string? BlockReason { get; set; }

		public bool HasBlockedContinuation { get; set; }

		public GuestCpuContinuation BlockedContinuation { get; set; }

		public string? BlockWakeKey { get; set; }

		// Stays set through the wake transition; Resume() consumes it when the thread pumps.
		public IGuestThreadBlockWaiter? BlockWaiter { get; set; }

		public long BlockDeadlineTimestamp { get; set; }

		// The timer-service entry serving BlockDeadlineTimestamp for waits that pass a
		// deadline to the scheduler instead of arming their own (legacy waiters).
		public SharpEmu.Libs.Threading.GuestTimer? BlockDeadlineTimer { get; set; }

		// An even generation validates the host estimate. An odd one freezes it until release.
		public long DeadlineClockGeneration { get; set; } = IGuestThreadBlockWaiter.NoGuestClockDeadline;

		public long ImportCount;

		public string? LastImportNid;

		public ulong LastReturnRip;

		// Busy guest workers overwrite the global recent-import ring. Preserve
		// the most recent complete SysV call frame per guest thread so native
		// fault diagnostics can identify the exact preceding HLE invocation.
		public ulong LastImportRdi;
		public ulong LastImportRsi;
		public ulong LastImportRdx;
		public ulong LastImportRcx;
		public ulong LastImportR8;
		public ulong LastImportR9;
		public ulong LastImportStack0;
		public ulong LastImportStack1;
		public ulong LastImportStack2;
		public ulong LastImportStack3;
		public ulong LastImportStack4;
		public ulong LastImportStack5;
		public ulong LastImportRax;
		public int LastImportResultValid;

		public Thread? HostThread { get; set; }

		public int HostThreadId;

		// State may become Ready as soon as another guest thread satisfies this
		// thread's wait, while the host executor that yielded it is still
		// unwinding. Keep executor ownership separate from State so a Ready
		// continuation cannot be claimed concurrently with that unwind.
		public bool ExecutorActive { get; set; }

		public bool ExceptionDeliveryActive { get; set; }

		public long ExecutorClaimDeferrals { get; set; }

		public GuestContinuationRunner? ContinuationRunner { get; set; }

		public GuestExecutionRunner? ExecutionRunner { get; set; }
	}

	private sealed class ExternalGuestThreadState
	{
		public CpuContext Context { get; set; } = null!;

		public string Name { get; set; } = string.Empty;

		public int HostThreadId;

		public ulong ExceptionStackBase { get; set; }
	}

	private readonly record struct PendingGuestException(
		ulong Handler,
		int ExceptionType,
		ulong ExceptionStackBase,
		GuestExceptionHandlerArguments Arguments);

	// Reserved, not used up: a continuation can block in an import and nest further host frames.
	private const int ContinuationStackBytes = 16 * 1024 * 1024;

	private sealed class GuestContinuationRunner : IDisposable
	{
		private readonly ulong _guestThreadHandle;
		private readonly object _runGate = new();
		private readonly AutoResetEvent _workAvailable = new(false);
		private readonly AutoResetEvent _workCompleted = new(false);
		private readonly SharpEmu.HLE.Host.HostHelperThread _thread;
		private Action? _work;
		private volatile bool _stopping;

		// The guest thread goes on here while its own host thread waits, so it keeps the class that one started at.
		public GuestContinuationRunner(ulong guestThreadHandle, SharpEmu.HLE.Host.HostThreadQos? qos, ThreadPriority priority)
		{
			_guestThreadHandle = guestThreadHandle;
			_thread = SharpEmu.HLE.Host.HostHelperThread.Start(
				$"GuestContinuation-{guestThreadHandle:X}", ContinuationStackBytes, ThreadMain, qos, priority);
		}

		public bool IsCurrentThread => _thread.IsCurrentThread;

		public void Run(Action work)
		{
			lock (_runGate)
			{
				_work = work;
				_workAvailable.Set();
				_workCompleted.WaitOne();
				_work = null;
			}
		}

		private void ThreadMain()
		{
			var previousGuestThreadHandle = GuestThreadExecution.EnterGuestThread(_guestThreadHandle);
			try
			{
				while (true)
				{
					_workAvailable.WaitOne();
					if (_stopping)
					{
						return;
					}

					try
					{
						_work?.Invoke();
					}
					finally
					{
						_workCompleted.Set();
					}
				}
			}
			finally
			{
				GuestThreadExecution.RestoreGuestThread(previousGuestThreadHandle);
			}
		}

		public void Dispose()
		{
			_stopping = true;
			_workAvailable.Set();
			if (!IsCurrentThread)
			{
				_thread.Join(TimeSpan.FromMilliseconds(500));
			}
			_workAvailable.Dispose();
			_workCompleted.Dispose();
		}
	}

	// A guest pthread may block and resume hundreds of times per second. Creating
	// a new host Thread for every resume is especially costly for audio workers
	// and eventually floods macOS with short-lived FMOD threads. Keep one dormant
	// host executor per guest pthread and signal it for each runnable slice.
	private sealed class GuestExecutionRunner : IDisposable
	{
		private readonly object _gate = new();
		private readonly AutoResetEvent _workAvailable = new(false);
		private readonly Thread? _thread;
		private readonly SharpEmu.HLE.Host.HostQosThread? _qosThread;
		private readonly string _hostName;
		private Action? _work;
		private volatile bool _stopping;

		// Every guest call that blocks in an HLE import resumes through a managed
		// continuation frame, so a guest thread that blocks deep inside its own call
		// tree nests host frames rather than unwinding. Demon's Souls' render thread
		// overflowed the default thread stack within a minute of reaching its main
		// loop; the reservation is virtual, so a generous stack costs nothing until
		// it is touched.
		private const int GuestExecutionStackBytes = 64 * 1024 * 1024;

		public GuestExecutionRunner(ulong guestThreadHandle, string name, ThreadPriority priority, int guestPriority)
		{
			_hostName = $"SharpEmu-{name}";
			// A matched QoS rule wins over the explicit host priority: CoreCLR-created
			// threads can never take a QoS class afterwards (EPERM), so such a thread is
			// created natively with the class in its attributes and gets no priority.
			// Without a name rule a high guest priority picks the class.
			if (SharpEmu.HLE.Host.GuestThreadQosPolicy.ClassForGuestThread(name, guestPriority) is { } qosClass)
			{
				_qosThread = SharpEmu.HLE.Host.HostQosThread.TryStart(
					_hostName, qosClass, GuestExecutionStackBytes, () => ThreadMain(guestThreadHandle, qosClass), out var errno);
				if (_qosThread is not null)
				{
					return;
				}
				Console.Error.WriteLine(
					$"[SCHED][QOS] thread={name} class={qosClass} ok=False errno={errno} (native thread create failed, using managed thread)");
			}
			_thread = new Thread(() => ThreadMain(guestThreadHandle, null), GuestExecutionStackBytes)
			{
				IsBackground = true,
				Name = _hostName,
				Priority = priority,
			};
			_thread.Start();
		}

		public void Schedule(Action work)
		{
			lock (_gate)
			{
				if (_stopping)
				{
					return;
				}
				if (_work is not null)
				{
					throw new InvalidOperationException("Guest execution runner already has pending work.");
				}
				_work = work;
				_workAvailable.Set();
			}
		}

		// Diagnostic: SHARPEMU_GUEST_THREAD_QOS=interactive|initiated|default|utility forces a QoS class
		// on every guest pthread executor; SHARPEMU_LOG_GUEST_THREAD_QOS=1 logs the class each one starts with.
		private static readonly string? _guestThreadQosOverride =
			Environment.GetEnvironmentVariable("SHARPEMU_GUEST_THREAD_QOS");
		private static readonly bool _logGuestThreadQos =
			Environment.GetEnvironmentVariable("SHARPEMU_LOG_GUEST_THREAD_QOS") == "1";

		private void ThreadMain(ulong guestThreadHandle, SharpEmu.HLE.Host.HostThreadQos? nativeClass)
		{
			var inheritedQos = SharpEmu.HLE.Host.HostThreadQualityOfService.GetCurrentThreadClassForDiagnostics();
			bool? applied = _guestThreadQosOverride switch
			{
				"interactive" => SharpEmu.HLE.Host.HostThreadQualityOfService.TryApplyToCurrentThread(SharpEmu.HLE.Host.HostThreadQos.UserInteractive),
				"initiated" => SharpEmu.HLE.Host.HostThreadQualityOfService.TryApplyToCurrentThread(SharpEmu.HLE.Host.HostThreadQos.UserInitiated),
				"default" => SharpEmu.HLE.Host.HostThreadQualityOfService.TryApplyToCurrentThread(SharpEmu.HLE.Host.HostThreadQos.Default),
				"utility" => SharpEmu.HLE.Host.HostThreadQualityOfService.TryApplyToCurrentThread(SharpEmu.HLE.Host.HostThreadQos.Utility),
				_ => null,
			};
			if (_logGuestThreadQos)
			{
				Console.Error.WriteLine(
					$"[LOADER][INFO] guest_thread.qos name='{_hostName}' inherited=0x{inheritedQos:X2} " +
					$"override={_guestThreadQosOverride ?? "none"} applied={applied?.ToString() ?? "n/a"} " +
					$"now=0x{SharpEmu.HLE.Host.HostThreadQualityOfService.GetCurrentThreadClassForDiagnostics():X2}");
			}
			if (DsTrace.On)
			{
				var dsName = _hostName;
				if (dsName.StartsWith("SharpEmu-", StringComparison.Ordinal))
				{
					dsName = dsName["SharpEmu-".Length..];
				}
				DsTrace.RegisterThread(1, guestThreadHandle, dsName, applied is null ? 2 : applied.Value ? 1 : 0);
			}
			if (nativeClass is { } startedAt)
			{
				SharpEmu.HLE.Host.GuestThreadQosPolicy.LogNativeThreadStart(_hostName["SharpEmu-".Length..], startedAt);
			}
			var previousGuestThreadHandle = GuestThreadExecution.EnterGuestThread(guestThreadHandle);
			try
			{
				while (true)
				{
					_workAvailable.WaitOne();
					if (_stopping)
					{
						return;
					}

					Action? work;
					lock (_gate)
					{
						work = _work;
						_work = null;
					}
					work?.Invoke();
				}
			}
			finally
			{
				ReleaseNestedGuestCallbackStacks();
				SharpEmu.HLE.Host.HostPreciseClock.ReleaseThreadTimer();
				GuestThreadExecution.RestoreGuestThread(previousGuestThreadHandle);
				_workAvailable.Dispose();
			}
		}

		public void RequestStop()
		{
			lock (_gate)
			{
				if (_stopping)
				{
					return;
				}
				_stopping = true;
				_workAvailable.Set();
			}
		}

		public void Dispose()
		{
			RequestStop();
			if (_qosThread is not null)
			{
				if (!_qosThread.IsCurrentThread)
				{
					_qosThread.Join(500);
				}
			}
			else if (!ReferenceEquals(Thread.CurrentThread, _thread))
			{
				_thread!.Join(500);
			}
		}
	}

	private readonly record struct LazyCommitRange(ulong BaseAddress, ulong Size);

	private readonly object _guestThreadGate = new object();

	// Diagnostic owner tracking for _guestThreadGate; written only while the
	// gate is held, read lock-free by the stall watchdog's periodic snapshot.
	private volatile string? _gateOwnerSite;
	private int _gateOwnerManagedThreadId;
	private long _gateAcquireTimestamp;

	private GateHolder LockGate(string site)
	{
		Monitor.Enter(_guestThreadGate);
		_gateOwnerSite = site;
		Volatile.Write(ref _gateOwnerManagedThreadId, Environment.CurrentManagedThreadId);
		Volatile.Write(ref _gateAcquireTimestamp, Stopwatch.GetTimestamp());
		return new GateHolder(this);
	}

	private readonly struct GateHolder : IDisposable
	{
		private readonly DirectExecutionBackend _owner;

		public GateHolder(DirectExecutionBackend owner)
		{
			_owner = owner;
		}

		public void Dispose()
		{
			_owner._gateOwnerSite = null;
			Volatile.Write(ref _owner._gateOwnerManagedThreadId, 0);
			Monitor.Exit(_owner._guestThreadGate);
		}
	}

	private readonly Queue<GuestThreadState> _readyGuestThreads = new Queue<GuestThreadState>();

	private int _readyGuestThreadCount;

	private readonly Dictionary<ulong, GuestThreadState> _guestThreads = new Dictionary<ulong, GuestThreadState>();

	// Lock-free mirror of _guestThreads (written under the gate next to it) for queries that
	// must not take the gate, such as a contended mutex asking whether its owner is on a CPU.
	private readonly System.Collections.Concurrent.ConcurrentDictionary<ulong, GuestThreadState> _guestThreadsLockFree = new();

	// A wake readies a thread whose executor is idle by claiming it under the gate and
	// signalling only that thread's runner; a wake that lands while the executor is still
	// unwinding is handed over by that executor when it releases the thread. Neither goes
	// through the ready queue and the SharpEmu-ReadyDispatch thread, which cost a futile
	// dispatcher wake per resume. SHARPEMU_DIRECT_WAKE_HANDOFF=0 restores queue + dispatcher.
	private static readonly bool _directWakeHandoff =
		!string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_DIRECT_WAKE_HANDOFF"), "0", StringComparison.Ordinal);
	private readonly Queue<(IVirtualMemory Memory, ulong StackBase, ulong StackSize, ulong TlsBase)> _reusableGuestThreadRegions = new();

	private readonly Dictionary<ulong, ExternalGuestThreadState> _externalGuestThreads = new Dictionary<ulong, ExternalGuestThreadState>();

	[ThreadStatic]
	private static ulong _currentExternalGuestThreadHandle;

	private readonly Dictionary<ulong, PendingGuestException> _pendingGuestExceptions = new Dictionary<ulong, PendingGuestException>();

	// Import dispatch is the hottest managed path in UE titles. Most imports do
	// not have an exception queued, so publish the dictionary population and let
	// safe points skip _guestThreadGate entirely in the common case.
	private int _pendingGuestExceptionCount;

	private readonly HashSet<ulong> _activeGuestExceptionDeliveries = new HashSet<ulong>();

	private int _guestThreadPumpDepth;

	private bool _guestThreadYieldRequested;

	private string? _guestThreadYieldReason;

	private volatile bool _forcedGuestExit;
	private string? _hostShutdownReason;
	private int _hostShutdownEntryRedirected;
	private int _hostShutdownEntryInFlight;
	internal bool HostShutdownCompleted { get; private set; }

	private ulong _lastAvTraceRip;

	private ulong _lastAvTraceType;

	private ulong _lastAvTraceTarget;

	private int _lastAvTraceRepeatCount;

	private long _lastProgressTimestamp;

	private int _stallWatchdogTriggered;

	private volatile bool _stallWatchdogStop;

	private Thread? _stallWatchdogThread;

	private volatile bool _readyDispatchStop;

	private SharpEmu.HLE.Host.HostHelperThread? _readyDispatchThread;

	private GCHandle _selfHandle;

	private nint _selfHandlePtr;

	private const int MinTlsPatchInstructionBytes = 9;

	private delegate ulong ImportGatewayDelegate(nint backendHandle, int importIndex, nint argPackPtr, nint transferStubAddress);
	private static readonly ImportGatewayDelegate ImportGatewayDelegateInstance = ImportDispatchGatewayManaged;

	private static readonly Lazy<nint> ImportGatewayAddress = new(() => ResolveWin64CallbackPtr(
		Marshal.GetFunctionPointerForDelegate(ImportGatewayDelegateInstance)));
	private static nint ImportGatewayPtr => ImportGatewayAddress.Value;

	// Emitted trampolines call managed callbacks with the Win64 ABI. On
	// Windows the runtime already compiles them that way; on POSIX .NET they
	// are SysV, so route through a Win64->SysV thunk.
	private static nint ResolveWin64CallbackPtr(nint sysvPtr) =>
		ExecutionPlatform.ResolveWin64CallbackAddress(sysvPtr);




	/// <summary>
	/// The process's registered OS execution integration (W10 seam). Every OS
	/// primitive the engine needs — native TLS, the Win64 helper routines the
	/// emitted stubs call, fault interception, stack bounds — comes from here,
	/// so this assembly carries no per-OS declaration or OS check for them.
	/// </summary>
	private static IDirectExecutionPlatform ExecutionPlatform => DirectExecutionPlatform.Current;

	/// <summary>
	/// Whether emitted code can swap the thread's stack bounds so the runtime
	/// sees the guest stack a thread is actually running on.
	/// </summary>
	private static bool SupportsSwappableStackBounds =>
		(ExecutionPlatform.Capabilities & DirectExecutionCapabilities.SwappableThreadStackBounds) != 0;

	/// <summary>
	/// Whether the fault context the recovery chain is looking at carries the
	/// faulting thread's live vector registers, so instruction recovery may
	/// change them.
	/// </summary>
	private static bool FaultContextHasVectorRegisters =>
		DirectExecutionFaultContext.HasVectorRegisters(ExecutionPlatform.Capabilities);

	private const int CTX_RAX = 120;

	private const int CTX_RCX = 128;

	private const int CTX_RDX = 136;

	private const int CTX_RBX = 144;

	private const int CTX_RSP = 152;

	private const int CTX_RBP = 160;

	private const int CTX_RSI = 168;

	private const int CTX_RDI = 176;

	private const int CTX_R8 = 184;

	private const int CTX_R9 = 192;

	private const int CTX_R10 = 200;

	private const int CTX_R11 = 208;

	private const int CTX_R12 = 216;

	private const int CTX_R13 = 224;

	private const int CTX_R14 = 232;

	private const int CTX_R15 = 240;

	private const int CTX_RIP = 248;

	[ThreadStatic]
	private static int _vectoredHandlerDepth;

	private static int _nestedVehTraceCount;

	private const uint MEM_COMMIT = 4096u;




	private const uint PAGE_EXECUTE = 16u;

	private const uint PAGE_EXECUTE_WRITECOPY = 128u;

	private const uint PAGE_GUARD = 256u;

	private const uint PAGE_NOACCESS = 1u;

	private const uint DBG_PRINTEXCEPTION_C = 0x40010006u;

	private const uint DBG_PRINTEXCEPTION_WIDE_C = 0x4001000Au;

	private const uint MS_VC_THREADNAME_EXCEPTION = 0x406D1388u;

	private const uint MSVC_CPP_EXCEPTION = 0xE06D7363u;

	private const uint HostXmmSaveAreaSize = 0xA0u;

	private const uint ContextAmd64ControlInteger = 0x00100003u;

	private const uint ThreadGetContext = 0x0008u;

	private const uint ThreadSuspendResume = 0x0002u;

	internal const int Win64ContextSize = 0x4D0;

	// Named aliases of the CTX_* offsets above, for the per-OS fault bridges:
	// the first register of the contiguous CTX_RAX..CTX_RIP block, plus the two
	// they report on directly.
	internal const int CtxRax = CTX_RAX;
	internal const int CtxRsp = CTX_RSP;
	internal const int CtxRip = CTX_RIP;

	private const int Win64ContextFlagsOffset = 0x30;

	private readonly record struct HostThreadContextSnapshot(
		uint ThreadId,
		ulong Rip,
		ulong Rsp,
		ulong Rbp,
		ulong Rax,
		ulong Rbx,
		ulong Rcx,
		ulong Rdx,
		ulong Rsi,
		ulong Rdi,
		ulong R8,
		ulong R9,
		ulong R10,
		ulong R11,
		ulong R12,
		ulong R13,
		ulong R14,
		ulong R15)
	{
		public bool IsValid => ThreadId != 0;
	}

	public string BackendName => "native-backend";

	public string? LastError { get; private set; }

	internal unsafe static ulong ReadCtxU64(void* contextRecord, int offset)
	{
		return *(ulong*)((byte*)contextRecord + offset);
	}

	private unsafe static ulong CallNativeEntry(void* entry)
	{
		var nativeEntry = (delegate* unmanaged[Cdecl]<ulong>)entry;
		return nativeEntry();
	}

	internal unsafe static void WriteCtxU64(void* contextRecord, int offset, ulong value)
	{
		*(ulong*)((byte*)contextRecord + offset) = value;
	}

	private unsafe static uint ReadCtxU32(void* contextRecord, int offset)
	{
		return *(uint*)((byte*)contextRecord + offset);
	}

	private unsafe static void WriteCtxU32(void* contextRecord, int offset, uint value)
	{
		*(uint*)((byte*)contextRecord + offset) = value;
	}

	private bool HasActiveExecutionThread => ReferenceEquals(_activeExecutionBackend, this);

	/// <summary>
	/// Host thread id currently inside a guest execution call, 0 when none is. Read by the stall
	/// watchdog from its own thread, which is why this is an ordinary field rather than one of the
	/// [ThreadStatic] execution-state slots above.
	/// </summary>
	private int _executingHostThreadId;

	/// <summary>
	/// Binds the debug frame view the dispatcher created for the frame about to
	/// run, so stall notifications reference the same frame the debugger saw at
	/// entry. Set to null when no debugger is attached.
	/// </summary>
	internal void SetActiveDebugFrame(ICpuDebugFrame? frame) => _activeDebugFrame = frame;

	/// <summary>
	/// Notifies an attached debugger of a detected execution stall. No-op when no
	/// debugger is attached or no frame is bound. The debugger may block here to
	/// present a break before the backend forces the guest out of the loop.
	/// </summary>
	private void NotifyDebuggerStall(
		CpuStallKind kind,
		in ImportStubEntry import,
		ulong instructionPointer,
		long dispatchIndex,
		ulong argument0,
		ulong argument1)
	{
		var hook = _debugHook;
		var frame = _activeDebugFrame;
		if (hook is null || frame is null)
		{
			return;
		}

		var export = import.Export;
		var exportDescription = export is null ? "unresolved" : $"{export.LibraryName}:{export.Name}";
		var detail = $"kind={kind}, nid={import.Nid}, export={exportDescription}, dispatch#{dispatchIndex}, " +
			$"rip=0x{instructionPointer:X16}, arg0=0x{argument0:X16}, arg1=0x{argument1:X16}";
		hook.OnStall(frame, new CpuStallInfo(
			kind,
			import.Nid,
			instructionPointer,
			dispatchIndex,
			argument0,
			argument1,
			detail,
			export?.LibraryName,
			export?.Name));
	}

	private CpuContext? ActiveCpuContext => HasActiveExecutionThread ? _activeCpuContext : _cpuContext;

	private ulong ActiveEntryReturnSentinelRip
	{
		get => HasActiveExecutionThread ? _activeEntryReturnSentinelRip : _entryReturnSentinelRip;
		set
		{
			if (HasActiveExecutionThread)
			{
				_activeEntryReturnSentinelRip = value;
			}
			else
			{
				_entryReturnSentinelRip = value;
			}
		}
	}

	private ulong ActiveGuestReturnSlotAddress =>
		HasActiveExecutionThread ? _activeGuestReturnSlotAddress : 0;

	private bool ActiveForcedGuestExit
	{
		// Host shutdown is requested from a UI or VideoOut thread. Native guest
		// workers have their own thread-local execution state, so they must also
		// observe the backend-wide shutdown flag.
		get => _forcedGuestExit || (HasActiveExecutionThread && _activeForcedGuestExit);
		set
		{
			if (HasActiveExecutionThread)
			{
				_activeForcedGuestExit = value;
			}
			else
			{
				_forcedGuestExit = value;
			}
		}
	}

	private bool ActiveGuestThreadYieldRequested
	{
		get => HasActiveExecutionThread ? _activeGuestThreadYieldRequested : _guestThreadYieldRequested;
		set
		{
			if (HasActiveExecutionThread)
			{
				_activeGuestThreadYieldRequested = value;
			}
			else
			{
				_guestThreadYieldRequested = value;
			}
		}
	}

	private string? ActiveGuestThreadYieldReason
	{
		get => HasActiveExecutionThread ? _activeGuestThreadYieldReason : _guestThreadYieldReason;
		set
		{
			if (HasActiveExecutionThread)
			{
				_activeGuestThreadYieldReason = value;
			}
			else
			{
				_guestThreadYieldReason = value;
			}
		}
	}

	private static void RestoreActiveExecutionThread(
		DirectExecutionBackend? previousBackend,
		CpuContext? previousContext,
		ulong previousSentinel,
		ulong previousReturnSlotAddress,
		bool previousForcedExit,
		bool previousYieldRequested,
		string? previousYieldReason)
	{
		_activeExecutionBackend = previousBackend;
		_activeCpuContext = previousContext;
		_activeEntryReturnSentinelRip = previousSentinel;
		_activeGuestReturnSlotAddress = previousReturnSlotAddress;
		_activeForcedGuestExit = previousForcedExit;
		_activeGuestThreadYieldRequested = previousYieldRequested;
		_activeGuestThreadYieldReason = previousYieldReason;
	}

	public DirectExecutionBackend(IModuleManager moduleManager) : this(moduleManager, installFaultHandling: true)
	{
	}

	// Fabricated signal-frame tests need initialized recovery state without installing process-wide handlers.
	internal unsafe DirectExecutionBackend(IModuleManager moduleManager, bool installFaultHandling)
	{
		if (RuntimeInformation.ProcessArchitecture != Architecture.X64 && !TranslatesGuestCode)
		{
			throw new PlatformNotSupportedException("Native guest execution requires an x64 process.");
		}

		_moduleManager = moduleManager ?? throw new ArgumentNullException("moduleManager");
		_selfHandle = GCHandle.Alloc(this);
		_selfHandlePtr = GCHandle.ToIntPtr(_selfHandle);
		_guestTlsBaseTlsIndex = TlsAlloc();
		_hostRspSlotTlsIndex = TlsAlloc();
		// Only the native guest worker loop reads these two, so platforms that
		// do not run it never spend a TLS slot on them.
		var nativeWorkers = (ExecutionPlatform.Capabilities & DirectExecutionCapabilities.NativeGuestWorkers) != 0;
		_workerDoneEventTlsIndex = nativeWorkers ? TlsAlloc() : uint.MaxValue;
		_tbbAbortEligibleTlsIndex = nativeWorkers ? TlsAlloc() : uint.MaxValue;
		if (_guestTlsBaseTlsIndex == uint.MaxValue || _hostRspSlotTlsIndex == uint.MaxValue)
		{
			throw new OutOfMemoryException("Failed to allocate native TLS slots");
		}
		// Win64-ABI helper routines the emitted call sites call. The platform
		// returns the kernel32 export where there is one and an equivalent
		// stub where there is not, so the emission code is identical everywhere.
		_tlsGetValueAddress = ExecutionPlatform.GetRuntimeRoutine(HostRuntimeFunction.TlsGetValue);
		if (_tlsGetValueAddress == 0 && !TranslatesGuestCode)
		{
			throw new InvalidOperationException(
				$"The {ExecutionPlatform.Name} execution platform provides no Win64 TlsGetValue routine.");
		}
		_setEventAddress = ExecutionPlatform.GetRuntimeRoutine(HostRuntimeFunction.SetEvent);
		_tlsBaseAddress = (nint)VirtualAlloc(null, 4096u, 12288u, 4u);
		if (_tlsBaseAddress == 0)
		{
			throw new OutOfMemoryException("Failed to allocate TLS base");
		}
		_ownedTlsBaseAddress = _tlsBaseAddress;
		_ownsTlsBaseAddress = true;
		SeedTlsLayout(_tlsBaseAddress);
		_hostRspSlotStorage = (nint)VirtualAlloc(null, 4096u, 12288u, 4u);
		if (_hostRspSlotStorage == 0)
		{
			throw new OutOfMemoryException("Failed to allocate host stack slot storage");
		}
		_unresolvedReturnStub = CreateUnresolvedReturnStub();
		_translation = TranslatesGuestCode ? new GuestTranslation() : null;
		_guestReturnStub = _translation is null ? CreateGuestReturnStub() : (nint)_translation.ReturnAddress;
		if (_guestReturnStub == 0)
		{
			throw new OutOfMemoryException("Failed to allocate guest return stub");
		}
		_workerAbortStub = CreateWorkerAbortStub();
		if (_workerAbortStub == 0 &&
			(ExecutionPlatform.Capabilities & DirectExecutionCapabilities.NativeGuestWorkers) != 0)
		{
			Console.Error.WriteLine(
				"[LOADER][WARN] Worker abort stub unavailable; TBB execute-fault recover will use host_exit");
		}
		if (installFaultHandling) SetupExceptionHandler();
		// Cover the Astro TBB spawn storm (often 8–12 concurrent tbb_thead).
		if (installFaultHandling) PrewarmNativeGuestWorkers(Math.Max(NativeWorkerMaxConcurrent, 4));
	}

	NativeCpuSessionStatistics INativeCpuSessionStatisticsProvider.LastSessionStatistics =>
		new(
			Volatile.Read(ref _lastSessionImportsHit),
			Volatile.Read(ref _lastSessionUniqueNidsHit));

	private NativeFunctionTrace? _nativeFunctionTrace;

	public bool TryExecute(CpuContext context, ulong entryPoint, Generation generation, IReadOnlyDictionary<ulong, string> importStubs, IReadOnlyDictionary<string, ulong> runtimeSymbols, CpuExecutionOptions executionOptions, out OrbisGen2Result result)
	{
		var sessionCounters = new NativeImportSessionCounters();
		Volatile.Write(ref _lastSessionImportsHit, 0);
		Volatile.Write(ref _lastSessionUniqueNidsHit, 0);
		Volatile.Write(ref _activeImportSessionCounters, sessionCounters);
		try
		{
			return TryExecuteCore(context, entryPoint, generation, importStubs, runtimeSymbols, executionOptions, out result);
		}
		finally
		{
			Interlocked.CompareExchange(ref _activeImportSessionCounters, null, sessionCounters);
			var statistics = sessionCounters.Snapshot();
			Volatile.Write(ref _lastSessionImportsHit, statistics.ImportsHit);
			Volatile.Write(ref _lastSessionUniqueNidsHit, statistics.UniqueNidsHit);
		}
	}

	private bool TryExecuteCore(CpuContext context, ulong entryPoint, Generation generation, IReadOnlyDictionary<ulong, string> importStubs, IReadOnlyDictionary<string, ulong> runtimeSymbols, CpuExecutionOptions executionOptions, out OrbisGen2Result result)
	{
		Console.Error.WriteLine("[LOADER][INFO] === Execute START ===");
		Console.Error.WriteLine($"[LOADER][INFO] EntryPoint: 0x{entryPoint:X16}, ImportStubs: {importStubs.Count}");
		Console.Error.WriteLine($"[LOADER][INFO] RuntimeSymbols: {runtimeSymbols.Count}");
		Console.Error.WriteLine(_moduleManager.TryGetExport("QrZZdJ8XsX0", out ExportedFunction export) ? ("[LOADER][INFO] ExportCheck fputs: " + export.LibraryName + ":" + export.Name) : "[LOADER][INFO] ExportCheck fputs: MISSING");
		Console.Error.WriteLine(_moduleManager.TryGetExport("L-Q3LEjIbgA", out ExportedFunction export2) ? ("[LOADER][INFO] ExportCheck map_direct: " + export2.LibraryName + ":" + export2.Name) : "[LOADER][INFO] ExportCheck map_direct: MISSING");
		_entryPoint = entryPoint;
		_cpuContext = context;
		_debugHook = executionOptions.DebugHook;
		_modeGuestStubs = executionOptions.ModeGuestStubs;
		_returnFallbackTarget = context[CpuRegister.Rsi];
		Volatile.Write(ref _globalFallbackTarget, _returnFallbackTarget);
		Volatile.Write(ref _globalUnresolvedReturnStub, (ulong)_unresolvedReturnStub);
		result = OrbisGen2Result.ORBIS_GEN2_OK;
		LastError = null;
		_hostShutdownReason = null;
		_hostShutdownEntryRedirected = 0;
		HostShutdownCompleted = false;
		InitializeRuntimeSymbolIndex(runtimeSymbols);
		_recentImportTraceCount = 0;
		_recentImportTraceWriteIndex = 0;
		_distinctImportNidHistoryCount = 0;
		_distinctImportNidHistoryWriteIndex = 0;
		_lastDistinctImportNid = string.Empty;
		_consecutiveStrlenImports = 0;
		_strlenPreludeLogged = false;
		_logStrlenImports = string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_STRLEN"), "1", StringComparison.Ordinal);
		_logStrlenBursts = _logStrlenImports ||
			string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_STRLEN_BURSTS"), "1", StringComparison.Ordinal);
		_logGuestContext = string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_CONTEXT"), "1", StringComparison.Ordinal);
		var ignoreGuestInt41Env = Environment.GetEnvironmentVariable("SHARPEMU_IGNORE_INT41");
		_ignoreGuestInt41 = !string.Equals(ignoreGuestInt41Env, "0", StringComparison.Ordinal) &&
			!string.Equals(ignoreGuestInt41Env, "false", StringComparison.OrdinalIgnoreCase);
		_ignoreGuestInt41WithoutLimit = string.Equals(ignoreGuestInt41Env, "always", StringComparison.OrdinalIgnoreCase);
		_guestBreaks.Clear();
		_failedImports.Clear();
		_logGuestThreads = string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_GUEST_THREADS"), "1", StringComparison.Ordinal);
		_logUsleep = string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_USLEEP"), "1", StringComparison.Ordinal);
		_logFiber = string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_FIBER"), "1", StringComparison.Ordinal);
		_logBootstrap = string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_BOOTSTRAP"), "1", StringComparison.Ordinal);
		_logAllImports = string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_ALL_IMPORTS"), "1", StringComparison.Ordinal);
		// Periodic Import# spam (every 100k, early bands, NID samples) is on
		// only when explicitly requested — default stderr traffic was a measurable tax.
		_logImportPeriodic = string.Equals(
			Environment.GetEnvironmentVariable("SHARPEMU_LOG_IMPORT_PERIODIC"),
			"1",
			StringComparison.Ordinal);
		_logImportFrames = string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_IMPORT_FRAMES"), "1", StringComparison.Ordinal);
		_logImportRecent = string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_IMPORT_RECENT"), "1", StringComparison.Ordinal);
		_logStackCheck = string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_STACK_CHK"), "1", StringComparison.Ordinal);
		_probeImportReturn = Environment.GetEnvironmentVariable("SHARPEMU_PROBE_IMPORT_RET");
		_probeImportReturnAddress = ParseOptionalHexAddress(
			Environment.GetEnvironmentVariable("SHARPEMU_PROBE_IMPORT_RET_ADDRESS"));
		_probeImportReturnAddressCount = 0;
		InitializeMutexTrace();
		_probeImportRootAddress = ParseOptionalHexAddress(
			Environment.GetEnvironmentVariable("SHARPEMU_PROBE_IMPORT_ROOT_ADDRESS"));
		_importFilter = Environment.GetEnvironmentVariable("SHARPEMU_LOG_IMPORT_FILTER");
		_importFilterSet = !string.IsNullOrWhiteSpace(_importFilter);
		// Every per-call diagnostic DispatchImportCore runs before a leaf dispatch, decided once:
		// all of them are fixed for the session from here on.
		_leafDiagnosticsOff = !_logAllImports && !_importFilterSet && !_perfHleHistogram && !_profileGuestRip &&
			_probeImportReturnAddress == 0 && !SharpEmu.Libs.Diagnostics.AgcRegisterPacketProfile.Enabled;
		_disableImportLoopGuard = !string.Equals(
			Environment.GetEnvironmentVariable("SHARPEMU_DISABLE_IMPORT_LOOP_GUARD"),
			"0",
			StringComparison.Ordinal);
		_importLoopGuardSeconds = GetImportLoopGuardSeconds();
		_entryReturnSentinelRip = 0uL;
		_forcedGuestExit = false;
		StartGuestFlowTraces();
		HostSessionControl.SetShutdownHandler(RequestHostShutdown);
		_importLoopSignatureCount = 0;
		_importLoopSignatureWriteIndex = 0;
		_importLoopPatternHits = 0;
		_importLoopPatternStartTimestamp = 0;
		lock (_importResultLogSampleGate)
		{
			_importResultLogSamples.Clear();
		}
		_unresolvedImports.Clear();
		lock (_lazyCommitRangeGate)
		{
			_prtLazyCommitRanges.Clear();
		}
		var carriesThreads = _moduleStartLeftThreads;
		_moduleStartLeftThreads = false;
		if (carriesThreads)
		{
			// Same process, same main thread, new context: an exception for it needs the current one.
			RegisterGuestThreadContext(KernelPthreadState.GetCurrentThreadHandle(), context);
		}
		else
		{
			ClearGuestThreads();
		}
		_contextualUnresolvedReturnSites.Clear();
		_stallWatchdogTriggered = 0;
		_stallWatchdogStop = false;
		_readyDispatchStop = false;
		_patchedEa020eLookupCall = false;
		MarkExecutionProgress();
		BindTlsBase(context);
		ExecutionPlatform.RouteGuestFaultsOnCurrentThread();
		if (!carriesThreads)
		{
			_schedulerBeforeProcess = GuestThreadExecution.Scheduler;
		}
		GuestThreadExecution.Scheduler = this;
		try
		{
			if (carriesThreads)
			{
				// A running thread may be inside any trampoline or TLS stub, so those stay; only new modules get theirs.
				if (!TryInstallAdditionalModule(importStubs, runtimeSymbols, out var moduleError))
				{
					LastError = moduleError;
					result = OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
					return false;
				}
			}
			else if (!SetupImportStubs(importStubs))
			{
				if (string.IsNullOrEmpty(LastError))
				{
					LastError = "SetupImportStubs failed";
				}
				result = OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
				return false;
			}
			if (_translation is null)
			{
				if (!carriesThreads)
				{
					CreateTlsHandler();
				}
				PatchTlsPatterns();
			}
            _nativeFunctionTrace ??= NativeFunctionTrace.FromEnvironment();
			var completed = ExecuteEntry(context, entryPoint, executionOptions.ModuleStart, out result);
			_moduleStartLeftThreads = completed && executionOptions.ModuleStart && HasGuestThreads();
			return completed;
		}
		catch (Exception ex)
		{
			HostShutdownCompleted = false;
			LastError = "Exception in TryExecute: " + ex.GetType().Name + ": " + ex.Message;
			Console.Error.WriteLine("[LOADER][ERROR] " + LastError);
			Console.Error.WriteLine("[LOADER][ERROR] Stack trace: " + ex.StackTrace);
			result = OrbisGen2Result.ORBIS_GEN2_ERROR_CPU_TRAP;
			return false;
		}
		finally
		{
			HostSessionControl.SetShutdownHandler(null);
			// Threads that go on need their scheduler between two module starts, too.
			if (!_moduleStartLeftThreads)
			{
				GuestThreadExecution.Scheduler = _schedulerBeforeProcess;
				_schedulerBeforeProcess = null;
			}
			// Next to the result, because the lines of the single calls are lost when a log is cut to its end.
			ReportUnresolvedImports();
			Console.Error.WriteLine("[LOADER][INFO] === Execute END (LastError: " + (LastError ?? "null") + ") ===");
		}
	}

	private bool CompleteNativeEntryResult(ulong returnValue, bool nativeReturned, out OrbisGen2Result result)
	{
		HostShutdownCompleted = false;
		if (ActiveForcedGuestExit)
		{
			result = OrbisGen2Result.ORBIS_GEN2_ERROR_CPU_TRAP;
			if (nativeReturned && Volatile.Read(ref _hostShutdownEntryRedirected) != 0 &&
				Volatile.Read(ref _hostShutdownReason) is { } reason && string.IsNullOrEmpty(LastError))
			{
				HostShutdownCompleted = true;
				LastError = reason + " Native entry returned after the host-stop redirect; guest teardown is unverified.";
				Console.Error.WriteLine("[LOADER][INFO] " + LastError);
				return false;
			}
			if (string.IsNullOrEmpty(LastError)) LastError = "Guest execution was forced to unwind to host; cause not classified.";
			Console.Error.WriteLine("[LOADER][ERROR] " + LastError);
			return false;
		}
		if (returnValue == 0)
		{
			result = OrbisGen2Result.ORBIS_GEN2_OK;
			LastError = null;
			return true;
		}
		result = OrbisGen2Result.ORBIS_GEN2_ERROR_CPU_TRAP;
		if (string.IsNullOrEmpty(LastError)) LastError = $"Guest entry point returned non-zero: {returnValue}";
		Console.Error.WriteLine("[LOADER][ERROR] " + LastError);
		return false;
	}

	private void ReportUnresolvedImports()
	{
		if (_unresolvedImports.TakeSummary() is { } unresolvedImports)
		{
			Console.Error.WriteLine("[LOADER][WARN] " + unresolvedImports);
		}
	}

	internal void RequestHostShutdown(string reason)
	{
		var requestedReason = string.IsNullOrWhiteSpace(reason)
			? "Host shutdown requested."
			: $"Host shutdown requested: {reason}";
		// Callback scopes clear/restore LastError. A request is a separate cause,
		// not proof of return, and must not replace a real execution failure.
		Interlocked.CompareExchange(ref _hostShutdownReason, requestedReason, null);
		Volatile.Write(ref _forcedGuestExit, true);
		Console.Error.WriteLine($"[LOADER][INFO] {Volatile.Read(ref _hostShutdownReason)}");
		// Process exit can bypass disposal; finish the retained trace before returning to the caller.
		ReportUnresolvedImports();
		WriteGuestFlowTraces();
		DsTrace.Shutdown();
	}

	private bool SetupImportStubs(IReadOnlyDictionary<ulong, string> importStubs)
	{
		Console.Error.WriteLine($"[LOADER][INFO] Setting up {importStubs.Count} import stubs...");
		ClearImportHandlerTrampolines();
		ConfigureGuestFastPath();
		_guestStubCount = 0;
		ConfigureGuestStubs();
		_importEntries = new ImportStubEntry[importStubs.Count];
		HashSet<ulong> hashSet = new HashSet<ulong>(importStubs.Keys);
		int num = 0;
		int num2 = 0;
		int num3 = 0;
		foreach (var (num4, text2) in importStubs)
		{
			_ = _moduleManager.TryGetExport(text2, out var resolvedExport);
			_importEntries[num] = new ImportStubEntry(
				num4,
				text2,
				resolvedExport,
				IsLeafImport(text2),
				IsNoBlockLeafImport(text2),
				ShouldSuppressStrlenTrace(text2),
				IsImportLoopGuardBoundary(text2),
				StableHash64(text2));
			if ((num4 >= 34393242112L && num4 <= 34393242624L) || (num4 >= 34393258496L && num4 <= 34393259008L))
			{
				if (resolvedExport is not null)
				{
					Console.Error.WriteLine($"[LOADER][INFO] ImportStubMap: 0x{num4:X16} -> {resolvedExport.LibraryName}:{resolvedExport.Name} ({text2})");
				}
				else
				{
					Console.Error.WriteLine($"[LOADER][INFO] ImportStubMap: 0x{num4:X16} -> {text2}");
				}
			}
			if (TryResolveDirectImportTarget(text2, out var targetAddress, out var resolvedSymbol) && !hashSet.Contains(targetAddress))
			{
				if (_logAllImports)
				{
					Console.Error.WriteLine($"[LOADER][DEBUG] SetupImportStubs: Direct bridge for {text2} -> 0x{targetAddress:X16}");
				}
				if (!PatchImportStub((nint)(long)num4, (nint)(long)targetAddress))
				{
					LastError = $"Failed to patch direct import stub at 0x{num4:X16}";
					return false;
				}
				num3++;
				num2++;
				if (num3 <= 48)
				{
					Console.Error.WriteLine(
						$"[LOADER][INFO] LLE redirect: 0x{num4:X16} {text2} -> {resolvedSymbol}@0x{targetAddress:X16}");
				}
				num++;
				continue;
			}
			if (TryCreateNativeImportIntrinsic(text2, out var intrinsicAddress))
			{
				if (!PatchImportStub((nint)(long)num4, intrinsicAddress))
				{
					LastError = $"Failed to patch native intrinsic import stub at 0x{num4:X16}";
					return false;
				}
				num2++;
				num++;
				continue;
			}
			nint num5 = CreateImportHandlerTrampoline(num);
			if (num5 == 0)
			{
				LastError = "Failed to create import trampoline for NID " + text2;
				return false;
			}
			// The fork's fast-path stubs (Darwin TLS block, Rosetta-tuned copies, host clocks) answer first;
			// upstream's guest stubs take the imports they do not cover.
			if (TryCreateGuestFastPathStub(text2, num5, out var fastPathStub))
			{
				num5 = fastPathStub;
			}
			else if (TryCreateGuestStub(text2, num5, out var guestStub))
			{
				num5 = guestStub;
			}
			if (_logAllImports)
			{
				Console.Error.WriteLine($"[LOADER][DEBUG] SetupImportStubs: Trampoline for {text2} -> 0x{num5:X16}");
			}
			if (!PatchImportStub((nint)num4, num5))
			{
				LastError = $"Failed to patch import stub at 0x{num4:X16}";
				return false;
			}
			num2++;
			num++;
		}
		Console.Error.WriteLine($"[LOADER][INFO] Setup {num2}/{importStubs.Count} import stubs (direct bridge, lle_redirects={num3}, fast_path_stubs={_guestFastPathStubCount}, guest_stubs={_guestStubCount})");
		// A thunked import never reaches the gateway, so it never appears in the
		// import profile. Say how many were thunked, or a profile comparison
		// would read the missing rows as calls that stopped happening.
		Console.Error.WriteLine(
			$"[LOADER][INFO] native_import_thunks constant_zero={_nativeConstantThunkCount} " +
			$"allowed={_nativeConstantThunksAllowed} (SHARPEMU_NATIVE_IMPORT_THUNKS=0 to disable)");
		PublishImportProfileNames();
		return num2 == importStubs.Count;
	}

	internal bool TryInstallAdditionalModule(
		IReadOnlyDictionary<ulong, string> importStubs,
		IReadOnlyDictionary<string, ulong> runtimeSymbols,
		out string? error)
	{
		error = null;
		lock (_runtimeModuleGate)
		{
			InitializeRuntimeSymbolIndex(runtimeSymbols);

			var currentEntries = Volatile.Read(ref _importEntries);
			var knownAddresses = new HashSet<ulong>(currentEntries.Select(entry => entry.Address));
			var additionalStubs = importStubs
				.Where(entry => !knownAddresses.Contains(entry.Key))
				.OrderBy(entry => entry.Key)
				.ToArray();
			var allStubAddresses = new HashSet<ulong>(importStubs.Keys);
			if (additionalStubs.Length != 0)
			{
				var combinedEntries = new ImportStubEntry[currentEntries.Length + additionalStubs.Length];
				Array.Copy(currentEntries, combinedEntries, currentEntries.Length);
				for (var i = 0; i < additionalStubs.Length; i++)
				{
					var (address, nid) = additionalStubs[i];
					_ = _moduleManager.TryGetExport(nid, out var resolvedExport);
					combinedEntries[currentEntries.Length + i] = new ImportStubEntry(
						address,
						nid,
						resolvedExport,
						IsLeafImport(nid),
						IsNoBlockLeafImport(nid),
						ShouldSuppressStrlenTrace(nid),
						IsImportLoopGuardBoundary(nid),
						StableHash64(nid));
				}

				// Import trampolines contain an index into this array. Publish the complete
				// immutable snapshot before any newly patched stub can execute.
				Volatile.Write(ref _importEntries, combinedEntries);
			}
			for (var i = 0; i < currentEntries.Length; i++)
			{
				var entry = currentEntries[i];
				if (TryResolveDirectImportTarget(entry.Nid, out var targetAddress, out _) &&
					!allStubAddresses.Contains(targetAddress) &&
					!PatchImportStub((nint)(long)entry.Address, (nint)(long)targetAddress))
				{
					error = $"failed to bind existing import at 0x{entry.Address:X16} to the runtime module";
					return false;
				}
			}

			for (var i = 0; i < additionalStubs.Length; i++)
			{
				var (address, nid) = additionalStubs[i];
				if (TryResolveDirectImportTarget(nid, out var targetAddress, out _) &&
					!allStubAddresses.Contains(targetAddress))
				{
					if (!PatchImportStub((nint)(long)address, (nint)(long)targetAddress))
					{
						error = $"failed to patch runtime direct import at 0x{address:X16}";
						return false;
					}

					continue;
				}

				if (TryCreateNativeImportIntrinsic(nid, out var intrinsicAddress))
				{
					if (!PatchImportStub((nint)(long)address, intrinsicAddress))
					{
						error = $"failed to patch runtime intrinsic import at 0x{address:X16}";
						return false;
					}

					continue;
				}

				var importIndex = currentEntries.Length + i;
				var trampoline = CreateImportHandlerTrampoline(importIndex);
				if (trampoline != 0 &&
					TryCreateGuestFastPathStub(nid, trampoline, out var runtimeFastPathStub))
				{
					trampoline = runtimeFastPathStub;
				}
				else if (trampoline != 0 && TryCreateGuestStub(nid, trampoline, out var runtimeGuestStub))
				{
					trampoline = runtimeGuestStub;
				}
				if (trampoline == 0 || !PatchImportStub((nint)(long)address, trampoline))
				{
					error = $"failed to install runtime import trampoline at 0x{address:X16}";
					return false;
				}
			}

			Console.Error.WriteLine(
				$"[LOADER][INFO] Installed {additionalStubs.Length} runtime module import stub(s).");
			return true;
		}
	}

	private unsafe bool TryCreateNativeImportIntrinsic(string nid, out nint address)
	{
		if (IsHlePreferredNid(nid))
		{
			address = 0;
			return false;
		}

		// sceKernelUsleep stays on the HLE export: a native stub can only round to Win32 Sleep milliseconds,
		// which overshoots every wait by most of a scheduler tick and starves loops paced by usleep.
		if (nid == "1jfXLRVzisc")
		{
			address = 0;
			return false;
		}

		// The process-time counter runs at the kernel TSC frequency (sceKernelGetProcessTimeCounterFrequency),
		// which a stub reading the raw host counter does not match: it stays on the export.
		if (nid == "fgxnMeTNUtY")
		{
			address = 0;
			return false;
		}

		var intrinsic = NativeImportIntrinsicCode(nid, KernelRuntimeCompatExports.GuestTscMultiplier);
		if (intrinsic.IsEmpty)
		{
			address = 0;
			return false;
		}

		byte[] code = [.. AsInstalled(intrinsic.ToArray())];
		var intrinsicAllocationSize = (nuint)Math.Max(code.Length, 128);
		void* memory = VirtualAlloc(null, intrinsicAllocationSize, 12288u, 64u);
		if (memory == null)
		{
			address = 0;
			return false;
		}

		code.CopyTo(new Span<byte>(memory, code.Length));
		uint oldProtect = 0;
		if (!VirtualProtect(memory, intrinsicAllocationSize, 32u, &oldProtect))
		{
			VirtualFree(memory, 0u, 32768u);
			address = 0;
			return false;
		}

		FlushInstructionCache(GetCurrentProcess(), memory, (nuint)code.Length);
		address = (nint)memory;
		_importHandlerTrampolines.Add(address);
		return true;
	}

	/// <summary>The code of an import the guest's side answers without the emulator; empty for every other one.</summary>
	internal static ReadOnlySpan<byte> NativeImportIntrinsicCode(string nid, ulong tscMultiplier)
	{
		var code = NativeImportIntrinsicTemplate(nid, tscMultiplier);
		if (nid != "-2IRUCO--PM" || tscMultiplier == 0 || code.IsEmpty)
		{
			return code;
		}

		var counter = code.ToArray();
		BitConverter.TryWriteBytes(counter.AsSpan(11), tscMultiplier);
		return counter;
	}

	private static ReadOnlySpan<byte> NativeImportIntrinsicTemplate(string nid, ulong tscMultiplier) =>
		nid switch
		{
			"-2IRUCO--PM" when !KernelRuntimeCompatExports.HostTscIsRdtsc => default,
			"-2IRUCO--PM" when tscMultiplier == 0 =>
			[
				0x0F, 0x31,
				0x48, 0xC1, 0xE2, 0x20,
				0x48, 0x09, 0xD0,
				0xC3,
			],
			"-2IRUCO--PM" =>
			[
				0x0F, 0x31,
				0x48, 0xC1, 0xE2, 0x20,
				0x48, 0x09, 0xD0,
				0x48, 0xB9, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
				0x48, 0xF7, 0xE1,
				0x48, 0x0F, 0xAC, 0xD0, 0x20,
				0xC3,
			],
			"j4ViWNHEgww" =>
			[
				0x31, 0xC0,
				0x48, 0xC7, 0xC1, 0xFF, 0xFF, 0xFF, 0xFF,
				0xF2, 0xAE,
				0x48, 0xF7, 0xD1,
				0x48, 0x8D, 0x41, 0xFF,
				0xC3,
			],
			"5jNubw4vlAA" =>
			[
				0x31, 0xC0,
				0x48, 0x85, 0xF6,
				0x74, 0x0E,
				0x80, 0x3C, 0x07, 0x00,
				0x74, 0x08,
				0x48, 0xFF, 0xC0,
				0x48, 0x39, 0xF0,
				0x72, 0xF2,
				0xC3,
			],
			"LHMrG7e8G78" or "WkkeywLJcgU" =>
			[
				0x31, 0xC0,
				0x66, 0x83, 0x3C, 0x47, 0x00,
				0x74, 0x05,
				0x48, 0xFF, 0xC0,
				0xEB, 0xF4,
				0xC3,
			],
			"Ovb2dSJOAuE" =>
			[
				0x0F, 0xB6, 0x07,
				0x0F, 0xB6, 0x16,
				0x29, 0xD0,
				0x75, 0x0C,
				0x84, 0xD2,
				0x74, 0x08,
				0x48, 0xFF, 0xC7,
				0x48, 0xFF, 0xC6,
				0xEB, 0xEA,
				0xC3,
			],
			"aesyjrHVWy4" =>
			[
				0x31, 0xC0,
				0x48, 0x85, 0xD2,
				0x74, 0x19,
				0x0F, 0xB6, 0x07,
				0x0F, 0xB6, 0x0E,
				0x29, 0xC8,
				0x75, 0x0F,
				0x84, 0xC9,
				0x74, 0x0B,
				0x48, 0xFF, 0xC7,
				0x48, 0xFF, 0xC6,
				0x48, 0xFF, 0xCA,
				0x75, 0xE7,
				0xC3,
			],
			// strcasecmp: ASCII folding like the HLE export, and the same answer for null
			// arguments (0 when both are null, 1 otherwise) instead of faulting.
			"AV6ipCNa4Rw" =>
			[
				0x48, 0x85, 0xFF,             // test rdi, rdi
				0x74, 0x34,                   // jz null
				0x48, 0x85, 0xF6,             // test rsi, rsi
				0x74, 0x2F,                   // jz null
				0x0F, 0xB6, 0x07,
				0x0F, 0xB6, 0x16,
				0x8D, 0x48, 0xBF,
				0x83, 0xF9, 0x19,
				0x77, 0x03,
				0x83, 0xC0, 0x20,
				0x8D, 0x4A, 0xBF,
				0x83, 0xF9, 0x19,
				0x77, 0x03,
				0x83, 0xC2, 0x20,
				0x29, 0xD0,
				0x75, 0x0C,
				0x85, 0xD2,
				0x74, 0x08,
				0x48, 0xFF, 0xC7,
				0x48, 0xFF, 0xC6,
				0xEB, 0xD4,
				0x48, 0x98,                   // cdqe: sign-extend like the HLE export
				0xC3,
				0x31, 0xC0,                   // null: xor eax, eax
				0x48, 0x39, 0xF7,             // cmp rdi, rsi
				0x0F, 0x95, 0xC0,             // setne al
				0xC3,
			],
			"viiwFMaNamA" =>
			[
				0x0F, 0xB6, 0x16,
				0x84, 0xD2,
				0x74, 0x2D,
				0x0F, 0xB6, 0x07,
				0x84, 0xC0,
				0x74, 0x2A,
				0x38, 0xD0,
				0x75, 0x1D,
				0x4C, 0x8D, 0x47, 0x01,
				0x4C, 0x8D, 0x4E, 0x01,
				0x41, 0x0F, 0xB6, 0x09,
				0x84, 0xC9,
				0x74, 0x12,
				0x41, 0x38, 0x08,
				0x75, 0x08,
				0x49, 0xFF, 0xC0,
				0x49, 0xFF, 0xC1,
				0xEB, 0xEB,
				0x48, 0xFF, 0xC7,
				0xEB, 0xD3,
				0x48, 0x89, 0xF8,
				0xC3,
				0x31, 0xC0,
				0xC3,
			],
			"pNtJdE3x49E" or "fV2xHER+bKE" =>
			[
				0x0F, 0xB7, 0x07,
				0x0F, 0xB7, 0x16,
				0x29, 0xD0,
				0x75, 0x0F,
				0x66, 0x85, 0xD2,
				0x74, 0x0A,
				0x48, 0x83, 0xC7, 0x02,
				0x48, 0x83, 0xC6, 0x02,
				0xEB, 0xE7,
				// Match HLE's -1/0/1 ordering; some guests test for exactly 1.
				0x85, 0xC0,                   // test eax,eax
				0x0F, 0x9F, 0xC1,             // setg cl
				0xC1, 0xF8, 0x1F,             // sar eax,31
				0x08, 0xC8,                   // or al,cl
				0xC3,
			],
			"E8wCoUEbfzk" =>
			[
				0x31, 0xC0,
				0x48, 0x85, 0xD2,
				0x74, 0x1C,
				0x0F, 0xB7, 0x07,
				0x0F, 0xB7, 0x0E,
				0x29, 0xC8,
				0x75, 0x12,
				0x66, 0x85, 0xC9,
				0x74, 0x0D,
				0x48, 0x83, 0xC7, 0x02,
				0x48, 0x83, 0xC6, 0x02,
				0x48, 0xFF, 0xCA,
				0x75, 0xE4,
				0x85, 0xC0,                   // test eax,eax
				0x0F, 0x9F, 0xC1,             // setg cl
				0xC1, 0xF8, 0x1F,             // sar eax,31
				0x08, 0xC8,                   // or al,cl
				0xC3,
			],
			"kiZSXIWd9vg" =>
			[
				0x48, 0x89, 0xF8,
				0x8A, 0x16,
				0x88, 0x17,
				0x48, 0xFF, 0xC6,
				0x48, 0xFF, 0xC7,
				0x84, 0xD2,
				0x75, 0xF2,
				0xC3,
			],
			"6sJWiWSRuqk" =>
			[
				0x48, 0x89, 0xF8,
				0x48, 0x85, 0xD2,
				0x74, 0x20,
				0x8A, 0x0E,
				0x88, 0x0F,
				0x48, 0xFF, 0xC7,
				0x48, 0xFF, 0xCA,
				0x74, 0x14,
				0x84, 0xC9,
				0x74, 0x05,
				0x48, 0xFF, 0xC6,
				0xEB, 0xEB,
				0xC6, 0x07, 0x00,
				0x48, 0xFF, 0xC7,
				0x48, 0xFF, 0xCA,
				0x75, 0xF5,
				0xC3,
			],
			"Q3VBxCXhUHs" =>
			[
				0x48, 0x89, 0xF8,
				0x48, 0x85, 0xD2,
				0x74, 0x11,
				0x44, 0x8A, 0x06,
				0x44, 0x88, 0x07,
				0x48, 0xFF, 0xC6,
				0x48, 0xFF, 0xC7,
				0x48, 0xFF, 0xCA,
				0x75, 0xEF,
				0xC3,
			],
			"8zTFvBIAIN8" =>
			[
				0x49, 0x89, 0xF8,
				0x48, 0x89, 0xF0,
				0x48, 0x89, 0xD1,
				0xF3, 0xAA,
				0x4C, 0x89, 0xC0,
				0xC3,
			],
			_ => default,
		};

	private bool TryResolveDirectImportTarget(string nid, out ulong targetAddress, out string resolvedSymbol)
	{
		targetAddress = 0uL;
		resolvedSymbol = string.Empty;
		if (string.IsNullOrWhiteSpace(nid) || string.Equals(nid, RuntimeStubNids.KernelDynlibDlsym, StringComparison.Ordinal))
		{
			return false;
		}
		if (IsHlePreferredNid(nid))
		{
			return false;
		}

		if (_moduleManager.TryGetExport(nid, out ExportedFunction export))
		{
			var preferLleForLibc = IsLibcLibrary(export.LibraryName) && PreferLleForLibcExport(export.Name);
			if (!ShouldResolveRegisteredExportViaLle(export, preferLleForLibc))
			{
				if (_logAllImports && IsKernelLibrary(export.LibraryName))
				{
					Console.Error.WriteLine($"[LOADER][DEBUG] TryResolveDirectImportTarget: {nid} ({export.LibraryName}:{export.Name}) -> HLE (kernel library)");
				}
				return false;
			}
			if (TryResolveRuntimeSymbolAddress(nid, out var value2) && IsDirectImportTargetUsable(value2))
			{
				targetAddress = value2;
				resolvedSymbol = nid;
				return true;
			}
			foreach (string item in EnumerateRuntimeSymbolCandidates(export.Name))
			{
				if (TryResolveRuntimeSymbolAddress(item, out value2) && IsDirectImportTargetUsable(value2))
				{
					targetAddress = value2;
					resolvedSymbol = item;
					return true;
				}
			}
			return false;
		}

		if (_logAllImports)
		{
			Console.Error.WriteLine($"[LOADER][DEBUG] TryResolveDirectImportTarget: {nid} not in HLE table, checking runtime symbols...");
		}

		var hasCatalogSymbol = Aerolib.Instance.TryGetByNid(nid, out var symbolByNid);
		if (hasCatalogSymbol &&
			IsLibcFileObjectExport(symbolByNid.ExportName) &&
			!PreferLleForLibcExport(symbolByNid.ExportName))
		{
			// HLE FILE objects and native FILE objects use different layouts.
			// Do not mix them unless all libc exports use LLE.
			return false;
		}

		if (TryResolveRuntimeSymbolAddress(nid, out var directValue) && IsDirectImportTargetUsable(directValue))
		{
			targetAddress = directValue;
			resolvedSymbol = nid;
			if (_logAllImports)
			{
				Console.Error.WriteLine($"[LOADER][DEBUG] TryResolveDirectImportTarget: {nid} -> runtime symbol 0x{targetAddress:X16}");
			}
			return true;
		}

		if (hasCatalogSymbol)
		{
			if (!PreferLleForLibcExport(symbolByNid.ExportName))
			{
				return false;
			}
			foreach (string item in EnumerateRuntimeSymbolCandidates(symbolByNid.ExportName))
			{
				if (TryResolveRuntimeSymbolAddress(item, out var value) && IsDirectImportTargetUsable(value))
				{
					targetAddress = value;
					resolvedSymbol = item;
					return true;
				}
			}
		}
		return false;
	}

	internal static bool ShouldResolveRegisteredExportViaLle(
		ExportedFunction export,
		bool preferLleForLibc)
	{
		ArgumentNullException.ThrowIfNull(export);
		return !IsKernelLibrary(export.LibraryName) && (export.PreferLle || preferLleForLibc);
	}

	// The named libc deviations that stay on HLE (LibcRoutingPolicy).
	private static bool IsHlePreferredNid(string nid) => LibcRoutingPolicy.IsHleDeviation(nid);

	private static bool IsLibcLibrary(string libraryName)
	{
		return !string.IsNullOrWhiteSpace(libraryName) && libraryName.IndexOf("libc", StringComparison.OrdinalIgnoreCase) >= 0;
	}

	private static bool IsKernelLibrary(string libraryName)
	{
		if (string.IsNullOrWhiteSpace(libraryName))
		{
			return false;
		}
		return libraryName.Equals("libKernel", StringComparison.OrdinalIgnoreCase) ||
			   libraryName.Equals("libKernelExt", StringComparison.OrdinalIgnoreCase) ||
			   libraryName.IndexOf("Kernel", StringComparison.OrdinalIgnoreCase) >= 0;
	}

	private static volatile bool _payloadLibcModuleLoaded;

	internal static void ConfigurePayloadLibcModule(bool loaded) => _payloadLibcModuleLoaded = loaded;

	private bool PreferLleForLibcExport(string exportName)
	{
		if (string.IsNullOrWhiteSpace(exportName))
		{
			return false;
		}
		if (string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_DISABLE_LLE_LIBC"), "1", StringComparison.Ordinal))
		{
			return false;
		}
		if (LibcRoutingPolicy.LleFirst)
		{
			// The loaded libc.prx wins; TryResolveDirectImportTarget still falls
			// back to HLE when the module does not provide a usable symbol.
			LibcRoutingPolicy.LogOnce();
			return true;
		}
		var value = Environment.GetEnvironmentVariable("SHARPEMU_LLE_LIBC_SAFE_ONLY");
		if (string.Equals(value, "off", StringComparison.OrdinalIgnoreCase) ||
			string.Equals(value, "false", StringComparison.OrdinalIgnoreCase) ||
			string.Equals(value, "none", StringComparison.OrdinalIgnoreCase))
		{
			return false;
		}
		if (_payloadLibcModuleLoaded ||
			string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LLE_LIBC_ALL"), "1", StringComparison.Ordinal))
		{
			return true;
		}
		if (IsLibcAllocatorExport(exportName))
		{
			return CanUseLleLibcAllocatorExport(exportName);
		}
		if (IsLibcNativeFormattingExport(exportName))
		{
			return HasUsableLleLibcExport("tcVi5SivF7Q", "sprintf");
		}
		if (IsLibcFileObjectExport(exportName))
		{
			return HasUsableLleLibcExport(ComputePsNid(exportName), exportName);
		}
		if (string.Equals(value, "0", StringComparison.Ordinal))
		{
			return true;
		}
		if (string.Equals(value, "1", StringComparison.Ordinal))
		{
			return IsSafeLleLibcExport(exportName);
		}
		return IsSafeLleLibcExport(exportName);
	}

	// Require the core C allocator family in LLE libc so malloc/free/calloc/realloc
	// share SceLibcHeap with LLE C++ operator new/delete. Older PS4 libc.prx modules
	// may omit optional C11/POSIX exports such as aligned_alloc; only route those to
	// LLE when the loaded libc.prx actually exports them.
	private bool CanUseLleLibcAllocatorExport(string exportName)
	{
		if (!HasUsableLleLibcExport("gQX+4GDQjpM", "malloc") ||
			!HasUsableLleLibcExport("tIhsqj0qsFE", "free") ||
			!HasUsableLleLibcExport("2X5agFjKxMc", "calloc") ||
			!HasUsableLleLibcExport("Y7aJ1uydPMo", "realloc"))
		{
			return false;
		}

		return exportName switch
		{
			"memalign" => HasUsableLleLibcExport("Ujf3KzMvRmI", "memalign"),
			"aligned_alloc" => HasUsableLleLibcExport("2Btkg8k24Zg", "aligned_alloc"),
			"posix_memalign" => HasUsableLleLibcExport("cVSk9y8URbc", "posix_memalign"),
			"malloc_usable_size" => HasUsableLleLibcExport(ComputePsNid("malloc_usable_size"), "malloc_usable_size"),
			_ => true,
		};
	}

	private bool HasUsableLleLibcExport(string nid, string exportName)
	{
		if (TryResolveRuntimeSymbolAddress(nid, out var address) && IsDirectImportTargetUsable(address))
		{
			return true;
		}

		foreach (var candidate in EnumerateRuntimeSymbolCandidates(exportName))
		{
			if (TryResolveRuntimeSymbolAddress(candidate, out address) && IsDirectImportTargetUsable(address))
			{
				return true;
			}
		}

		return false;
	}

	private static bool IsLibcAllocatorExport(string exportName)
	{
		return exportName switch
		{
			"malloc" or
			"free" or
			"calloc" or
			"realloc" or
			"memalign" or
			"aligned_alloc" or
			"posix_memalign" or
			"malloc_usable_size" => true,
			_ => false,
		};
	}

	private static bool IsSafeLleLibcExport(string exportName)
	{
		return exportName switch
		{
			"memcpy" or
			"memmove" or
			"memset" or
			"memcmp" => true,
			_ => false,
		};
	}

	internal static bool IsLibcNativeFormattingExport(string exportName)
	{
		return exportName is "sprintf";
	}

	internal static bool IsLibcFileObjectExport(string exportName)
	{
		return exportName switch
		{
			"_Fgpos" or
			"_Flocale" or
			"_Fsetlocale" or
			"_Fspos" or
			"_Lockfilelock" or
			"_Unlockfilelock" or
			"clearerr" or
			"fdopen" or
			"fclose" or
			"feof" or
			"ferror" or
			"fflush" or
			"fgetc" or
			"fgetpos" or
			"fgets" or
			"fgetwc" or
			"fgetws" or
			"fileno" or
			"fopen" or
			"fopen_s" or
			"fprintf" or
			"fprintf_s" or
			"fputc" or
			"fputs" or
			"fputwc" or
			"fputws" or
			"fread" or
			"freopen" or
			"freopen_s" or
			"fscanf" or
			"fscanf_s" or
			"fseek" or
			"fsetpos" or
			"ftell" or
			"fwide" or
			"fwrite" or
			"fwprintf" or
			"fwprintf_s" or
			"fwscanf" or
			"fwscanf_s" or
			"getc" or
			"getw" or
			"getwc" or
			"putc" or
			"putw" or
			"putwc" or
			"rewind" or
			"setbuf" or
			"setvbuf" or
			"ungetc" or
			"ungetwc" or
			"vfprintf" or
			"vfprintf_s" or
			"vfscanf" or
			"vfscanf_s" or
			"vfwprintf" or
			"vfwprintf_s" or
			"vfwscanf" or
			"vfwscanf_s" => true,
			_ => false,
		};
	}

	private static IEnumerable<string> EnumerateRuntimeSymbolCandidates(string exportName)
	{
		if (string.IsNullOrWhiteSpace(exportName))
		{
			yield break;
		}
		yield return exportName;
		if (exportName.StartsWith("_", StringComparison.Ordinal))
		{
			if (exportName.Length > 1)
			{
				yield return exportName[1..];
			}
			yield break;
		}
		yield return "_" + exportName;
	}

	private bool IsDirectImportTargetUsable(ulong address)
	{
		if (address < 65536 || IsUnresolvedSentinel(address) ||
			_cpuContext is null || !TryGetVirtualMemory(_cpuContext, out var virtualMemory))
		{
			return false;
		}

		foreach (var region in virtualMemory.SnapshotRegions())
		{
			if ((region.Protection & ProgramHeaderFlags.Execute) != 0 &&
				ContainsAddress(region.VirtualAddress, region.MemorySize, address))
			{
				return true;
			}
		}

		return false;
	}

	private unsafe void BindTlsBase(CpuContext context)
	{
		nint num = (nint)((context.FsBase != 0L) ? context.FsBase : context.GsBase);
		if (num == 0)
		{
			num = _tlsBaseAddress;
		}
		if (!HasActiveExecutionThread && num != _tlsBaseAddress)
		{
			_tlsBaseAddress = num;
			_ownsTlsBaseAddress = _tlsBaseAddress == _ownedTlsBaseAddress;
		}
		if (num != 0)
		{
			context.FsBase = (ulong)num;
			context.GsBase = (ulong)num;
			SeedTlsLayout(num);
			TlsSetValue(_guestTlsBaseTlsIndex, num);
		}
	}

	private unsafe static void SeedTlsLayout(nint tlsBase)
	{
		ulong num = (ulong)tlsBase;
		*(ulong*)tlsBase = num;
		if (*(ulong*)(tlsBase + 16) == 0)
		{
			*(ulong*)(tlsBase + 16) = num;
		}
		*(long*)(tlsBase + 40) = -4548986510476657986L;
		*(ulong*)(tlsBase + 96) = num;
	}

	private unsafe bool TryPrepareGuestContextTransfer(
		GuestCpuContinuation target,
		out nint frameAddress,
		out nint transferStub,
		out string? error)
	{
		frameAddress = 0;
		transferStub = 0;
		error = null;
		if (ActiveCpuContext is not { } activeContext)
		{
			error = "guest context transfer without an active CPU context";
			return false;
		}
		if (!TryValidateGuestContextTransferTarget(activeContext.Memory, target, out error))
		{
			return false;
		}
		if (!activeContext.TryWriteUInt64(target.Rsp - sizeof(ulong), target.Rip))
		{
			error = $"guest context transfer slot is not writable at 0x{target.Rsp - sizeof(ulong):X16}";
			return false;
		}
		ulong stackBottom = 0;
		ulong stackTop = 0;
		if (SupportsSwappableStackBounds && !TryGetGuestStackBounds(target.Rsp, out stackBottom, out stackTop))
		{
			error = $"guest context transfer target rsp=0x{target.Rsp:X16} has no committed host stack mapping";
			return false;
		}

		transferStub = GetOrCreateGuestContextTransferStub();
		if (transferStub == 0)
		{
			error = "failed to allocate guest context transfer stub";
			return false;
		}

		frameAddress = _guestContextTransferFrames.Value;
		if (frameAddress == 0)
		{
			error = "failed to allocate guest context transfer frame";
			return false;
		}

		var frame = (ulong*)frameAddress;
		frame[0] = target.Rip;
		frame[1] = target.Rsp;
		frame[2] = target.Rax;
		frame[3] = target.Rcx;
		frame[4] = target.Rdx;
		frame[5] = target.Rbx;
		frame[6] = target.Rbp;
		frame[7] = target.Rsi;
		frame[8] = target.Rdi;
		frame[9] = target.R8;
		frame[10] = target.R9;
		frame[11] = target.R10;
		frame[12] = target.R11;
		frame[13] = target.R12;
		frame[14] = target.R13;
		frame[15] = target.R14;
		frame[16] = target.R15;
		frame[17] = target.Mxcsr == 0 ? CpuContext.InitialMxcsr : target.Mxcsr;
		frame[18] = target.FpuControlWord == 0 ? 0x037Fu : target.FpuControlWord;
		frame[19] = target.RestoreFullFpuState ? 1u : 0u;
		// The TEB stores NT_TIB.StackBase (the high address) at +0x08 and
		// NT_TIB.StackLimit (the low address) at +0x10. Keep the frame in that
		// same order so the transfer stub can store the slots straight through.
		frame[20] = stackTop;
		frame[21] = stackBottom;
		return true;
	}

	private static readonly bool _lockFreeTransferRipProbe =
		!string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_TRANSFER_RIP_PROBE_LOCKFREE"), "0", StringComparison.Ordinal);

	internal static bool TryValidateGuestContextTransferTarget(
		ICpuMemory memory,
		in GuestCpuContinuation target,
		out string? error)
	{
		if (target.Rip < 65536 || target.Rsp < sizeof(ulong))
		{
			error = $"invalid guest context transfer target rip=0x{target.Rip:X16} rsp=0x{target.Rsp:X16}";
			return false;
		}

		// A target RIP inside a committed executable page is accepted through the lock-free
		// executable-page cache instead of a 1-byte ICpuMemory.TryRead. Titles whose text
		// segment is execute-only (Demon's Souls: PT_LOAD flags=0x1) otherwise escalate that
		// read to the global address-space write lock plus two mprotect calls on EVERY fiber
		// switch, which also stalls every other thread's guest-memory access (DS: ~2x frame
		// time). SHARPEMU_TRANSFER_RIP_PROBE_LOCKFREE=0 restores the old probe; the DSTRACE
		// in-run A/B (SHARPEMU_DSTRACE_AB_RIPCACHE) alternates it when enabled.
		var lockFreeProbe = DsTraceAb.Enabled ? DsTraceAb.RipCacheActive : _lockFreeTransferRipProbe;
		if (lockFreeProbe && IsExecutableAddress(target.Rip))
		{
			if (DsTrace.Fiber)
			{
				DsFiber.NoteProbePath(3);
			}
			error = null;
			return true;
		}

		Span<byte> ripProbe = stackalloc byte[1];
		if (DsTrace.Fiber)
		{
			DsFiber.BeginRipProbe();
		}
		var ripReadable = memory.TryRead(target.Rip, ripProbe);
		if (DsTrace.Fiber)
		{
			DsFiber.EndRipProbe(ripReadable);
		}
		if (!ripReadable)
		{
			error =
				$"guest context transfer target rip=0x{target.Rip:X16} is not mapped guest memory " +
				$"(rsp=0x{target.Rsp:X16})";
			return false;
		}

		error = null;
		return true;
	}

	private unsafe nint GetOrCreateGuestContextTransferStub()
	{
		if (_translation is not null)
		{
			return (nint)_translation.ContextTransferAddress;
		}

		if (Volatile.Read(ref _guestContextTransferStub) != 0)
		{
			return _guestContextTransferStub;
		}

		lock (_guestContextTransferStubGate)
		{
			if (_guestContextTransferStub != 0)
			{
				return _guestContextTransferStub;
			}

			const uint stubSize = 256;
			var code = (byte*)VirtualAlloc(null, stubSize, 12288u, 64u);
			if (code == null)
			{
				return 0;
			}

			var offset = 0;
			void Emit(byte value) => code[offset++] = value;
			void EmitLoadFromR11(int register, byte displacement)
			{
				Emit((byte)(0x49 | (register >= 8 ? 0x04 : 0x00)));
				Emit(0x8B);
				Emit((byte)(0x40 | ((register & 7) << 3) | 0x03));
				Emit(displacement);
			}
			void EmitLoadFromR11Disp32(int register, int displacement)
			{
				Emit((byte)(0x49 | (register >= 8 ? 0x04 : 0x00)));
				Emit(0x8B);
				Emit((byte)(0x80 | ((register & 7) << 3) | 0x03));
				*(int*)(code + offset) = displacement;
				offset += sizeof(int);
			}

			Emit(0x49); Emit(0x89); Emit(0xC3); // mov r11, rax
			EmitFiberStackBounds(code, ref offset);
			// A new >=3.50 fiber receives the SDK-defined MXCSR verbatim. A
			// resumed fiber follows _sceFiberLongJmp: preserve status bits 0-5
			// while restoring the saved control bits.
			Emit(0x49); Emit(0x83); Emit(0xBB);                         // cmp qword [r11+152],0
			*(int*)(code + offset) = 152; offset += sizeof(int); Emit(0x00);
			Emit(0x0F); Emit(0x84);                                     // je merge_status
			var mergeBranch = offset; offset += sizeof(int);
			Emit(0x41); Emit(0x0F); Emit(0xAE); Emit(0x93);             // ldmxcsr [r11+136]
			*(int*)(code + offset) = 136; offset += sizeof(int);
			Emit(0xE9);                                                  // jmp mxcsr_done
			var doneBranch = offset; offset += sizeof(int);
			var mergeLabel = offset;
			Emit(0x48); Emit(0x83); Emit(0xEC); Emit(0x08);             // sub rsp,8
			Emit(0x0F); Emit(0xAE); Emit(0x1C); Emit(0x24);             // stmxcsr [rsp]
			Emit(0x41); Emit(0x8B); Emit(0x83);                         // mov eax,[r11+136]
			*(int*)(code + offset) = 136; offset += sizeof(int);
			Emit(0x25); *(uint*)(code + offset) = 0xFFFFFFC0u; offset += sizeof(uint); // and eax,~0x3f
			Emit(0x8B); Emit(0x0C); Emit(0x24);                         // mov ecx,[rsp]
			Emit(0x83); Emit(0xE1); Emit(0x3F);                         // and ecx,0x3f
			Emit(0x09); Emit(0xC8);                                     // or eax,ecx
			Emit(0x89); Emit(0x04); Emit(0x24);                         // mov [rsp],eax
			Emit(0x0F); Emit(0xAE); Emit(0x14); Emit(0x24);             // ldmxcsr [rsp]
			Emit(0x48); Emit(0x83); Emit(0xC4); Emit(0x08);             // add rsp,8
			var mxcsrDoneLabel = offset;
			*(int*)(code + mergeBranch) = mergeLabel - (mergeBranch + sizeof(int));
			*(int*)(code + doneBranch) = mxcsrDoneLabel - (doneBranch + sizeof(int));
			Emit(0x41); Emit(0xD9); Emit(0xAB);                         // fldcw [r11+144]
			*(int*)(code + offset) = 144; offset += sizeof(int);

			EmitLoadFromR11(4, 8);              // resume rsp
			Emit(0x48); Emit(0x83); Emit(0xEC); Emit(0x08); // point at transfer return slot
			EmitLoadFromR11(1, 24);             // rcx
			EmitLoadFromR11(2, 32);             // rdx
			EmitLoadFromR11(3, 40);             // rbx
			EmitLoadFromR11(5, 48);             // rbp
			EmitLoadFromR11(6, 56);             // rsi
			EmitLoadFromR11(7, 64);             // rdi
			EmitLoadFromR11(8, 72);             // r8
			EmitLoadFromR11(9, 80);             // r9
			EmitLoadFromR11(10, 88);            // r10
			EmitLoadFromR11(12, 104);           // r12
			EmitLoadFromR11(13, 112);           // r13
			EmitLoadFromR11(14, 120);           // r14
			EmitLoadFromR11Disp32(15, 128);     // r15
			EmitLoadFromR11(0, 16);             // rax
			EmitLoadFromR11(11, 96);            // r11 (last: frame pointer)
			Emit(0xC3);                         // ret through [resume_rsp-8]
			Debug.Assert(offset <= stubSize, "Guest context transfer stub exceeded its allocation.");

			uint oldProtect = 0;
			if (!VirtualProtect(code, stubSize, 32u, &oldProtect))
			{
				VirtualFree(code, 0u, 32768u);
				return 0;
			}

			FlushInstructionCache(GetCurrentProcess(), code, stubSize);
			Volatile.Write(ref _guestContextTransferStub, (nint)code);
			return (nint)code;
		}
	}

	// A trampoline only encodes its import index, so a runtime module load that sets up every
	// module's stubs again reuses them: the stubs then keep their bytes and are not rewritten
	// under guest threads that may be executing them.
	private readonly Dictionary<int, nint> _importHandlerTrampolineByIndex = new();

	private unsafe nint CreateImportHandlerTrampoline(int importIndex)
	{
		lock (ImportStubPatchGate)
		{
			if (_importHandlerTrampolineByIndex.TryGetValue(importIndex, out var existing))
			{
				return existing;
			}

			var created = CreateImportHandlerTrampolineCore(importIndex);
			if (created != 0)
			{
				_importHandlerTrampolineByIndex[importIndex] = created;
			}

			return created;
		}
	}

	private unsafe nint CreateImportHandlerTrampolineCore(int importIndex)
	{
		if (_translation is not null)
		{
			return (nint)_translation.ImportAddress(importIndex);
		}

		const uint stubSize = 1024u;
		void* ptr = VirtualAlloc(null, stubSize, 12288u, 64u);
		if (ptr == null)
		{
			return 0;
		}
		_importHandlerTrampolines.Add((nint)ptr);
		try
		{
			byte* ptr2 = (byte*)ptr;
			int num = 0;
			ptr2[num++] = 65;
			ptr2[num++] = 87;
			ptr2[num++] = 65;
			ptr2[num++] = 86;
			ptr2[num++] = 65;
			ptr2[num++] = 85;
			ptr2[num++] = 65;
			ptr2[num++] = 84;
			ptr2[num++] = 85;
			ptr2[num++] = 83;
			ptr2[num++] = 65;
			ptr2[num++] = 81;
			ptr2[num++] = 65;
			ptr2[num++] = 80;
			ptr2[num++] = 81;
			ptr2[num++] = 82;
			ptr2[num++] = 86;
			ptr2[num++] = 87;
			// Preserve incoming guest RAX/AL and XMM0-XMM7 below the existing
			// GPR argument pack.  The original pack still begins with RDI and its
			// return address remains at +0x60.
			ptr2[num++] = 0x48;
			ptr2[num++] = 0x81;
			ptr2[num++] = 0xEC;
			*(uint*)(ptr2 + num) = 0xB0;
			num += 4;
			ptr2[num++] = 0x48;
			ptr2[num++] = 0x89;
			ptr2[num++] = 0x04;
			ptr2[num++] = 0x24;
			// Preserve the remaining volatile guest machine context before any
			// host call is made.  libSceFiber's setjmp/longjmp contract includes
			// R10/R11 and the x87/MXCSR control state.
			ptr2[num++] = 0x4C; ptr2[num++] = 0x89; ptr2[num++] = 0x54; ptr2[num++] = 0x24; ptr2[num++] = 0x08; // mov [rsp+8],r10
			ptr2[num++] = 0x4C; ptr2[num++] = 0x89; ptr2[num++] = 0x5C; ptr2[num++] = 0x24; ptr2[num++] = 0x10; // mov [rsp+16],r11
			ptr2[num++] = 0x0F; ptr2[num++] = 0xAE; ptr2[num++] = 0x5C; ptr2[num++] = 0x24; ptr2[num++] = 0x18; // stmxcsr [rsp+24]
			ptr2[num++] = 0xD9; ptr2[num++] = 0x7C; ptr2[num++] = 0x24; ptr2[num++] = 0x1C; // fnstcw [rsp+28]
			for (var xmm = 0; xmm < 8; xmm++)
			{
				ptr2[num++] = 0xF3;
				ptr2[num++] = 0x0F;
				ptr2[num++] = 0x7F;
				ptr2[num++] = (byte)(0x84 | (xmm << 3));
				ptr2[num++] = 0x24;
				*(uint*)(ptr2 + num) = (uint)(0x30 + (xmm * 0x10));
				num += 4;
			}
			ptr2[num++] = 0x4C;
			ptr2[num++] = 0x8D;
			ptr2[num++] = 0xA4;
			ptr2[num++] = 0x24;
			*(uint*)(ptr2 + num) = 0xB0;
			num += 4;
			ptr2[num++] = 72;
			ptr2[num++] = 131;
			ptr2[num++] = 236;
			ptr2[num++] = 40;
			ptr2[num++] = 185;
			*(uint*)(ptr2 + num) = _hostRspSlotTlsIndex;
			num += 4;
			ptr2[num++] = 72;
			ptr2[num++] = 184;
			*(long*)(ptr2 + num) = _tlsGetValueAddress;
			num += 8;
			ptr2[num++] = byte.MaxValue;
			ptr2[num++] = 208;
			ptr2[num++] = 72;
			ptr2[num++] = 131;
			ptr2[num++] = 196;
			ptr2[num++] = 40;
			ptr2[num++] = 0x4C;
			ptr2[num++] = 0x8D;
			ptr2[num++] = 0xA4;
			ptr2[num++] = 0x24;
			*(uint*)(ptr2 + num) = 0xB0;
			num += 4;
			ptr2[num++] = 73;
			ptr2[num++] = 137;
			ptr2[num++] = 195;
			ptr2[num++] = 73;
			ptr2[num++] = 139;
			ptr2[num++] = 35;
			EmitSavedStackBounds(ptr2, ref num, restore: false);
			ptr2[num++] = 0x4D; ptr2[num++] = 0x89; ptr2[num++] = 0xDA; // mov r10,r11
			EmitHostStackBounds(ptr2, ref num, save: false);
			ptr2[num++] = 72;
			ptr2[num++] = 131;
			ptr2[num++] = 236;
			ptr2[num++] = 56;
			ptr2[num++] = 0x4C; ptr2[num++] = 0x89; ptr2[num++] = 0x64; ptr2[num++] = 0x24; ptr2[num++] = 0x28; // mov [rsp+0x28],r12
			ptr2[num++] = 0x4C; ptr2[num++] = 0x89; ptr2[num++] = 0x54; ptr2[num++] = 0x24; ptr2[num++] = 0x30; // mov [rsp+0x30],r10
			ptr2[num++] = 72;
			ptr2[num++] = 185;
			*(long*)(ptr2 + num) = _selfHandlePtr;
			num += 8;
			ptr2[num++] = 186;
			*(int*)(ptr2 + num) = importIndex;
			num += 4;
			ptr2[num++] = 77;
			ptr2[num++] = 137;
			ptr2[num++] = 224;
			ptr2[num++] = 72;
			ptr2[num++] = 184;
			*(long*)(ptr2 + num) = ImportGatewayPtr;
			num += 8;
            // The gateway selects a host-stack transfer without reading the old guest pack.
            ptr2[num++] = 0x4C; ptr2[num++] = 0x8D; ptr2[num++] = 0x4C; ptr2[num++] = 0x24; ptr2[num++] = 0x20;
			ptr2[num++] = byte.MaxValue;
			ptr2[num++] = 208;
			ptr2[num++] = 0x4C; ptr2[num++] = 0x8B; ptr2[num++] = 0x64; ptr2[num++] = 0x24; ptr2[num++] = 0x28; // mov r12,[rsp+0x28]
			// Host calls can grow the stack. Keep the new limit before switching back.
			ptr2[num++] = 0x4C; ptr2[num++] = 0x8B; ptr2[num++] = 0x54; ptr2[num++] = 0x24; ptr2[num++] = 0x30; // mov r10,[rsp+0x30]
			EmitHostStackBounds(ptr2, ref num, save: true);
            ptr2[num++] = 0x4C; ptr2[num++] = 0x8B; ptr2[num++] = 0x5C; ptr2[num++] = 0x24; ptr2[num++] = 0x20;
            ptr2[num++] = 0x4D; ptr2[num++] = 0x85; ptr2[num++] = 0xDB;
            ptr2[num++] = 0x74; ptr2[num++] = 0x07;
            ptr2[num++] = 0x48; ptr2[num++] = 0x83; ptr2[num++] = 0xC4; ptr2[num++] = 0x38;
            ptr2[num++] = 0x41; ptr2[num++] = 0xFF; ptr2[num++] = 0xE3;
			ptr2[num++] = 72;
			ptr2[num++] = 131;
			ptr2[num++] = 196;
			ptr2[num++] = 56;
			// Materialize SysV vector return registers written by the managed HLE
			// gateway before restoring the guest stack.
			for (var xmm = 0; xmm < 2; xmm++)
			{
				ptr2[num++] = 0xF3;
				ptr2[num++] = 0x41;
				ptr2[num++] = 0x0F;
				ptr2[num++] = 0x6F;
				ptr2[num++] = (byte)(0x84 | (xmm << 3));
				ptr2[num++] = 0x24;
				*(int*)(ptr2 + num) = -0x80 + (xmm * 0x10);
				num += 4;
			}
			EmitSavedStackBounds(ptr2, ref num, restore: true);
			ptr2[num++] = 76;
			ptr2[num++] = 137;
			ptr2[num++] = 228;
			ptr2[num++] = 95;
			ptr2[num++] = 94;
			ptr2[num++] = 90;
			ptr2[num++] = 89;
			ptr2[num++] = 65;
			ptr2[num++] = 88;
			ptr2[num++] = 65;
			ptr2[num++] = 89;
			ptr2[num++] = 91;
			ptr2[num++] = 93;
			ptr2[num++] = 65;
			ptr2[num++] = 92;
			ptr2[num++] = 65;
			ptr2[num++] = 93;
			ptr2[num++] = 65;
			ptr2[num++] = 94;
			ptr2[num++] = 65;
			ptr2[num++] = 95;
			ptr2[num++] = 195;
			Debug.Assert(num <= stubSize, "Import handler trampoline exceeded its allocation.");
			uint num2 = default(uint);
			VirtualProtect(ptr, stubSize, 32u, &num2);
			FlushInstructionCache(GetCurrentProcess(), ptr, stubSize);
			return (nint)ptr;
		}
		catch
		{
			return 0;
		}
	}

	// Patches unprotect and re-protect whole pages: two threads patching code that shares a page
	// (runtime module loads, lazy TLS site patches on guest threads) would restore the other's page
	// to read-execute while it is still writing, so every patch runs under one gate. Those who only
	// open a code page to read it do not know this gate: HostMemory.WriteCode keeps them out.
	private static readonly object ImportStubPatchGate = new();

	private unsafe bool PatchImportStub(nint address, nint trampoline)
	{
		lock (ImportStubPatchGate)
		{
			return PatchImportStubLocked(address, trampoline);
		}
	}

	private unsafe bool PatchImportStubLocked(nint address, nint trampoline)
	{
		// Every runtime module load sets up the stubs of all loaded modules again; a stub that
		// already jumps to this trampoline needs no unprotect/write/restore cycle.
		Span<byte> patch = stackalloc byte[16];
		patch[0] = 0x48;
		patch[1] = 0xB8;
		System.Buffers.Binary.BinaryPrimitives.WriteInt64LittleEndian(patch[2..], trampoline);
		patch[10] = 0xFF;
		patch[11] = 0xE0;
		patch[12..].Fill(0x90);
		if (new ReadOnlySpan<byte>((void*)address, 16).SequenceEqual(patch))
		{
			return true;
		}

		if (!HostMemory.WriteCode((void*)address, patch))
		{
			Console.Error.WriteLine($"[LOADER][ERROR] The import stub at 0x{address:X16} cannot be written.");
			return false;
		}

		return true;
	}

	private unsafe void ClearImportHandlerTrampolines()
	{
		foreach (nint importHandlerTrampoline in _importHandlerTrampolines)
		{
			if (importHandlerTrampoline != 0)
			{
				VirtualFree((void*)importHandlerTrampoline, 0u, 32768u);
			}
		}
		_importHandlerTrampolines.Clear();
		_importHandlerTrampolineByIndex.Clear();
		_copyReleaseReturns.Clear();
	}

	// TLS stub regions. A patched TLS access is a rel32 call, so its handler, the per-register
	// load helpers and the store and canary stubs must sit within 2 GB of the code that calls
	// them. One region near the entry point serves an image whose modules sit next to it; a
	// module the loader had to place far away (Wukong's libc.prx 3.7 GB above the eboot when the
	// host had already taken the space after it) gets a region of its own, chosen per executable
	// range before that range is patched.
	private sealed class TlsStubRegion(nint baseAddress)
	{
		public nint Base { get; } = baseAddress;
		public int Offset;
		public readonly nint[] RegisterHelpers = new nint[16];
	}

	private readonly List<TlsStubRegion> _tlsStubRegions = new();
	private TlsStubRegion? _activeTlsStubRegion;

	private unsafe void CreateTlsHandler()
	{
		_tlsStubRegions.Clear();
		_activeTlsStubRegion = null;
		ActivateTlsStubRegion(CreateTlsStubRegion(_entryPoint));
	}

	private void ActivateTlsStubRegion(TlsStubRegion region)
	{
		if (_activeTlsStubRegion is { } current)
		{
			current.Offset = _tlsPatchStubOffset;
		}

		_activeTlsStubRegion = region;
		_tlsHandlerAddress = region.Base;
		_tlsPatchStubOffset = region.Offset;
		_tlsRegisterLoadHelpers = region.RegisterHelpers;
	}

	private static bool WithinTlsReach(nint stubBase, ulong address)
	{
		var stub = (ulong)stubBase;
		return (stub > address ? stub - address : address - stub) <= NearEntryReach;
	}

	/// <summary>Makes a region that every rel32 call from [start, end) can reach the active one,
	/// creating one near the range when none does.</summary>
	private void SelectTlsStubRegion(ulong start, ulong end)
	{
		if (_activeTlsStubRegion is null || end <= start)
		{
			return;
		}

		foreach (var region in _tlsStubRegions)
		{
			if (WithinTlsReach(region.Base, start) && WithinTlsReach(region.Base, end - 1))
			{
				ActivateTlsStubRegion(region);
				return;
			}
		}

		ActivateTlsStubRegion(CreateTlsStubRegion(start + ((end - start) / 2)));
	}

	private unsafe TlsStubRegion CreateTlsStubRegion(ulong near)
	{
		var regionBase = (nint)TryAllocateNear(near, TlsHandlerRegionSize);
		if (regionBase == 0)
		{
			regionBase = (nint)VirtualAlloc(null, TlsHandlerRegionSize, 12288u, 64u);
		}
		if (regionBase == 0)
		{
			throw new OutOfMemoryException("Failed to allocate TLS handler");
		}
		// The handler runs in place of a patched guest `mov reg, fs:[0]`,
		// which preserves every register and the flags. TlsGetValue (and the
		// Win64 ABI in general) clobbers rcx/rdx/r8-r11 and the arithmetic
		// flags, so save them all: guest code legitimately keeps live values
		// and comparison results across TLS reads, and losing them corrupted
		// deterministic computations (e.g. procedural texture generation).
		byte* tlsHandlerAddress = (byte*)regionBase;
		int num = 0;
		tlsHandlerAddress[num++] = 0x9C;                    // pushfq
		tlsHandlerAddress[num++] = 0x51;                    // push rcx
		tlsHandlerAddress[num++] = 0x52;                    // push rdx
		tlsHandlerAddress[num++] = 0x41;                    // push r8
		tlsHandlerAddress[num++] = 0x50;
		tlsHandlerAddress[num++] = 0x41;                    // push r9
		tlsHandlerAddress[num++] = 0x51;
		tlsHandlerAddress[num++] = 0x41;                    // push r10
		tlsHandlerAddress[num++] = 0x52;
		tlsHandlerAddress[num++] = 0x41;                    // push r11
		tlsHandlerAddress[num++] = 0x53;
		tlsHandlerAddress[num++] = 0x48;                    // sub rsp, 0x20
		tlsHandlerAddress[num++] = 0x83;
		tlsHandlerAddress[num++] = 0xEC;
		tlsHandlerAddress[num++] = 0x20;
		tlsHandlerAddress[num++] = 0xB9;                    // mov ecx, index
		*(uint*)(tlsHandlerAddress + num) = _guestTlsBaseTlsIndex;
		num += 4;
		tlsHandlerAddress[num++] = 0x48;                    // mov rax, TlsGetValue
		tlsHandlerAddress[num++] = 0xB8;
		*(long*)(tlsHandlerAddress + num) = _tlsGetValueAddress;
		num += 8;
		tlsHandlerAddress[num++] = 0xFF;                    // call rax
		tlsHandlerAddress[num++] = 0xD0;
		tlsHandlerAddress[num++] = 0x48;                    // add rsp, 0x20
		tlsHandlerAddress[num++] = 0x83;
		tlsHandlerAddress[num++] = 0xC4;
		tlsHandlerAddress[num++] = 0x20;
		tlsHandlerAddress[num++] = 0x41;                    // pop r11
		tlsHandlerAddress[num++] = 0x5B;
		tlsHandlerAddress[num++] = 0x41;                    // pop r10
		tlsHandlerAddress[num++] = 0x5A;
		tlsHandlerAddress[num++] = 0x41;                    // pop r9
		tlsHandlerAddress[num++] = 0x59;
		tlsHandlerAddress[num++] = 0x41;                    // pop r8
		tlsHandlerAddress[num++] = 0x58;
		tlsHandlerAddress[num++] = 0x5A;                    // pop rdx
		tlsHandlerAddress[num++] = 0x59;                    // pop rcx
		tlsHandlerAddress[num++] = 0x9D;                    // popfq
		tlsHandlerAddress[num++] = 0xC3;                    // ret
		var region = new TlsStubRegion(regionBase) { Offset = (num + 15) & ~15 };
		uint num2 = default(uint);
		VirtualProtect((void*)regionBase, TlsHandlerRegionSize, 32u, &num2);
		FlushInstructionCache(GetCurrentProcess(), (void*)regionBase, TlsHandlerRegionSize);
		Console.Error.WriteLine($"[LOADER][INFO] TLS handler at 0x{regionBase:X16} (for code near 0x{near:X16})");
		_tlsStubRegions.Add(region);
		return region;
	}

	private unsafe static nint CreateUnresolvedReturnStub()
	{
		void* ptr = VirtualAlloc(null, 4096u, 12288u, 64u);
		if (ptr == null)
		{
			return 0;
		}
		byte* ptr2 = (byte*)ptr;
		*ptr2 = 49;
		ptr2[1] = 192;
		ptr2[2] = 195;
		for (int i = 3; i < 16; i++)
		{
			ptr2[i] = 144;
		}
		uint num = default(uint);
		VirtualProtect(ptr, 4096u, 32u, &num);
		FlushInstructionCache(GetCurrentProcess(), ptr, 16u);
		return (nint)ptr;
	}

	private unsafe nint CreateGuestReturnStub()
	{
		const uint stubSize = 256u;
		void* ptr = VirtualAlloc(null, stubSize, 12288u, 4u);
		if (ptr == null)
		{
			return 0;
		}

		byte* code = (byte*)ptr;
		int offset = 0;
		EmitByte(code, ref offset, 0x48); EmitByte(code, ref offset, 0x89); EmitByte(code, ref offset, 0xC3); // mov rbx,rax
		EmitByte(code, ref offset, 0x48); // sub rsp, 0x20
		EmitByte(code, ref offset, 0x83);
		EmitByte(code, ref offset, 0xEC);
		EmitByte(code, ref offset, 0x20);
		EmitByte(code, ref offset, 0xB9); // mov ecx, tlsIndex
		EmitUInt32(code, ref offset, _hostRspSlotTlsIndex);
		EmitByte(code, ref offset, 0x48); // mov rax, TlsGetValue
		EmitByte(code, ref offset, 0xB8);
		*(long*)(code + offset) = _tlsGetValueAddress;
		offset += sizeof(ulong);
		EmitByte(code, ref offset, 0xFF); // call rax
		EmitByte(code, ref offset, 0xD0);
		EmitByte(code, ref offset, 0x48); // add rsp, 0x20
		EmitByte(code, ref offset, 0x83);
		EmitByte(code, ref offset, 0xC4);
		EmitByte(code, ref offset, 0x20);
		EmitByte(code, ref offset, 0x48); // mov rsp, [rax]
		EmitByte(code, ref offset, 0x8B);
		EmitByte(code, ref offset, 0x20);
		EmitByte(code, ref offset, 0x49); EmitByte(code, ref offset, 0x89); EmitByte(code, ref offset, 0xC2); // mov r10,rax
		EmitHostStackBounds(code, ref offset, save: false);
		EmitHostFloatingPointControlRestore(code, ref offset);
		EmitHostNonvolatileXmmRestore(code, ref offset);
		EmitByte(code, ref offset, 0x41); EmitByte(code, ref offset, 0x5F);
		EmitByte(code, ref offset, 0x41); EmitByte(code, ref offset, 0x5E);
		EmitByte(code, ref offset, 0x41); EmitByte(code, ref offset, 0x5D);
		EmitByte(code, ref offset, 0x41); EmitByte(code, ref offset, 0x5C);
		EmitByte(code, ref offset, 0x5E);
		EmitByte(code, ref offset, 0x5F);
		EmitByte(code, ref offset, 0x5D);
		EmitByte(code, ref offset, 0x48); EmitByte(code, ref offset, 0x89); EmitByte(code, ref offset, 0xD8); // mov rax,rbx
		EmitByte(code, ref offset, 0x5B);
		EmitByte(code, ref offset, 0xC3);

		uint oldProtect = default;
		if (!VirtualProtect(ptr, stubSize, 32u, &oldProtect))
		{
			VirtualFree(ptr, 0u, 32768u);
			return 0;
		}
		FlushInstructionCache(GetCurrentProcess(), ptr, (nuint)offset);
		return (nint)ptr;
	}

	/// <summary>
	/// After a TBB execute-fault, VEH redirects here on a host stack.
	/// SetEvent(done) then park forever — ExitThread from VEH CONTINUE_EXECUTION
	/// was taking down the whole process (recover logged, no respawning). The
	/// renter TerminateThread's the parked worker and respawns a clean loop.
	/// </summary>
	private unsafe nint CreateWorkerAbortStub()
	{
		if ((ExecutionPlatform.Capabilities & DirectExecutionCapabilities.NativeGuestWorkers) == 0 ||
			_workerDoneEventTlsIndex == uint.MaxValue ||
			_tlsGetValueAddress == 0 ||
			_setEventAddress == 0)
		{
			return 0;
		}

		nint getStdHandle = ExecutionPlatform.GetRuntimeRoutine(HostRuntimeFunction.GetStandardErrorHandle);
        nint writeFile = ExecutionPlatform.GetRuntimeRoutine(HostRuntimeFunction.WriteFile);
        nint flushFileBuffers = ExecutionPlatform.GetRuntimeRoutine(HostRuntimeFunction.FlushFileBuffers);

		const uint stubSize = 256u;
		void* ptr = VirtualAlloc(null, stubSize, 12288u, 4u);
		if (ptr == null)
		{
			return 0;
		}

		byte* code = (byte*)ptr;
		int offset = 0;
		EmitByte(code, ref offset, 0x48); EmitByte(code, ref offset, 0x83);
		EmitByte(code, ref offset, 0xEC); EmitByte(code, ref offset, 0x28); // sub rsp, 0x28
		EmitByte(code, ref offset, 0xB9);
		EmitUInt32(code, ref offset, _workerDoneEventTlsIndex); // mov ecx, tls
		EmitByte(code, ref offset, 0x48); EmitByte(code, ref offset, 0xB8);
		*(nint*)(code + offset) = _tlsGetValueAddress;
		offset += sizeof(nint);
		EmitByte(code, ref offset, 0xFF); EmitByte(code, ref offset, 0xD0); // call TlsGetValue
		EmitByte(code, ref offset, 0x48); EmitByte(code, ref offset, 0x85);
		EmitByte(code, ref offset, 0xC0); // test rax, rax
		EmitByte(code, ref offset, 0x74); EmitByte(code, ref offset, 0x0F); // jz skip SetEvent (15 bytes)
		EmitByte(code, ref offset, 0x48); EmitByte(code, ref offset, 0x89);
		EmitByte(code, ref offset, 0xC1); // mov rcx, rax
		EmitByte(code, ref offset, 0x48); EmitByte(code, ref offset, 0xB8);
		*(nint*)(code + offset) = _setEventAddress;
		offset += sizeof(nint);
		EmitByte(code, ref offset, 0xFF); EmitByte(code, ref offset, 0xD0); // call SetEvent

		// Breadcrumb on host stack (survives silent teardown better than managed log).
		int msgAbsSlot = -1;
		if (getStdHandle != 0 && writeFile != 0)
		{
			ReadOnlySpan<byte> msg = "[LOADER][WARN] tbb_abort_stub SetEvent+park\n"u8;
			EmitByte(code, ref offset, 0x48); EmitByte(code, ref offset, 0x83);
			EmitByte(code, ref offset, 0xEC); EmitByte(code, ref offset, 0x20); // extra shadow for WriteFile args
			EmitByte(code, ref offset, 0xB9); EmitUInt32(code, ref offset, unchecked((uint)-12));
			EmitByte(code, ref offset, 0x48); EmitByte(code, ref offset, 0xB8);
			*(nint*)(code + offset) = getStdHandle;
			offset += sizeof(nint);
			EmitByte(code, ref offset, 0xFF); EmitByte(code, ref offset, 0xD0);
			EmitByte(code, ref offset, 0x48); EmitByte(code, ref offset, 0x89);
			EmitByte(code, ref offset, 0xC1); // mov rcx, handle
			EmitByte(code, ref offset, 0x48); EmitByte(code, ref offset, 0x89);
			EmitByte(code, ref offset, 0xC3); // mov rbx, handle (nonvolatile for flush)
			EmitByte(code, ref offset, 0x48); EmitByte(code, ref offset, 0xB8);
			msgAbsSlot = offset;
			*(nint*)(code + offset) = 0;
			offset += sizeof(nint);
			EmitByte(code, ref offset, 0x48); EmitByte(code, ref offset, 0x89);
			EmitByte(code, ref offset, 0xC2); // mov rdx, msg
			EmitByte(code, ref offset, 0x41); EmitByte(code, ref offset, 0xB8);
			EmitUInt32(code, ref offset, (uint)msg.Length);
			EmitByte(code, ref offset, 0x4C); EmitByte(code, ref offset, 0x8D);
			EmitByte(code, ref offset, 0x4C); EmitByte(code, ref offset, 0x24);
			EmitByte(code, ref offset, 0x20); // lea r9, [rsp+0x20]
			EmitByte(code, ref offset, 0x48); EmitByte(code, ref offset, 0xC7);
			EmitByte(code, ref offset, 0x44); EmitByte(code, ref offset, 0x24);
			EmitByte(code, ref offset, 0x20); EmitUInt32(code, ref offset, 0);
			EmitByte(code, ref offset, 0x48); EmitByte(code, ref offset, 0xC7);
			EmitByte(code, ref offset, 0x44); EmitByte(code, ref offset, 0x24);
			EmitByte(code, ref offset, 0x28); EmitUInt32(code, ref offset, 0);
			EmitByte(code, ref offset, 0x48); EmitByte(code, ref offset, 0xB8);
			*(nint*)(code + offset) = writeFile;
			offset += sizeof(nint);
			EmitByte(code, ref offset, 0xFF); EmitByte(code, ref offset, 0xD0);
			if (flushFileBuffers != 0)
			{
				EmitByte(code, ref offset, 0x48); EmitByte(code, ref offset, 0x89);
				EmitByte(code, ref offset, 0xD9); // mov rcx, rbx
				EmitByte(code, ref offset, 0x48); EmitByte(code, ref offset, 0xB8);
				*(nint*)(code + offset) = flushFileBuffers;
				offset += sizeof(nint);
				EmitByte(code, ref offset, 0xFF); EmitByte(code, ref offset, 0xD0);
			}
			EmitByte(code, ref offset, 0x48); EmitByte(code, ref offset, 0x83);
			EmitByte(code, ref offset, 0xC4); EmitByte(code, ref offset, 0x20);
		}

		// Park: do not ExitThread (process-wide silent die after VEH redirect).
		int parkOffset = offset;
		EmitByte(code, ref offset, 0xF3); EmitByte(code, ref offset, 0x90); // pause
		EmitByte(code, ref offset, 0xEB);
		EmitByte(code, ref offset, unchecked((byte)(parkOffset - (offset + 1)))); // jmp park

		if (msgAbsSlot >= 0)
		{
			ReadOnlySpan<byte> msgEmbed = "[LOADER][WARN] tbb_abort_stub SetEvent+park\n"u8;
			*(nint*)(code + msgAbsSlot) = (nint)ptr + offset;
			for (int i = 0; i < msgEmbed.Length; i++)
			{
				EmitByte(code, ref offset, msgEmbed[i]);
			}
		}

		if (offset > (int)stubSize)
		{
			Console.Error.WriteLine(
				$"[LOADER][ERROR] Worker abort stub overflow: used={offset} cap={stubSize}");
			VirtualFree(ptr, 0u, 32768u);
			return 0;
		}

		uint oldProtect = default;
		if (!VirtualProtect(ptr, stubSize, 32u, &oldProtect))
		{
			VirtualFree(ptr, 0u, 32768u);
			return 0;
		}
		FlushInstructionCache(GetCurrentProcess(), ptr, (nuint)offset);
		return (nint)ptr;
	}

	// The farthest a near-entry block may sit from the entry point: the probes' own range,
	// leaving rel32 calls from the rest of the image a quarter gigabyte of margin.
	private const ulong NearEntryReach = 1879048192UL;

	private unsafe void* TryAllocateNearEntry(nuint size) => TryAllocateNear(_entryPoint, size);

	internal unsafe static void* TryAllocateNear(ulong near, nuint size)
	{
		ulong baseAddress = near & 0xFFFFFFFFFFFF0000uL;
		for (long num = 0L; num <= (long)NearEntryReach; num += 16777216)
		{
			if (TryAllocAt(baseAddress, num, size, out var memory))
			{
				return memory;
			}
			if (num != 0L && TryAllocAt(baseAddress, -num, size, out memory))
			{
				return memory;
			}
		}
		return null;
	}

	private unsafe static bool TryAllocAt(ulong baseAddress, long signedDelta, nuint size, out void* memory)
	{
		memory = null;
		ulong num;
		if (signedDelta >= 0)
		{
			if (baseAddress > (ulong)(-1 - signedDelta))
			{
				return false;
			}
			num = baseAddress + (ulong)signedDelta;
		}
		else
		{
			ulong num2 = (ulong)(-signedDelta);
			if (baseAddress < num2)
			{
				return false;
			}
			num = baseAddress - num2;
		}
		void* ptr = VirtualAlloc((void*)num, size, 12288u, 64u);
		if (ptr == null)
		{
			return false;
		}
		// The address is only a hint to the host: on macOS a taken range comes back mapped at
		// the next free hole, which can be anywhere. Accepting any result ended the near search
		// at its first probe and once put Wukong's TLS handler 3.7 GB from the code whose rel32
		// calls must reach it, so no TLS load was patched and the first one faulted. A relocated
		// block still serves when it stays within reach of the base; otherwise keep probing.
		var distance = (ulong)ptr > baseAddress ? (ulong)ptr - baseAddress : baseAddress - (ulong)ptr;
		if (distance > NearEntryReach)
		{
			VirtualFree(ptr, 0u, 32768u);
			return false;
		}
		memory = ptr;
		return true;
	}

	// Upstream finds the near-entry block from VirtualQuery's free ranges. The macOS host reports
	// untracked host memory (runtime heaps, libraries) as free, and a taken hint is relocated far
	// away, so the fork keeps the probe above with its reach check; the candidate order is kept
	// for a host whose free-range query is exact.
	private const ulong AllocationGranularity = 0x10000uL;

	// Returns 64 KiB-aligned addresses where `size` bytes fit inside a free region and inside
	// [lowLimit, highLimit), nearest to entryBase first.
	internal static List<ulong> OrderNearEntryCandidates(
		IReadOnlyList<(ulong Start, ulong End)> freeRegions,
		ulong entryBase,
		ulong size,
		ulong lowLimit,
		ulong highLimit)
	{
		var candidates = new List<(ulong Distance, ulong Address)>();
		foreach (var (regionStart, regionEnd) in freeRegions)
		{
			ulong start = (Math.Max(regionStart, lowLimit) + AllocationGranularity - 1) & ~(AllocationGranularity - 1);
			ulong end = Math.Min(regionEnd, highLimit);
			if (end <= start || end - start < size)
			{
				continue;
			}

			// Candidate above the entry: the lowest aligned address at or after it.
			ulong above = (Math.Max(start, entryBase) + AllocationGranularity - 1) & ~(AllocationGranularity - 1);
			if (above <= end && end - above >= size)
			{
				candidates.Add((above - entryBase, above));
			}

			// Candidate below the entry: the highest aligned address whose block ends at or before it.
			ulong belowEnd = Math.Min(end, entryBase);
			if (belowEnd >= start && belowEnd - start >= size)
			{
				ulong below = (belowEnd - size) & ~(AllocationGranularity - 1);
				if (below >= start)
				{
					candidates.Add((entryBase - below, below));
				}
			}
		}

		candidates.Sort(static (left, right) => left.Distance.CompareTo(right.Distance));
		var result = new List<ulong>(candidates.Count);
		foreach (var candidate in candidates)
		{
			result.Add(candidate.Address);
		}
		return result;
	}
	internal readonly record struct TlsPatchScanRange(ulong Start, ulong End);

	private readonly record struct TlsPatchCounts(
		int Loads,
		int Stores,
		int StackCanaries)
	{
		public int Total => Loads + Stores + StackCanaries;

		public static TlsPatchCounts operator +(TlsPatchCounts left, TlsPatchCounts right) =>
			new(
				left.Loads + right.Loads,
				left.Stores + right.Stores,
				left.StackCanaries + right.StackCanaries);
	}

	internal static IReadOnlyList<TlsPatchScanRange> BuildTlsPatchScanRanges(
		IReadOnlyList<VirtualMemoryRegion> regions)
	{
		ArgumentNullException.ThrowIfNull(regions);

		var candidates = new List<TlsPatchScanRange>(regions.Count);
		for (var index = 0; index < regions.Count; index++)
		{
			var region = regions[index];
			if ((region.Protection & ProgramHeaderFlags.Execute) == 0 ||
				region.MemorySize < MinTlsPatchInstructionBytes ||
				region.MemorySize > ulong.MaxValue - region.VirtualAddress)
			{
				continue;
			}

			candidates.Add(new TlsPatchScanRange(
				region.VirtualAddress,
				region.VirtualAddress + region.MemorySize));
		}

		candidates.Sort(static (left, right) => left.Start.CompareTo(right.Start));
		var ranges = new List<TlsPatchScanRange>(candidates.Count);
		for (var index = 0; index < candidates.Count; index++)
		{
			var candidate = candidates[index];
			if (ranges.Count == 0 || candidate.Start > ranges[^1].End)
			{
				ranges.Add(candidate);
				continue;
			}

			var previous = ranges[^1];
			ranges[^1] = new TlsPatchScanRange(
				previous.Start,
				Math.Max(previous.End, candidate.End));
		}

		return ranges;
	}

	private unsafe void PatchTlsPatterns()
	{
		if (_cpuContext is null || !TryGetVirtualMemory(_cpuContext, out var virtualMemory))
		{
			Console.Error.WriteLine("[LOADER][WARNING] TLS patch scan skipped: guest memory is unavailable.");
			return;
		}

		var ranges = BuildTlsPatchScanRanges(virtualMemory.SnapshotRegions());
		var counts = default(TlsPatchCounts);
		var scannedRanges = 0;
		var reusedRanges = 0;
		ulong scannedBytes = 0;
		lock (_tlsPatchRangeGate)
		{
			for (var index = 0; index < ranges.Count; index++)
			{
				var range = ranges[index];
				if (!_scannedTlsPatchRanges.Add(range))
				{
					reusedRanges++;
					continue;
				}

				SelectTlsStubRegion(range.Start, range.End);
				counts += PatchTlsPatternsInRange(range.Start, range.End);
				scannedRanges++;
				scannedBytes += range.End - range.Start;
			}
		}

		var outOfRange = Volatile.Read(ref _tlsOutOfRangeSites);
		Console.Error.WriteLine(
			$"[LOADER][INFO] Patched {counts.Loads} TLS loads, {counts.Stores} TLS stores, " +
			$"{counts.StackCanaries} stack-canary accesses " +
			$"across {scannedRanges} executable range(s), bytes=0x{scannedBytes:X}, reused={reusedRanges}, out_of_range={outOfRange}");
		if (_tlsLoadsOutOfReach != 0)
		{
			Console.Error.WriteLine(
				$"[LOADER][ERROR] {_tlsLoadsOutOfReach} TLS loads are out of rel32 reach of the TLS handler at " +
				$"0x{_tlsHandlerAddress:X16} and stay unpatched; each faults on first use.");
		}
		else if (outOfRange > 0)
		{
			Console.Error.WriteLine($"[LOADER][WARNING] {outOfRange} TLS site(s) are beyond rel32 range of the TLS handler at 0x{_tlsHandlerAddress:X16}.");
		}
	}

	private unsafe TlsPatchCounts PatchTlsPatternsInRange(ulong rangeStart, ulong rangeEnd)
	{
		lock (ImportStubPatchGate)
		{
			var protections = new List<(ulong Start, ulong Size, uint Protection)>();
			TlsPatchCounts counts;
			try
			{
				// Open for the whole scan: a write to an open page changes no protection.
				var cursor = rangeStart;
				while (cursor < rangeEnd)
				{
					if (TryGetExecutableRegionEnd(cursor, rangeEnd, out var regionEnd))
					{
						uint previousProtection = 0;
						if (VirtualProtect((void*)cursor, (nuint)(regionEnd - cursor), PAGE_EXECUTE_READWRITE, &previousProtection))
							protections.Add((cursor, regionEnd - cursor, previousProtection));
					}
					cursor = regionEnd;
				}

				counts = ScanTlsPatternsInRange(rangeStart, rangeEnd);
			}
			finally
			{
				foreach (var (start, size, protection) in protections)
				{
					uint ignoredProtection = 0;
					VirtualProtect((void*)start, (nuint)size, protection, &ignoredProtection);
					FlushInstructionCache(GetCurrentProcess(), (void*)start, (nuint)size);
				}
			}

			if (_windowSites.Count != 0)
				TranslateSteppedAccesses();
			return counts;
		}
	}

	private unsafe TlsPatchCounts ScanTlsPatternsInRange(ulong rangeStart, ulong rangeEnd)
	{
		var cursor = rangeStart;
		var counts = default(TlsPatchCounts);
		while (cursor < rangeEnd)
		{
			var executableStart = cursor;
			if (!TryGetExecutableRegionEnd(cursor, rangeEnd, out var executableEnd))
			{
				cursor = executableEnd;
				continue;
			}
			// Keep instruction boundaries across adjacent executable host regions.
			while (executableEnd < rangeEnd &&
				TryGetExecutableRegionEnd(executableEnd, rangeEnd, out var nextEnd))
			{
				executableEnd = nextEnd;
			}
			cursor = executableEnd;
			var reader = new CpuPatcher.UnsafeCodeReader((byte*)executableStart, executableEnd - executableStart);
			var decoder = Decoder.Create(64, reader);
			decoder.IP = executableStart;
			while (reader.Position < executableEnd - executableStart)
			{
				decoder.Decode(out var instruction);
				if (instruction.Code != Code.INVALID)
				{
					counts += PatchDecodedTlsInstruction(in instruction);
					NoteSteppedAccess(in instruction);
				}
			}
		}
		return counts;
	}

	private static unsafe bool TryGetExecutableRegionEnd(ulong address, ulong rangeEnd, out ulong regionEnd)
	{
		regionEnd = address + Math.Min(4096uL, rangeEnd - address);
		if (VirtualQuery((void*)address, out var information, (nuint)sizeof(MEMORY_BASIC_INFORMATION64)) == 0 ||
			information.RegionSize == 0 || information.BaseAddress > address ||
			information.RegionSize > ulong.MaxValue - information.BaseAddress)
			return false;

		var queriedEnd = information.BaseAddress + information.RegionSize;
		if (queriedEnd <= address)
			return false;
		regionEnd = Math.Min(queriedEnd, rangeEnd);
		var protection = information.Protect & 0xFF;
		return information.State == MEM_COMMIT && (information.Protect & PAGE_GUARD) == 0 &&
			(protection is PAGE_EXECUTE or PAGE_EXECUTE_READ or PAGE_EXECUTE_READWRITE or PAGE_EXECUTE_WRITECOPY);
	}

	private unsafe TlsPatchCounts PatchDecodedTlsInstruction(in Instruction instruction)
	{
		if (instruction.SegmentPrefix != Register.FS || instruction.MemoryBase != Register.None ||
			instruction.MemoryIndex != Register.None || instruction.HasLockPrefix)
			return default;

		var source = (byte*)instruction.IP;
		var prefixLength = 0;
		// Retain supported operand-size prefixes without searching instruction operands.
		while (prefixLength < instruction.Length && source[prefixLength] == 0x66)
			prefixLength++;
		if (instruction.Code == Code.Mov_r64_rm64 && instruction.MemoryDisplacement64 == 0 &&
			instruction.Length - prefixLength == 9 &&
			TryPatchTlsLoadInstruction((nint)(source + prefixLength), source + prefixLength, 9))
			return new TlsPatchCounts(1, 0, 0);

		if (instruction.Code == Code.Mov_rm32_imm32 && instruction.Length == 12 &&
			TryPatchTlsImmediateStoreInstruction((nint)source, source))
			return new TlsPatchCounts(0, 1, 0);

		if (instruction.Code is Code.Mov_r32_rm32 or Code.Mov_r64_rm64 or Code.Xor_r32_rm32 or Code.Xor_r64_rm64 &&
			TryPatchStackCanaryInstruction((nint)source, source, instruction.Length))
			return new TlsPatchCounts(0, 0, 1);

		if (instruction.Code == Code.Mov_r64_rm64 && instruction.MemoryDisplacement64 != 0 &&
			instruction.Length - prefixLength == 9 &&
			TryPatchTlsLoadInstruction((nint)(source + prefixLength), source + prefixLength, 9))
			return new TlsPatchCounts(1, 0, 0);
		return default;
	}

	private unsafe bool IsPatternMatch(byte* ptr, byte[] pattern)
	{
		for (int i = 0; i < pattern.Length; i++)
		{
			if (ptr[i] != pattern[i])
			{
				return false;
			}
		}
		return true;
	}

	private unsafe bool TryPatchStackCanaryInstruction(nint address, byte* source, int availableLength)
	{
		if (availableLength < 8 || *source != 0x64)
		{
			return false;
		}
		byte registerPrefix = 0;
		int opcodeOffset = 1;
		int instructionLength = 8;
		if (source[1] >= 0x40 && source[1] <= 0x4F)
		{
			registerPrefix = source[1];
			opcodeOffset = 2;
			instructionLength = 9;
		}
		if (availableLength != instructionLength)
			return false;
		byte opcode = source[opcodeOffset];
		if (opcode != 0x8B && opcode != 0x33)
		{
			return false;
		}
		byte registerAddressing = source[opcodeOffset + 1];
		byte indexAddressing = source[opcodeOffset + 2];
		if (registerAddressing >> 6 != 0 || (registerAddressing & 7) != 4 || indexAddressing != 0x25)
		{
			return false;
		}
		int displacement = *(int*)(source + opcodeOffset + 3);
		if (displacement != 0x28)
		{
			return false;
		}
		int destinationRegister = ((registerAddressing >> 3) & 7) | (((registerPrefix & 4) != 0) ? 8 : 0);
		int replacementPrefix = 0x40;
		if ((registerPrefix & 8) != 0)
		{
			replacementPrefix |= 8;
		}
		if (destinationRegister >= 8)
		{
			replacementPrefix |= 5;
		}
		byte replacementRegisters = (byte)(0xC0 | ((destinationRegister & 7) << 3) | (destinationRegister & 7));
		Span<byte> replacement = stackalloc byte[instructionLength];
		replacement.Fill(0x90);
		replacement[0] = (byte)replacementPrefix;
		replacement[1] = 0x31;
		replacement[2] = replacementRegisters;
		return WriteTlsInstruction(address, replacement);
	}

    private unsafe bool TryPatchTlsLoadInstruction(nint address, byte* source, int availableLength)
    {
        // Leave preceding bytes intact. They can be prefixes or another instruction's operands.
        if (availableLength < MinTlsPatchInstructionBytes || source[0] != 0x64 ||
            (source[1] & 0xFB) != 0x48 || source[2] != 0x8B ||
            (source[3] & 0xC7) != 0x04 || source[4] != 0x25)
            return false;

        var destinationRegister = ((source[3] >> 3) & 7) | ((source[1] & 4) != 0 ? 8 : 0);
        if (destinationRegister == 4)
            return false;
        return PatchTlsLoadInstruction(address, 9, destinationRegister, *(int*)(source + 5));
    }

    private unsafe bool PatchTlsLoadInstruction(nint address, int instructionLength, int destinationRegister, int displacement)
    {
        Span<byte> fieldLoad = stackalloc byte[8];
        var fieldLoadLength = EncodeTlsFieldLoad(fieldLoad, destinationRegister, displacement);
        // One load from gs reaches the slot (the first 64 Win64 TLS slots live directly in the TEB, a Darwin key in the
        // array gs points at). Preserve the MOV, its destination, flags and stack, including the 128 bytes below a guest
        // leaf's RSP.
        if (TryGetThreadSlotOffset(_guestTlsBaseTlsIndex, out var slotOffset))
        {
            Span<byte> load = stackalloc byte[instructionLength];
            new ReadOnlySpan<byte>((void*)address, instructionLength).CopyTo(load);
            load[0] = 0x65;
            System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(load[5..], slotOffset);
            if (fieldLoadLength == 0)
                return WriteTlsInstruction(address, load);

            var inlineJumpOffset = instructionLength + fieldLoadLength;
            var inlineStubSize = inlineJumpOffset + 5;
            nint inlineStub = AllocateTlsLoadStub(address, inlineStubSize);
            if (inlineStub == 0) return false;
            Span<byte> inlineCode = stackalloc byte[inlineStubSize];
            load.CopyTo(inlineCode);
            fieldLoad[..fieldLoadLength].CopyTo(inlineCode[instructionLength..]);
            inlineCode[inlineJumpOffset] = 0xe9;
            System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(
                inlineCode[(inlineJumpOffset + 1)..],
                checked((int)(address + instructionLength - (inlineStub + inlineStubSize))));
            return FinishTlsLoadStub(address, instructionLength, inlineStub, inlineCode);
        }

        var handler = _tlsHandlerAddress;
        if (destinationRegister != 0)
        {
            handler = CreateTlsRegisterLoadHelper(destinationRegister);
            if (handler == 0)
                return false;
        }
        // On hosts without an inline slot, jump to a per-site stub before touching the
        // stack. Even the return address from an in-place CALL would overwrite a leaf local.
        var stubSize = (32 + fieldLoadLength + 7) & ~7;
        nint stub = AllocateTlsLoadStub(address, stubSize);
        if (stub == 0) return false;
        Span<byte> code = stackalloc byte[stubSize];
        code.Clear();
        ReadOnlySpan<byte> template = [
            0x48, 0x8d, 0x64, 0x24, 0x80,                         // lea rsp,[rsp-128]
            0xff, 0x15, 13, 0, 0, 0,                               // call [rip+13] -> handler
            0x48, 0x8d, 0xa4, 0x24, 0x80, 0, 0, 0,                 // lea rsp,[rsp+128]
            0xe9, 0, 0, 0, 0                                      // jmp after guest MOV
        ];
        template.CopyTo(code);
        var jumpOffset = template.Length - 5;
        fieldLoad[..fieldLoadLength].CopyTo(code[jumpOffset..]);
        jumpOffset += fieldLoadLength;
        code[jumpOffset] = 0xe9;
        var handlerOffset = jumpOffset + 5;
        System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(code[7..], handlerOffset - 11);
        System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(code[(jumpOffset + 1)..], checked((int)(address + instructionLength - (stub + handlerOffset))));
        System.Buffers.Binary.BinaryPrimitives.WriteInt64LittleEndian(code[handlerOffset..], (long)handler);
        return FinishTlsLoadStub(address, instructionLength, stub, code);
    }

    private static int EncodeTlsFieldLoad(Span<byte> code, int register, int displacement)
    {
        if (displacement == 0)
            return 0;

        var low = register & 7;
        var length = 0;
        code[length++] = (byte)(0x48 | (register >= 8 ? 0x05 : 0));
        code[length++] = 0x8b;
        code[length++] = (byte)(0x80 | (low << 3) | low);
        if (low == 4)
            code[length++] = 0x24;
        System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(code[length..], displacement);
        return length + sizeof(int);
    }

    private unsafe bool FinishTlsLoadStub(nint address, int instructionLength, nint stub, ReadOnlySpan<byte> code)
    {
        if (!HostMemory.WriteCode((void*)stub, code)) return false;

        Span<byte> patch = stackalloc byte[instructionLength];
        patch.Fill(0x90);
        patch[0] = 0x48;
        patch[1] = 0xe9;
        System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(patch[2..], checked((int)(stub - (address + 6))));
        return WriteTlsInstruction(address, patch);
    }

    private nint[] _tlsRegisterLoadHelpers = new nint[16];
    private readonly List<nint> _tlsLoadSlabs = [];
    private int _tlsLoadSlabUsed;
    private const int TlsLoadSlabBytes = 0x10000;

    // Room for one stub, for HostMemory.WriteCode: other stubs of its page may be running.
    private unsafe nint AllocateTlsLoadStub(nint site, int size)
    {
        const int slabSize = TlsLoadSlabBytes;
        nint slab = _tlsLoadSlabs.Count == 0 ? 0 : _tlsLoadSlabs[^1];
        if (slab == 0 || _tlsLoadSlabUsed + size > slabSize || Math.Abs((long)(slab - site)) > (long)NearEntryReach)
        {
            // The fork's probing allocator (TryAllocateNear): the macOS host reports untracked host memory as free,
            // so upstream's free-range search (TryAllocateNearAddress) is not used here.
            slab = (nint)TryAllocateNear((ulong)site, slabSize);
            if (slab == 0)
            {
                _tlsLoadsOutOfReach++;
                Interlocked.Increment(ref _tlsOutOfRangeSites);
                return 0;
            }
            uint old = 0;
            VirtualProtect((void*)slab, slabSize, PAGE_EXECUTE_READ, &old);
            _tlsLoadSlabs.Add(slab);
            _tlsLoadSlabUsed = 0;
        }
        var address = slab + _tlsLoadSlabUsed;
        _tlsLoadSlabUsed += size;
        return address;
    }

    // TLS loads left unpatched because the handler is beyond a rel32 call from them; each
    // faults on first use, so any at all is reported with the patch summary.
    private int _tlsLoadsOutOfReach;

    // Every TLS site (load, store helper, patch) left unpatched for rel32 reach.
    private int _tlsOutOfRangeSites;

    private unsafe nint CreateTlsRegisterLoadHelper(int destinationRegister)
    {
        if (_tlsRegisterLoadHelpers[destinationRegister] != 0)
            return _tlsRegisterLoadHelpers[destinationRegister];
        var address = AllocateTlsPatchStub(32);
        if (address == 0)
            return 0;
        // A TLS load changes only its destination. Keep the caller's accumulator intact.
        Span<byte> instructions = [(byte)0x50, 0xE8, 0, 0, 0, 0,
            (byte)(0x48 | (destinationRegister >= 8 ? 1 : 0)), 0x89,
            (byte)(0xC0 | (destinationRegister & 7)), 0x58, 0xC3];
        var displacement = (long)_tlsHandlerAddress - ((long)address + 6);
        System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(instructions[2..], checked((int)displacement));
        Span<byte> code = stackalloc byte[32];
        code.Fill(0x90);
        instructions.CopyTo(code);
        if (!HostMemory.WriteCode((void*)address, code))
            return 0;
        _tlsRegisterLoadHelpers[destinationRegister] = address;
        return address;
    }

	private unsafe bool TryPatchTlsImmediateStoreInstruction(nint address, byte* source)
	{
		if (source[0] != 100 || source[1] != 199 || source[2] != 4 || source[3] != 37)
		{
			return false;
		}
		int tlsOffset = *(int*)(source + 4);
		int immediateValue = *(int*)(source + 8);
		nint num = CreateTlsImmediateStoreHelper(tlsOffset, immediateValue);
		if (num == 0)
		{
			return false;
		}
		return PatchCallSite(address, 12, num);
	}

	private unsafe nint CreateTlsImmediateStoreHelper(int tlsOffset, int immediateValue)
	{
		nint num = AllocateTlsPatchStub(32);
		if (num == 0)
		{
			return 0;
		}
		byte* ptr = stackalloc byte[32];
		int num2 = 0;
		ptr[num2++] = 80;
		ptr[num2++] = 232;
		long num3 = _tlsHandlerAddress - (num + num2 + 4);
		if (num3 < int.MinValue || num3 > int.MaxValue)
		{
			Interlocked.Increment(ref _tlsOutOfRangeSites);
			Console.Error.WriteLine($"[LOADER][WARNING] TLS store helper out of rel32 range at 0x{num:X16}");
			return 0;
		}
		*(int*)(ptr + num2) = (int)num3;
		num2 += 4;
		ptr[num2++] = 199;
		ptr[num2++] = 128;
		*(int*)(ptr + num2) = tlsOffset;
		num2 += 4;
		*(int*)(ptr + num2) = immediateValue;
		num2 += 4;
		ptr[num2++] = 88;
		ptr[num2++] = 195;
		while (num2 < 32)
		{
			ptr[num2++] = 144;
		}
		return HostMemory.WriteCode((void*)num, new ReadOnlySpan<byte>(ptr, 32)) ? num : 0;
	}

	// Room for one stub, for HostMemory.WriteCode: the handler and other stubs of its page may be running.
	private nint AllocateTlsPatchStub(int size)
	{
		if (_tlsHandlerAddress == 0 || size <= 0)
		{
			return 0;
		}
		int num = (size + 15) & -16;
		if (_tlsPatchStubOffset + num > TlsHandlerRegionSize)
		{
			Console.Error.WriteLine("[LOADER][WARNING] TLS patch stub region exhausted.");
			return 0;
		}
		nint result = _tlsHandlerAddress + _tlsPatchStubOffset;
		_tlsPatchStubOffset += num;
		return result;
	}

	private unsafe bool PatchCallSite(nint address, int instructionLength, nint target)
	{
		if (instructionLength is < 5 or > 15)
			return false;
		var displacement = (long)target - ((long)address + 5);
		if (displacement < int.MinValue || displacement > int.MaxValue)
		{
			Interlocked.Increment(ref _tlsOutOfRangeSites);
			Console.Error.WriteLine($"[LOADER][WARNING] TLS patch out of rel32 range at 0x{address:X16}");
			return false;
		}
		Span<byte> replacement = stackalloc byte[instructionLength];
		replacement.Fill(0x90);
		replacement[0] = 0xE8;
		System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(replacement[1..], (int)displacement);
		return WriteTlsInstruction(address, replacement);
	}

	private static unsafe bool WriteTlsInstruction(nint address, ReadOnlySpan<byte> replacement)
	{
		// Guest threads patch their TLS sites as they first reach them; two sites on one page would
		// otherwise race the unprotect/restore pair exactly like the import stubs.
		lock (ImportStubPatchGate)
		{
			return WriteTlsInstructionLocked(address, replacement);
		}
	}

	private static unsafe bool WriteTlsInstructionLocked(nint address, ReadOnlySpan<byte> replacement) =>
		replacement.Length is >= 1 and <= 15 && HostMemory.WriteCode((void*)address, replacement);

	private unsafe void TryPreReservePrtAperture(ulong baseAddress, ulong size)
	{
		if (VirtualQuery((void*)baseAddress, out var lpBuffer, (nuint)sizeof(MEMORY_BASIC_INFORMATION64)) != 0 && lpBuffer.State != 65536)
		{
			Console.Error.WriteLine($"[LOADER][INFO] PRT aperture at 0x{baseAddress:X16} already in use (state=0x{lpBuffer.State:X}), will use lazy-commit");
			return;
		}
		ulong num = baseAddress;
		ulong num2 = baseAddress + size;
		int num3 = 0;
		int num4 = 0;
		nuint num5;
		for (; num < num2; num += num5)
		{
			ulong val = num2 - num;
			num5 = (nuint)Math.Min(2097152uL, val);
			void* ptr = VirtualAlloc((void*)num, num5, 8192u, 4u);
			if (ptr != null)
			{
				num3++;
			}
			else
			{
				num4++;
			}
		}
		if (num4 == 0)
		{
			Console.Error.WriteLine($"[LOADER][INFO] Pre-reserved PRT aperture: 0x{baseAddress:X16}-0x{num2:X16} ({num3} chunks)");
		}
		else
		{
			Console.Error.WriteLine($"[LOADER][INFO] Partial PRT aperture reserve: 0x{baseAddress:X16}-0x{num2:X16} ({num3} chunks OK, {num4} failed)");
		}
		ulong num6 = baseAddress;
		ulong num7 = baseAddress + 67108864;
		int num8 = 0;
		for (; num6 < num7; num6 += 2097152)
		{
			void* ptr2 = VirtualAlloc((void*)num6, 2097152u, 4096u, 4u);
			if (ptr2 != null)
			{
				num8++;
			}
		}
		if (num8 > 0)
		{
			Console.Error.WriteLine($"[LOADER][INFO] Pre-committed PRT bootstrap: 0x{baseAddress:X16}-0x{num7:X16} ({num8 * 2}MB in {num8} chunks)");
		}
		else
		{
			Console.Error.WriteLine($"[LOADER][WARN] Failed to pre-commit any PRT bootstrap chunks at 0x{baseAddress:X16}");
		}
	}

	private void RegisterPrtLazyCommitRange(ulong baseAddress, ulong size)
	{
		if (size == 0)
		{
			return;
		}

		bool added = false;
		lock (_lazyCommitRangeGate)
		{
			if (!_prtLazyCommitRanges.Any(range => range.BaseAddress == baseAddress && range.Size == size))
			{
				_prtLazyCommitRanges.Add(new LazyCommitRange(baseAddress, size));
				added = true;
			}
		}

		if (added)
		{
			Console.Error.WriteLine($"[LOADER][TRACE] registered PRT lazy range: base=0x{baseAddress:X16} size=0x{size:X16}");
		}
	}

	// Runs for every access fault in guest space, including each store to a page a GPU cache watches, so it neither copies
	// the region list nor formats the owner: the caller formats it only for a traced fault.
	private bool IsGuestOwnedLazyCommitAddress(ulong address, out (string Kind, ulong Base, ulong Size) owner)
	{
		var cpuContext = ActiveCpuContext;
		if (cpuContext != null && TryGetVirtualMemory(cpuContext, out var virtualMemory))
		{
			if (virtualMemory.IsBackedView(address))
			{
				owner = default;
				return false;
			}

			if (virtualMemory is PhysicalVirtualMemory physical)
			{
				if (physical.TryGetMappingBounds(address, out var begin, out var end))
				{
					owner = ("vmem", begin, end - begin);
					return true;
				}
			}
			else
			{
				foreach (var region in virtualMemory.SnapshotRegions())
				{
					if (ContainsAddress(region.VirtualAddress, region.MemorySize, address))
					{
						owner = ("vmem", region.VirtualAddress, region.MemorySize);
						return true;
					}
				}
			}
		}

		lock (_lazyCommitRangeGate)
		{
			foreach (var range in _prtLazyCommitRanges)
			{
				if (ContainsAddress(range.BaseAddress, range.Size, address))
				{
					owner = ("prt", range.BaseAddress, range.Size);
					return true;
				}
			}
		}

		owner = default;
		return false;
	}

	private static bool ContainsAddress(ulong baseAddress, ulong size, ulong address)
	{
		return size != 0 && address >= baseAddress && address - baseAddress < size;
	}

	// What each guest thread is doing, for the load-progress line. The import count is
	// the progress signal: a thread whose count advances between intervals is running
	// guest code, and one whose count is frozen while it sits in a named wait is stuck on
	// something the emulator has not delivered. Only the threads that matter are named —
	// every blocked one, and a count of those still running.
	private readonly Dictionary<ulong, long> _progressImportCounts = new();

	private string DescribeGuestThreadProgress()
	{
		var blocked = new List<string>();
		var running = 0;
		var advancing = 0;
		var exited = 0;
		using (LockGate("DescribeGuestThreadProgress"))
		{
			foreach (var thread in _guestThreads.Values)
			{
				if (thread.State == GuestThreadRunState.Exited)
				{
					exited++;
					continue;
				}

				_progressImportCounts.TryGetValue(thread.ThreadHandle, out var previous);
				var imports = Interlocked.Read(ref thread.ImportCount);
				_progressImportCounts[thread.ThreadHandle] = imports;
				var moved = imports != previous;
				if (moved)
				{
					advancing++;
				}

				if (thread.State != GuestThreadRunState.Blocked)
				{
					running++;
					continue;
				}

				blocked.Add(string.Format(
					System.Globalization.CultureInfo.InvariantCulture,
					"{0}[{1}{2} nid={3} +{4}]",
					thread.Name,
					thread.BlockReason ?? "blocked",
					thread.BlockWakeKey is { Length: > 0 } key ? ":" + key : string.Empty,
					thread.LastImportNid ?? "-",
					imports - previous));
			}
		}

		// Blocked threads that are still taking HLE calls are not the problem; the ones
		// that have stopped are, so they come first and the list is bounded.
		blocked.Sort(StringComparer.Ordinal);
		var shown = blocked.Count > 12 ? blocked.GetRange(0, 12) : blocked;
		return string.Format(
			System.Globalization.CultureInfo.InvariantCulture,
			"threads={0} running={1} advancing={2} exited={3} blocked={4} {5}",
			_guestThreads.Count,
			running,
			advancing,
			exited,
			blocked.Count,
			string.Join(" ", shown));
	}

	public bool TryStartThread(CpuContext creatorContext, GuestThreadStartRequest request, out string? error)
	{
		error = null;
		if (request.ThreadHandle == 0 || request.EntryPoint < 65536)
		{
			error = $"invalid thread start request: handle=0x{request.ThreadHandle:X16} entry=0x{request.EntryPoint:X16}";
			return false;
		}
		if (!TryCreateGuestThreadState(creatorContext, request, out var thread, out error))
		{
			return false;
		}
		using (LockGate("TryStartThread"))
		{
			_guestThreads[request.ThreadHandle] = thread;
			_guestThreadsLockFree[request.ThreadHandle] = thread;
			EnqueueReadyGuestThreadLocked(thread);
		}
		Console.Error.WriteLine(
			$"[LOADER][INFO] Scheduled guest thread '{thread.Name}' handle=0x{thread.ThreadHandle:X16} " +
			$"entry=0x{thread.EntryPoint:X16} arg=0x{thread.Argument:X16} priority={thread.Priority} " +
			$"host_priority={MapGuestThreadPriority(thread.Priority)} affinity=0x{thread.AffinityMask:X}");
		LoadProgressDiagnostics.ArmIfNorthAudioThread(thread.Name);
		SharpEmu.HLE.GuestLoadProgress.Start(DescribeGuestThreadProgress);
		Pump(creatorContext, "pthread_create");
		// Thread creation can dispatch even when another caller owns Pump.
		DispatchReadyGuestThreads();
		return true;
	}

	public bool TryRestartParkedThread(ulong threadHandle, ulong entryPoint, ulong argument, out string? error)
	{
		if (entryPoint < 65536)
		{
			error = $"invalid restart entry=0x{entryPoint:X16}";
			return false;
		}

		using (LockGate("TryRestartParkedThread"))
		{
			if (!_guestThreads.TryGetValue(threadHandle, out var thread) ||
				thread.State != GuestThreadRunState.Parked ||
				thread.ExecutorActive)
			{
				error = $"guest thread 0x{threadHandle:X16} is not parked";
				return false;
			}

			// The previous entry's frames are dead:
			// start over at the stack top and keep the thread's TLS, like a fresh entry on the same thread.
			var previous = thread.Context;
			var context = new CpuContext(previous.Memory, previous.TargetGeneration)
			{
				Rip = entryPoint,
				Rflags = 0x202,
				FsBase = previous.FsBase,
				GsBase = previous.GsBase,
			};
			context[CpuRegister.Rsp] = thread.StackBase + thread.StackSize - sizeof(ulong);
			context[CpuRegister.Rdi] = argument;
			if (!InitializeGuestThreadFrame(context))
			{
				error = "failed to reinitialize guest thread stack";
				return false;
			}

			thread.Context = context;
			thread.EntryPoint = entryPoint;
			thread.Argument = argument;
			thread.ExitValue = 0;
			thread.State = GuestThreadRunState.Ready;
			EnqueueReadyGuestThreadLocked(thread);
		}

		DispatchReadyGuestThreads();
		error = null;
		return true;
	}

	public bool SupportsGuestContextTransfer => true;

	public bool TryGetGuestThreadStackBounds(
		ulong threadHandle,
		out ulong stackBase,
		out ulong stackSize)
	{
		stackBase = 0;
		stackSize = 0;
		if (threadHandle == 0)
		{
			return false;
		}

		lock (_guestThreadGate)
		{
			if (!_guestThreads.TryGetValue(threadHandle, out var thread) ||
				thread.StackBase == 0 ||
				thread.StackSize == 0)
			{
				return false;
			}

			stackBase = thread.StackBase;
			stackSize = thread.StackSize;
			return true;
		}
	}

	public void RegisterGuestThreadContext(ulong threadHandle, CpuContext context)
	{
		if (threadHandle == 0)
		{
			return;
		}

		lock (_guestThreadGate)
		{
			_currentExternalGuestThreadHandle = threadHandle;
			var hostThreadId = unchecked((int)GetCurrentThreadId());
			if (_guestThreads.ContainsKey(threadHandle))
			{
				return;
			}

			if (_externalGuestThreads.TryGetValue(threadHandle, out var existing))
			{
				existing.Context = context;
				Volatile.Write(ref existing.HostThreadId, hostThreadId);
				return;
			}

			_externalGuestThreads[threadHandle] = new ExternalGuestThreadState
			{
				Context = context,
				Name = $"External-{threadHandle:X}",
				HostThreadId = hostThreadId,
			};
		}
	}

	public bool TryJoinThread(
		CpuContext callerContext,
		ulong threadHandle,
		out ulong returnValue,
		out string? error)
	{
		returnValue = 0;
		error = null;
		if (threadHandle == 0)
		{
			error = "thread handle is zero";
			return false;
		}

		if (threadHandle == GuestThreadExecution.CurrentGuestThreadHandle)
		{
			error = "thread cannot join itself";
			return false;
		}

		// Event-driven: the exit path pulses the scheduler gate when a thread exits or
		// faults; the bound only re-checks a forced guest exit.
		lock (_guestThreadGate)
		{
			while (!ActiveForcedGuestExit)
			{
				if (!_guestThreads.TryGetValue(threadHandle, out var thread))
				{
					error = $"unknown guest thread 0x{threadHandle:X16}";
					return false;
				}

				if (thread.State == GuestThreadRunState.Exited)
				{
					returnValue = thread.ExitValue;
					return true;
				}

				if (thread.State == GuestThreadRunState.Faulted)
				{
					error =
						$"guest thread 0x{threadHandle:X16} faulted: " +
						(thread.BlockReason ?? "unknown error");
					return false;
				}

				Monitor.Wait(_guestThreadGate, 100);
			}
		}

		error = "guest execution stopped while joining thread";
		return false;
	}

	public void Pump(CpuContext callerContext, string reason)
	{
		_ = callerContext;
		var runSynchronously = string.Equals(reason, "entry_return", StringComparison.Ordinal);
		var dsPump = DsTrace.Sched && DsTrace.Armed;
		if (dsPump)
		{
			DsSched.PumpCall(0);
		}
		if (Volatile.Read(ref _readyGuestThreadCount) == 0)
		{
			return;
		}
		if (Interlocked.CompareExchange(ref _guestThreadPumpDepth, 1, 0) != 0)
		{
			if (dsPump)
			{
				DsSched.PumpCasLost();
			}
			return;
		}
		try
		{
			for (int i = 0; i < 8; i++)
			{
				GuestThreadState? thread = null;
				using (LockGate("Pump.dequeue"))
				{
					_ = TryClaimReadyGuestThreadLocked(out thread);
				}
				if (thread == null)
				{
					return;
				}
				if (dsPump)
				{
					DsSched.PumpClaimed();
				}

				if (runSynchronously)
				{
					RunGuestThread(thread, reason);
					continue;
				}

				ScheduleGuestThreadExecution(thread, reason);
			}
			if (dsPump && Volatile.Read(ref _readyGuestThreadCount) > 0)
			{
				DsSched.PumpCapHit();
			}
		}
		finally
		{
			Volatile.Write(ref _guestThreadPumpDepth, 0);
		}
	}

	public int WakeBlockedThreads(string wakeKey, int maxCount = int.MaxValue)
	{
		if (string.IsNullOrWhiteSpace(wakeKey) || maxCount <= 0)
		{
			return 0;
		}

		var wakeCount = 0;
		var dsWake = DsTrace.Sched && DsTrace.Armed;
		var dsWakeEnter = dsWake ? Stopwatch.GetTimestamp() : 0;
		var dsWakeGate = 0L;
		var dsWakeScanned = 0;
		var dsWakeFirst = 0UL;
		var dsWakePumped = false;
		GuestThreadState? handoff = null;
		List<GuestThreadState>? moreHandoffs = null;
		var queued = false;
		using (LockGate("WakeBlockedThreads"))
		{
			if (dsWake)
			{
				dsWakeGate = Stopwatch.GetTimestamp();
			}
			foreach (var thread in _guestThreads.Values)
			{
				if (wakeCount >= maxCount)
				{
					break;
				}
				if (dsWake)
				{
					dsWakeScanned++;
				}

				if (thread.State != GuestThreadRunState.Blocked ||
					!thread.HasBlockedContinuation ||
					!string.Equals(wakeKey, thread.BlockWakeKey, StringComparison.Ordinal))
				{
					continue;
				}

				if (thread.BlockWaiter is not null && !thread.BlockWaiter.TryWake())
				{
					continue;
				}

				thread.State = GuestThreadRunState.Ready;
				thread.BlockReason = null;
				thread.BlockDeadlineTimestamp = 0;
				CancelBlockDeadlineTimerLocked(thread);
				if (TryReadyBlockedThreadLocked(thread, GuestThreadExecution.IsGuestThread ? "signal" : "host_signal"))
				{
					if (handoff is null)
					{
						handoff = thread;
					}
					else
					{
						(moreHandoffs ??= new List<GuestThreadState>()).Add(thread);
					}
				}
				else
				{
					queued = true;
				}
				if (dsWake && wakeCount == 0)
				{
					dsWakeFirst = thread.ThreadHandle;
				}
				wakeCount++;
			}
		}

		if (handoff is not null)
		{
			ScheduleGuestThreadExecution(handoff, "wake");
			if (moreHandoffs is not null)
			{
				foreach (var thread in moreHandoffs)
				{
					ScheduleGuestThreadExecution(thread, "wake");
				}
			}
		}

		if (wakeCount != 0)
		{
			if (_logGuestThreads)
			{
				Console.Error.WriteLine($"[LOADER][INFO] guest_threads.wake key={wakeKey} count={wakeCount}");
			}

			// Pump or the readied thread waits for an import dispatch that never comes.
			// Under direct handoff a queued thread still owns its executor, which hands it over.
			if (queued && !_directWakeHandoff && _cpuContext is { } wakeContext)
			{
				Pump(wakeContext, "wake");
				if (dsWake)
				{
					dsWakePumped = true;
				}
			}
		}

		if (dsWake)
		{
			DsSched.Wake(dsWakeEnter, dsWakeGate, wakeKey, dsWakeScanned, wakeCount, dsWakeFirst, dsWakePumped);
		}

		return wakeCount;
	}

	public bool HasPendingGuestExceptionForCurrentThread()
	{
		if (Volatile.Read(ref _pendingGuestExceptionCount) == 0)
		{
			return false;
		}

		var threadHandle = GuestThreadExecution.CurrentGuestThreadHandle;
		if (threadHandle == 0)
		{
			threadHandle = _currentExternalGuestThreadHandle;
		}
		if (threadHandle == 0)
		{
			return false;
		}

		lock (_guestThreadGate)
		{
			return _pendingGuestExceptions.ContainsKey(threadHandle);
		}
	}

	public IReadOnlyList<GuestThreadSnapshot> SnapshotThreads()
	{
		using (LockGate("SnapshotThreads"))
		{
			var snapshots = new GuestThreadSnapshot[_guestThreads.Count];
			var index = 0;
			foreach (var thread in _guestThreads.Values)
			{
				snapshots[index++] = new GuestThreadSnapshot(
					thread.ThreadHandle,
					thread.Name,
					thread.State.ToString(),
					Interlocked.Read(ref thread.ImportCount),
					Volatile.Read(ref thread.LastImportNid),
					Volatile.Read(ref thread.LastReturnRip),
					thread.BlockReason);
			}

			return snapshots;
		}
	}

	private bool RegisterBlockedGuestThreadContinuation(
		ulong guestThreadHandle,
		in GuestCpuContinuation continuation,
		string wakeKey,
		IGuestThreadBlockWaiter? waiter,
		long blockDeadlineTimestamp)
	{
		if (guestThreadHandle == 0 || continuation.Rip < 65536 || continuation.Rsp == 0)
		{
			return false;
		}

		using (LockGate("RegisterBlockedContinuation"))
		{
			if (!_guestThreads.TryGetValue(guestThreadHandle, out var thread))
			{
				return false;
			}

			var generation = blockDeadlineTimestamp != 0 && waiter is not null
				? waiter.InitialClockGeneration : IGuestThreadBlockWaiter.NoGuestClockDeadline;
			TraceFocusedContinuation("register", guestThreadHandle, continuation, wakeKey);
			thread.BlockedContinuation = continuation;
			thread.HasBlockedContinuation = true;
			thread.BlockWakeKey = wakeKey;
			thread.BlockWaiter = waiter;
			thread.BlockDeadlineTimestamp = blockDeadlineTimestamp;
			thread.DeadlineClockGeneration = generation;
			ArmBlockDeadlineTimerLocked(thread);
			return true;
		}
	}

	public bool WakeBlockedWaiter(ulong threadHandle, IGuestThreadBlockWaiter waiter, string wakeKey)
	{
		GuestThreadState? handoff;
		using (LockGate("WakeBlockedWaiter"))
		{
			if (!_guestThreads.TryGetValue(threadHandle, out var thread) ||
				thread.State != GuestThreadRunState.Blocked ||
				!thread.HasBlockedContinuation ||
				!ReferenceEquals(thread.BlockWaiter, waiter) ||
				!waiter.TryWake())
			{
				// Not parked on this waiter yet: the exit path re-checks TryWake when it parks.
				return false;
			}

			thread.State = GuestThreadRunState.Ready;
			thread.BlockReason = null;
			thread.BlockDeadlineTimestamp = 0;
			CancelBlockDeadlineTimerLocked(thread);
			handoff = TryReadyBlockedThreadLocked(thread, GuestThreadExecution.IsGuestThread ? "signal" : "host_signal")
				? thread
				: null;
		}

		if (_logGuestThreads)
		{
			Console.Error.WriteLine($"[LOADER][INFO] guest_threads.wake_waiter handle=0x{threadHandle:X16} key={wakeKey}");
		}

		if (handoff is not null)
		{
			// Claimed under the gate: signal only this thread's runner.
			ScheduleGuestThreadExecution(handoff, "wake");
		}
		else if (!_directWakeHandoff && _cpuContext is { } wakeContext)
		{
			// Same hand-off as the key-based wake: dispatch from the waker right away.
			Pump(wakeContext, "wake");
		}

		return true;
	}

	public bool IsGuestThreadExecuting(ulong threadHandle) =>
		!_guestThreadsLockFree.TryGetValue(threadHandle, out var thread) ||
		Volatile.Read(ref thread.HostThreadId) != 0;

	// Caller holds the gate and has just moved a blocked thread to Ready. With direct handoff,
	// a thread whose executor is idle is claimed here (the single-owner ExecutorActive token is
	// taken under the gate, exactly as TryClaimReadyGuestThreadLocked does) and the caller
	// schedules it on its runner after releasing the gate: returns true. Otherwise the thread
	// is queued and the gate pulsed (dispatcher, or a nested-callback waiter that owns the
	// executor); an executor that is still unwinding hands the thread over when it releases it
	// (RunGuestThread). Returns false.
	private bool TryReadyBlockedThreadLocked(GuestThreadState thread, string source)
	{
		// A thread without a runner yet is left to the dispatcher, so the runner (and the QoS
		// class it inherits from its creator) is never created on a waker or timer thread.
		if (_directWakeHandoff && !thread.ExecutorActive && thread.ExecutionRunner is not null)
		{
			ProfileGuestThreadReady(thread, source);
			thread.ExecutorActive = true;
			thread.State = GuestThreadRunState.Running;
			ProfileGuestThreadClaimed(thread);
			return true;
		}

		EnqueueReadyGuestThreadLocked(thread, source);
		return false;
	}

	// Deadlines given to RequestCurrentThreadBlock are served by the shared timer service
	// (one precise heap thread) instead of a polling scan.
	private void ArmBlockDeadlineTimerLocked(GuestThreadState thread)
	{
		CancelBlockDeadlineTimerLocked(thread);
		if (thread.BlockDeadlineTimestamp == 0 || _sweepBlockDeadlinesManually)
		{
			return;
		}

		thread.BlockDeadlineTimer = SharpEmu.Libs.Threading.GuestTimerService.Shared.Schedule(
			thread.BlockDeadlineTimestamp,
			static state =>
			{
				var (backend, target) = ((DirectExecutionBackend, GuestThreadState))state!;
				backend.WakeExpiredBlockedGuestThread(target);
			},
			(this, thread));
	}

	private static void CancelBlockDeadlineTimerLocked(GuestThreadState thread)
	{
		if (thread.BlockDeadlineTimer is { } timer)
		{
			_ = timer.Owner.Cancel(timer);
			thread.BlockDeadlineTimer = null;
		}
	}

	private void WakeExpiredBlockedGuestThread(GuestThreadState thread)
	{
		bool handoff;
		using (LockGate("WakeExpiredBlockedGuestThread"))
		{
			if (!TryExpireBlockedDeadlineLocked(thread, Stopwatch.GetTimestamp(), out handoff))
			{
				return;
			}
		}

		if (handoff)
		{
			ScheduleGuestThreadExecution(thread, "timeout");
		}

		if (_logGuestThreads)
		{
			Console.Error.WriteLine($"[LOADER][INFO] guest_threads.timeout_wake handle=0x{thread.ThreadHandle:X16}");
		}
	}

	// One deadline check of a blocked thread, as its deadline timer runs it: true when the deadline readied the
	// thread (handoff: the caller schedules it on its runner after leaving the gate). A deadline not reached yet, a
	// guest-clock deadline a hold extended (re-armed) or a hold still in progress (parked until the clock resumes)
	// leaves the thread blocked.
	private bool TryExpireBlockedDeadlineLocked(GuestThreadState thread, long now, out bool handoff)
	{
		handoff = false;
		if (thread.State != GuestThreadRunState.Blocked ||
			!thread.HasBlockedContinuation ||
			thread.BlockDeadlineTimestamp == 0 ||
			thread.BlockDeadlineTimestamp > now)
		{
			return false;
		}

		// This timer has fired (or the deadline is being swept); a re-arm below replaces it.
		CancelBlockDeadlineTimerLocked(thread);
		if (thread.DeadlineClockGeneration != IGuestThreadBlockWaiter.NoGuestClockDeadline)
		{
			// A deadline on the guest clock (GuestClockHold): a hold since the wait began adds the guest time
			// it stood still, and a hold still in progress keeps the thread parked until the clock resumes.
			var generation = GuestClockHold.Generation;
			if (thread.DeadlineClockGeneration == generation)
			{
				if ((generation & 1) != 0)
				{
					// The ready dispatcher re-reads the deadline once the clock resumes
					// (CheckReleasedDeadlinesLocked). Recheck after subscribing so a resume racing it is not lost.
					SetClockResumeSubscriptionLocked(true);
					if (GuestClockHold.Generation != generation)
					{
						_checkReleasedDeadlines = true;
						Monitor.PulseAll(_guestThreadGate);
					}

					return false;
				}
			}
			else if (ExtendGuestDeadlineLocked(thread, now, generation))
			{
				ArmBlockDeadlineTimerLocked(thread);
				return false;
			}
		}

		thread.State = GuestThreadRunState.Ready;
		thread.BlockReason = null;
		thread.BlockDeadlineTimestamp = 0;
		handoff = TryReadyBlockedThreadLocked(thread, "timeout");
		return true;
	}

	// Tests only (BlockedGuestThread.AttachBlockedWaiter): deadlines are not armed on GuestTimerService; the test
	// runs the same per-thread check (TryExpireBlockedDeadlineLocked) through WakeExpiredBlockedGuestThreads, at
	// points it chooses. Upstream sweeps deadlines from its scheduler instead of timers; this keeps its tests'
	// sweep-driven contract deterministic against the fork's per-thread timers.
	private bool _sweepBlockDeadlinesManually;

	// The sweep form of the per-thread deadline timers, with upstream's name and contract: runs the deadline check
	// of every blocked thread whose host deadline has passed, in _guestThreads order, and returns how many it
	// readied. Production never calls it (each deadline has its own timer); tests do, with
	// _sweepBlockDeadlinesManually set.
	private int WakeExpiredBlockedGuestThreads()
	{
		List<GuestThreadState>? handoffs = null;
		var wakeCount = 0;
		using (LockGate("WakeExpiredBlockedGuestThreads"))
		{
			var now = Stopwatch.GetTimestamp();
			foreach (var thread in _guestThreads.Values)
			{
				if (TryExpireBlockedDeadlineLocked(thread, now, out var handoff))
				{
					wakeCount++;
					if (handoff) (handoffs ??= []).Add(thread);
				}
			}
		}

		if (handoffs is not null)
		{
			foreach (var thread in handoffs) ScheduleGuestThreadExecution(thread, "timeout");
		}

		if (wakeCount != 0 && _logGuestThreads)
		{
			Console.Error.WriteLine($"[LOADER][INFO] guest_threads.timeout_wake count={wakeCount}");
		}

		return wakeCount;
	}

	private static bool ExtendGuestDeadlineLocked(GuestThreadState thread, long now, long generation)
	{
		var remaining = thread.BlockWaiter!.RemainingTimeoutTicks(generation);
		if (remaining <= 0)
		{
			// Publication under the event queue lock can precede its scheduler notification.
			if (remaining == 0) thread.BlockWaiter.TryWake();
			return false;
		}
		thread.BlockDeadlineTimestamp = now + remaining;
		// The sweep sampled host time before taking the scheduler gate. Recheck a running estimate
		// at expiry. Only an uninterrupted frozen interval can skip its next guest-time read.
		if ((generation & 1) != 0) thread.DeadlineClockGeneration = generation;
		return true;
	}

	private void ReadyTimedOutThreadLocked(GuestThreadState thread)
	{
		thread.State = GuestThreadRunState.Ready;
		thread.BlockReason = null;
		thread.BlockDeadlineTimestamp = 0;
		CancelBlockDeadlineTimerLocked(thread);
		EnqueueReadyGuestThreadLocked(thread, "timeout");
	}

	private void PumpUntilGuestThreadsIdle(CpuContext callerContext, string reason)
	{
		var nextSnapshotTimestamp = Stopwatch.GetTimestamp() + Stopwatch.Frequency;
		while (!ActiveForcedGuestExit)
		{
			Pump(callerContext, reason);

			// Tally run states under the lock without allocating a snapshot every
			// spin (this loop can iterate rapidly); the full snapshot is only
			// materialized for the gated diagnostic dump below.
			GetGuestThreadActivity(out var threadCount, out var hasReadyThread, out var hasRunningThread, out var hasBlockedThread);
			if (threadCount == 0)
			{
				return;
			}

			if (hasReadyThread)
			{
				continue;
			}

			if (!hasRunningThread && !hasBlockedThread)
			{
				return;
			}

			if (_logGuestThreads && Stopwatch.GetTimestamp() >= nextSnapshotTimestamp)
			{
				foreach (var thread in SnapshotGuestThreads())
				{
					Console.Error.WriteLine(
						$"[LOADER][TRACE] guest_thread.idle_wait reason={reason} handle=0x{thread.ThreadHandle:X16} " +
						$"name='{thread.Name}' state={thread.State} imports={Interlocked.Read(ref thread.ImportCount)} " +
						$"nid={Volatile.Read(ref thread.LastImportNid) ?? "none"} ret=0x{Volatile.Read(ref thread.LastReturnRip):X16} " +
						$"block={thread.BlockReason ?? "none"}");
				}

				nextSnapshotTimestamp = Stopwatch.GetTimestamp() + Stopwatch.Frequency;
			}

			Thread.Sleep(1);
		}
	}

	private GuestThreadState[] SnapshotGuestThreads()
	{
		using (LockGate("SnapshotGuestThreads"))
		{
			var snapshot = new GuestThreadState[_guestThreads.Count];
			_guestThreads.Values.CopyTo(snapshot, 0);
			return snapshot;
		}
	}

	// Allocation-free run-state tally for the idle spin loop.
	private void GetGuestThreadActivity(out int count, out bool hasReady, out bool hasRunning, out bool hasBlocked)
	{
		hasReady = false;
		hasRunning = false;
		hasBlocked = false;
		using (LockGate("GetGuestThreadActivity"))
		{
			count = _guestThreads.Count;
			foreach (var thread in _guestThreads.Values)
			{
				switch (thread.State)
				{
					case GuestThreadRunState.Ready:
						hasReady = true;
						break;
					case GuestThreadRunState.Running:
						hasRunning = true;
						break;
					case GuestThreadRunState.Blocked:
						hasBlocked = true;
						break;
				}
			}
		}
	}

	public bool TryCallGuestFunction(
		CpuContext callerContext,
		ulong entryPoint,
		ulong arg0,
		ulong arg1,
		ulong stackAddress,
		ulong stackSize,
		string reason,
		out string? error)
	{
		return TryCallGuestFunction(
			callerContext,
			entryPoint,
			arg0,
			arg1,
			0,
			stackAddress,
			stackSize,
			reason,
			out _,
			out error);
	}

	public bool TryCallGuestFunction(
		CpuContext callerContext,
		ulong entryPoint,
		ulong arg0,
		ulong arg1,
		ulong arg2,
		ulong stackAddress,
		ulong stackSize,
		string reason,
		out ulong returnValue,
		out string? error)
	{
		return TryCallGuestFunction(
			callerContext,
			entryPoint,
			arg0,
			arg1,
			arg2,
			0,
			stackAddress,
			stackSize,
			reason,
			out returnValue,
			out error);
	}

	public bool TryCallGuestFunction(
		CpuContext callerContext,
		ulong entryPoint,
		ulong arg0,
		ulong arg1,
		ulong arg2,
		ulong arg3,
		ulong stackAddress,
		ulong stackSize,
		string reason,
		out ulong returnValue,
		out string? error)
	{
		returnValue = 0;
		error = null;
		if (_forcedGuestExit)
		{
			error = "guest execution is shutting down";
			return false;
		}
		if (entryPoint < 65536)
		{
			error = $"invalid guest callback entry=0x{entryPoint:X16}";
			return false;
		}
		if (!TryGetVirtualMemory(callerContext, out var virtualMemory))
		{
			error = "caller context memory is not backed by IVirtualMemory";
			return false;
		}

		ulong callbackStackBase;
		ulong callbackStackSize;
		var usesCachedCallbackStack = false;
		if (stackAddress != 0 && stackSize >= 0x100)
		{
			if (!SharpEmu.HLE.GuestMemory.GuestAddressWindow.TryGetStackTop(stackAddress, stackSize, out var callbackStackTop))
			{
				error = $"guest callback stack 0x{stackAddress:X}+0x{stackSize:X} is not contiguous on this host";
				return false;
			}
			callbackStackBase = callbackStackTop - stackSize;
			callbackStackSize = stackSize;
		}
		else
		{
			var callbackDepth = _nestedGuestCallbackDepth;
			_nestedGuestCallbackStacks ??= [];
			if (callbackDepth < _nestedGuestCallbackStacks.Count &&
				ReferenceEquals(_nestedGuestCallbackStacks[callbackDepth].Memory, virtualMemory))
			{
				callbackStackBase = _nestedGuestCallbackStacks[callbackDepth].Base;
			}
			else
			{
				if (!TryTakeReusableNestedCallbackStack(virtualMemory, out callbackStackBase) &&
					!TryMapGuestThreadRegion(
						virtualMemory,
						GuestThreadStackBaseAddress,
						GuestThreadStackSize,
						ProgramHeaderFlags.Read | ProgramHeaderFlags.Write,
						out callbackStackBase,
						out error))
				{
					return false;
				}

				if (callbackDepth < _nestedGuestCallbackStacks.Count)
				{
					_nestedGuestCallbackStacks[callbackDepth] = (virtualMemory, callbackStackBase);
				}
				else
				{
					_nestedGuestCallbackStacks.Add((virtualMemory, callbackStackBase));
				}
			}

			usesCachedCallbackStack = true;
			callbackStackSize = GuestThreadStackSize;
		}

		var trackedMemory = new TrackedCpuMemory(virtualMemory);
		var fallbackTlsBase = unchecked((ulong)_tlsBaseAddress);
		var context = new CpuContext(trackedMemory, callerContext.TargetGeneration)
		{
			Rip = entryPoint,
			Rflags = 0x202,
			FsBase = callerContext.FsBase != 0 ? callerContext.FsBase : fallbackTlsBase,
			GsBase = callerContext.GsBase != 0 ? callerContext.GsBase : fallbackTlsBase,
		};
		context[CpuRegister.Rsp] = AlignDown(callbackStackBase + callbackStackSize, 16) - sizeof(ulong);
		context[CpuRegister.Rdi] = arg0;
		context[CpuRegister.Rsi] = arg1;
		context[CpuRegister.Rdx] = arg2;
		context[CpuRegister.Rcx] = arg3;
		context[CpuRegister.R8] = 0;
		context[CpuRegister.R9] = 0;
		if (!InitializeGuestThreadFrame(context))
		{
			error = "failed to initialize guest callback stack";
			return false;
		}
		if (usesCachedCallbackStack)
		{
			_nestedGuestCallbackDepth++;
		}

		var previousLastError = LastError;
		try
		{
			LastError = null;
			var exitReason = ExecuteGuestThreadEntry(context, entryPoint, reason, out var callbackReason);
			if (exitReason == GuestNativeCallExitReason.Blocked &&
				!ResumeBlockedNestedGuestCallback(context, reason, ref exitReason, ref callbackReason))
			{
				error = callbackReason ?? LastError ?? "guest callback could not resume after blocking";
				return false;
			}
			if (exitReason is GuestNativeCallExitReason.Exception or GuestNativeCallExitReason.ForcedExit)
			{
				error = callbackReason ?? LastError ?? "guest callback failed";
				return false;
			}

			returnValue = context[CpuRegister.Rax];
			return true;
		}
		finally
		{
			if (usesCachedCallbackStack)
			{
				_nestedGuestCallbackDepth--;
			}
			LastError = previousLastError;
		}
	}

	/// <summary>
	/// Completes a nested guest callback which blocked in an HLE import. The
	/// outer guest entry is still executing managed HLE code, so returning a
	/// successful callback result here would abandon the callback continuation
	/// and let a noreturn operation such as pthread_exit unwind through live
	/// libc cleanup state. Temporarily expose the owning guest thread as blocked,
	/// let the normal scheduler wake it, and resume the callback continuation on
	/// this executor until it either returns or fails.
	/// </summary>
	private bool ResumeBlockedNestedGuestCallback(
		CpuContext callbackContext,
		string reason,
		ref GuestNativeCallExitReason exitReason,
		ref string? callbackReason)
	{
		var guestThreadHandle = GuestThreadExecution.CurrentGuestThreadHandle;
		if (guestThreadHandle == 0)
		{
			callbackReason = $"nested guest callback '{reason}' blocked without a schedulable guest thread";
			exitReason = GuestNativeCallExitReason.Exception;
			return false;
		}

		while (exitReason == GuestNativeCallExitReason.Blocked && !ActiveForcedGuestExit)
		{
			GuestThreadState? owner;
			lock (_guestThreadGate)
			{
				if (!_guestThreads.TryGetValue(guestThreadHandle, out owner) ||
					!owner.HasBlockedContinuation)
				{
					callbackReason =
						$"nested guest callback '{reason}' blocked without a captured continuation";
					exitReason = GuestNativeCallExitReason.Exception;
					return false;
				}

				owner.State = GuestThreadRunState.Blocked;
				owner.BlockReason = callbackReason ?? reason;
				RecordGuestThreadFlow(owner, GuestThreadFlowProfile.EventKind.Blocked, owner.BlockReason);
				if (owner.BlockWaiter is not null && owner.BlockWaiter.TryWake())
				{
					owner.State = GuestThreadRunState.Ready;
					owner.BlockReason = null;
					owner.BlockDeadlineTimestamp = 0;
					RecordGuestThreadFlow(owner, GuestThreadFlowProfile.EventKind.Ready);
				}
			}
			if (_logGuestThreads)
			{
				Console.Error.WriteLine(
					$"[LOADER][INFO] nested_callback.block name='{owner!.Name}' callback='{reason}' " +
					$"wake={owner.BlockWakeKey ?? "none"} continuation=0x{owner.BlockedContinuation.Rip:X16}");
			}

			GuestCpuContinuation continuation = default;
			IGuestThreadBlockWaiter? blockWaiter = null;
			while (!ActiveForcedGuestExit)
			{
				var ready = false;
				lock (_guestThreadGate)
				{
					if (!_guestThreads.TryGetValue(guestThreadHandle, out owner))
					{
						callbackReason =
							$"nested guest callback '{reason}' lost its owning guest thread";
						exitReason = GuestNativeCallExitReason.Exception;
						return false;
					}

					if (owner.State == GuestThreadRunState.Ready && owner.HasBlockedContinuation)
					{
						continuation = owner.BlockedContinuation;
						owner.BlockedContinuation = default;
						owner.HasBlockedContinuation = false;
						owner.BlockWakeKey = null;
						blockWaiter = owner.BlockWaiter;
						owner.BlockWaiter = null;
						owner.BlockDeadlineTimestamp = 0;
						owner.BlockReason = null;
						owner.State = GuestThreadRunState.Running;
						CancelBlockDeadlineTimerLocked(owner);
						RecordGuestThreadFlow(owner, GuestThreadFlowProfile.EventKind.CallbackResumed);
						ready = true;
					}
					else
					{
						// Every ready transition pulses this gate; the bound only re-checks forced exit.
						Monitor.Wait(_guestThreadGate, 100);
					}
				}

				if (ready)
				{
					break;
				}
			}

			if (ActiveForcedGuestExit)
			{
				callbackReason = LastError ?? $"nested guest callback '{reason}' was forced to exit";
				exitReason = GuestNativeCallExitReason.ForcedExit;
				return false;
			}

			if (blockWaiter is not null)
			{
				continuation = continuation with { Rax = unchecked((ulong)(long)blockWaiter.Resume()) };
			}
			if (_logGuestThreads)
			{
				Console.Error.WriteLine(
					$"[LOADER][INFO] nested_callback.resume thread=0x{guestThreadHandle:X16} callback='{reason}' " +
					$"continuation=0x{continuation.Rip:X16}");
			}

			exitReason = ExecuteBlockedGuestThreadContinuation(
				callbackContext,
				continuation,
				reason,
				out callbackReason);
		}

		if (exitReason == GuestNativeCallExitReason.Blocked && ActiveForcedGuestExit)
		{
			callbackReason = LastError ?? $"nested guest callback '{reason}' was forced to exit";
			exitReason = GuestNativeCallExitReason.ForcedExit;
		}

		return exitReason == GuestNativeCallExitReason.Returned;
	}

	public bool TryCallGuestContinuation(
		CpuContext callerContext,
		GuestCpuContinuation continuation,
		string reason,
		out string? error)
	{
		error = null;
		if (_forcedGuestExit)
		{
			error = "guest execution is shutting down";
			return false;
		}
		if (continuation.Rip < 65536 || continuation.Rsp == 0)
		{
			error = $"invalid guest continuation rip=0x{continuation.Rip:X16} rsp=0x{continuation.Rsp:X16}";
			return false;
		}
		if (!TryGetVirtualMemory(callerContext, out var virtualMemory))
		{
			error = "caller context memory is not backed by IVirtualMemory";
			return false;
		}

		var trackedMemory = new TrackedCpuMemory(virtualMemory);
		var fallbackTlsBase = unchecked((ulong)_tlsBaseAddress);
		var context = new CpuContext(trackedMemory, callerContext.TargetGeneration)
		{
			Rip = continuation.Rip,
			Rflags = continuation.Rflags == 0 ? 0x202UL : continuation.Rflags,
			FsBase = callerContext.FsBase != 0 ? callerContext.FsBase : (continuation.FsBase != 0 ? continuation.FsBase : fallbackTlsBase),
			GsBase = callerContext.GsBase != 0 ? callerContext.GsBase : (continuation.GsBase != 0 ? continuation.GsBase : fallbackTlsBase),
			FpuControlWord = continuation.FpuControlWord == 0 ? (ushort)0x037F : continuation.FpuControlWord,
			Mxcsr = continuation.Mxcsr == 0 ? CpuContext.InitialMxcsr : continuation.Mxcsr,
		};

		context[CpuRegister.Rax] = continuation.Rax;
		context[CpuRegister.Rcx] = continuation.Rcx;
		context[CpuRegister.Rdx] = continuation.Rdx;
		context[CpuRegister.Rbx] = continuation.Rbx;
		context[CpuRegister.Rbp] = continuation.Rbp;
		context[CpuRegister.Rsi] = continuation.Rsi;
		context[CpuRegister.Rdi] = continuation.Rdi;
		context[CpuRegister.R8] = continuation.R8;
		context[CpuRegister.R9] = continuation.R9;
		context[CpuRegister.R10] = continuation.R10;
		context[CpuRegister.R11] = continuation.R11;
		context[CpuRegister.R12] = continuation.R12;
		context[CpuRegister.R13] = continuation.R13;
		context[CpuRegister.R14] = continuation.R14;
		context[CpuRegister.R15] = continuation.R15;
		context[CpuRegister.Rsp] = continuation.Rsp;

		var exitReason = GuestNativeCallExitReason.Exception;
		string? callbackReason = null;
		string? callbackLastError = null;
		Exception? callbackException = null;
		var currentGuestThreadHandle = GuestThreadExecution.CurrentGuestThreadHandle;
		var currentFiberAddress = GuestThreadExecution.CurrentFiberAddress;
		var currentGuestThreadState = _activeGuestThreadState;

		void RunContinuation()
		{
			var restoreGuestThread = currentGuestThreadHandle != 0 &&
				GuestThreadExecution.CurrentGuestThreadHandle != currentGuestThreadHandle;
			var previousGuestThreadHandle = restoreGuestThread
				? GuestThreadExecution.EnterGuestThread(currentGuestThreadHandle)
				: 0UL;
			var restoreFiber = currentFiberAddress != 0 &&
				GuestThreadExecution.CurrentFiberAddress != currentFiberAddress;
			var previousFiberAddress = restoreFiber
				? GuestThreadExecution.EnterFiber(currentFiberAddress)
				: 0UL;
			var previousGuestThreadState = _activeGuestThreadState;
			_activeGuestThreadState = currentGuestThreadState;
			var previousLastError = LastError;
			try
			{
				if (_logGuestContext)
				{
					TraceGuestContext(
						$"continuation-enter reason={reason} managed={Environment.CurrentManagedThreadId} guest=0x{GuestThreadExecution.CurrentGuestThreadHandle:X16} fiber=0x{GuestThreadExecution.CurrentFiberAddress:X16} captured_guest=0x{currentGuestThreadHandle:X16} captured_fiber=0x{currentFiberAddress:X16} restore_guest={restoreGuestThread} restore_fiber={restoreFiber}");
				}
				LastError = null;
				exitReason = ExecuteGuestContinuationEntry(
					context,
					continuation.Rip,
					continuation.ReturnSlotAddress,
					reason,
					out callbackReason);
				callbackLastError = LastError;
			}
			catch (Exception ex)
			{
				callbackException = ex;
				callbackReason = ex.GetType().Name + ": " + ex.Message;
				exitReason = GuestNativeCallExitReason.Exception;
			}
			finally
			{
				_activeGuestThreadState = previousGuestThreadState;
				if (_logGuestContext)
				{
					TraceGuestContext(
						$"continuation-exit reason={reason} managed={Environment.CurrentManagedThreadId} guest=0x{GuestThreadExecution.CurrentGuestThreadHandle:X16} fiber=0x{GuestThreadExecution.CurrentFiberAddress:X16} exit={exitReason}");
				}
				LastError = previousLastError;
				if (restoreFiber)
				{
					GuestThreadExecution.RestoreFiber(previousFiberAddress);
				}
				if (restoreGuestThread)
				{
					GuestThreadExecution.RestoreGuestThread(previousGuestThreadHandle);
				}
			}
		}

		if (currentGuestThreadHandle != 0)
		{
			GuestContinuationRunner? runner;
			using (LockGate("TryCallGuestContinuation"))
			{
				if (_guestThreads.TryGetValue(currentGuestThreadHandle, out var guestThread))
				{
					runner = guestThread.ContinuationRunner ??= new GuestContinuationRunner(
						currentGuestThreadHandle,
						SharpEmu.HLE.Host.GuestThreadQosPolicy.ClassForGuestThread(guestThread.Name, guestThread.Priority),
						MapGuestThreadPriority(guestThread.Priority));
				}
				else
				{
					runner = null;
				}
			}

			if (runner is not null && !runner.IsCurrentThread)
			{
				runner.Run(RunContinuation);
			}
			else if (runner is not null)
			{
				if (_logGuestContext)
				{
					TraceGuestContext(
						$"continuation-inline reason={reason} managed={Environment.CurrentManagedThreadId} guest=0x{currentGuestThreadHandle:X16} fiber=0x{currentFiberAddress:X16}");
				}
				RunContinuation();
			}
			else
			{
				RunContinuationOnTemporaryThread(currentGuestThreadHandle, RunContinuation);
			}
		}
		else
		{
			RunContinuation();
		}

		if (callbackException is not null)
		{
			error = callbackReason ?? callbackException.Message;
			return false;
		}

		if (exitReason is GuestNativeCallExitReason.Exception or GuestNativeCallExitReason.ForcedExit)
		{
			error = callbackReason ?? callbackLastError ?? "guest continuation failed";
			return false;
		}

		return true;
	}

	public bool TryRaiseGuestException(
		CpuContext callerContext,
		ulong threadHandle,
		ulong handler,
		int exceptionType,
		out string? error)
	{
		return TryRaiseGuestException(
			callerContext,
			threadHandle,
			handler,
			exceptionType,
			GuestExceptionHandlerArguments.Signal,
			out error);
	}

	public bool TryRaiseGuestException(
		CpuContext callerContext,
		ulong threadHandle,
		ulong handler,
		int exceptionType,
		GuestExceptionHandlerArguments arguments,
		out string? error)
	{
		error = null;
		var logGuestExceptions = string.Equals(
			Environment.GetEnvironmentVariable("SHARPEMU_LOG_GUEST_EXCEPTIONS"),
			"1",
			StringComparison.Ordinal);
		if (threadHandle == 0 || handler < 65536 || exceptionType is < 0 or >= 128)
		{
			error = "invalid guest exception delivery request";
			return false;
		}

		GuestThreadState target;
		GuestThreadRunState savedState;
		bool savedExecutorActive;
		string? savedBlockReason;
		bool savedHasBlockedContinuation;
		GuestCpuContinuation savedBlockedContinuation;
		string? savedBlockWakeKey;
		IGuestThreadBlockWaiter? savedBlockWaiter;
		long savedBlockDeadlineTimestamp;
		long savedDeadlineClockGeneration;
		ulong exceptionStackBase;
		lock (_guestThreadGate)
		{
			if (!_guestThreads.TryGetValue(threadHandle, out target!))
			{
				if (!_externalGuestThreads.TryGetValue(threadHandle, out var external))
				{
					error = $"unknown guest exception target 0x{threadHandle:X16}";
					return false;
				}

				if (external.ExceptionStackBase == 0)
				{
					string? mapError = null;
					if (!TryGetVirtualMemory(external.Context, out var virtualMemory) ||
						!TryMapGuestThreadRegion(
							virtualMemory,
							GuestThreadStackBaseAddress,
							GuestThreadStackSize,
							ProgramHeaderFlags.Read | ProgramHeaderFlags.Write,
							out var stackBase,
							out mapError))
					{
						error = mapError ?? "external guest context has no virtual memory";
						return false;
					}

					external.ExceptionStackBase = stackBase;
				}

				if (_pendingGuestExceptions.ContainsKey(threadHandle))
				{
					return true;
				}
				if (_activeGuestExceptionDeliveries.Contains(threadHandle))
				{
					// Preserve one signal raised while the previous handler is
					// unwinding. Unity can begin its next stop-the-world cycle in
					// that window; treating the new raise as part of the old delivery
					// strands the collector waiting for an acknowledgement.
					QueuePendingGuestExceptionLocked(threadHandle, new PendingGuestException(
						handler,
						exceptionType,
						external.ExceptionStackBase,
						arguments));
					return true;
				}

				// A primary/external executor is already running guest code on its
				// own host thread. Running its signal handler concurrently on a new
				// managed thread corrupts the worker's control state. Queue the
				// request and let that exact executor consume it at its next HLE
				// boundary, where the original guest thread is safely paused.
				QueuePendingGuestExceptionLocked(threadHandle, new PendingGuestException(
					handler,
					exceptionType,
					external.ExceptionStackBase,
					arguments));
				if (logGuestExceptions)
				{
					Console.Error.WriteLine(
						$"[LOADER][TRACE] guest_exception.queued " +
						$"target=0x{threadHandle:X16} type=0x{exceptionType:X2} mode=external");
				}
				return true;
			}

			if (target.State is GuestThreadRunState.Exited or GuestThreadRunState.Faulted or GuestThreadRunState.Parked)
			{
				error = $"guest exception target 0x{threadHandle:X16} is no longer running";
				return false;
			}

			if (target.ExceptionStackBase == 0)
			{
				string? mapError = null;
				if (!TryGetVirtualMemory(target.Context, out var virtualMemory) ||
					!TryMapGuestThreadRegion(
						virtualMemory,
						GuestThreadStackBaseAddress,
						GuestThreadStackSize,
						ProgramHeaderFlags.Read | ProgramHeaderFlags.Write,
						out var mappedExceptionStack,
						out mapError))
				{
					error = mapError ?? "guest thread context has no virtual memory";
					return false;
				}

				target.ExceptionStackBase = mappedExceptionStack;
			}
			exceptionStackBase = target.ExceptionStackBase;

			if (target.State != GuestThreadRunState.Blocked || target.ExecutorActive)
			{
				if (_pendingGuestExceptions.ContainsKey(threadHandle) ||
					_activeGuestExceptionDeliveries.Contains(threadHandle))
				{
					return true;
				}
				if (target.ExceptionDeliveryActive)
				{
					QueuePendingGuestExceptionLocked(threadHandle, new PendingGuestException(
						handler,
						exceptionType,
						exceptionStackBase,
						arguments));
					return true;
				}

				QueuePendingGuestExceptionLocked(threadHandle, new PendingGuestException(
					handler,
					exceptionType,
					exceptionStackBase,
					arguments));
				if (logGuestExceptions)
				{
					Console.Error.WriteLine(
						$"[LOADER][TRACE] guest_exception.queued " +
						$"target=0x{threadHandle:X16} type=0x{exceptionType:X2} " +
						$"mode=scheduled state={target.State} executor={target.ExecutorActive}");
				}
				return true;
			}

			// A parked cooperative thread has no active executor, so its saved
			// continuation can be handled immediately on a temporary executor.
			if (target.ExceptionDeliveryActive)
			{
				return true;
			}

			savedState = target.State;
			savedExecutorActive = target.ExecutorActive;
			savedBlockReason = target.BlockReason;
			savedHasBlockedContinuation = target.HasBlockedContinuation;
			savedBlockedContinuation = target.BlockedContinuation;
			savedBlockWakeKey = target.BlockWakeKey;
			savedBlockWaiter = target.BlockWaiter;
			savedBlockDeadlineTimestamp = target.BlockDeadlineTimestamp;
			savedDeadlineClockGeneration = target.DeadlineClockGeneration;

			target.State = GuestThreadRunState.Running;
			target.ExecutorActive = true;
			target.ExceptionDeliveryActive = true;
			target.BlockReason = null;
			target.HasBlockedContinuation = false;
			target.BlockedContinuation = default;
			target.BlockWakeKey = null;
			target.BlockWaiter = null;
			target.BlockDeadlineTimestamp = 0;
		}

		const ulong exceptionContextSize = 0x500;
		const ulong callbackStackOffset = 0x1000;
		const ulong callbackStackSize = 0xF000;
		var exceptionContextAddress = exceptionStackBase + 0x100;
		var guestExceptionCallback = 0UL;
		if (handler >= 0x210)
		{
			_ = target.Context.TryReadUInt64(handler - 0x210 + 0xC020, out guestExceptionCallback);
		}
		if (!TryWriteGuestExceptionContext(
				target.Context,
				exceptionContextAddress,
				savedHasBlockedContinuation ? savedBlockedContinuation : default,
				exceptionContextSize))
		{
			lock (_guestThreadGate)
			{
				RestoreInterruptedGuestThread();
			}
			error = "failed to write guest exception context";
			return false;
		}

		if (logGuestExceptions)
		{
			Console.Error.WriteLine(
				$"[LOADER][TRACE] guest_exception.delivery_enter " +
				$"target=0x{threadHandle:X16} type=0x{exceptionType:X2} mode=parked " +
				$"rip=0x{savedBlockedContinuation.Rip:X16} rsp=0x{savedBlockedContinuation.Rsp:X16} " +
				$"rbp=0x{savedBlockedContinuation.Rbp:X16} rbx=0x{savedBlockedContinuation.Rbx:X16} " +
				$"r12=0x{savedBlockedContinuation.R12:X16} r13=0x{savedBlockedContinuation.R13:X16} " +
				$"r14=0x{savedBlockedContinuation.R14:X16} r15=0x{savedBlockedContinuation.R15:X16} " +
				$"stack=0x{exceptionStackBase:X16} callback=0x{guestExceptionCallback:X16}");
		}

		void RestoreInterruptedGuestThread()
		{
			target.State = savedState;
			target.ExecutorActive = savedExecutorActive;
			target.ExceptionDeliveryActive = false;
			target.BlockReason = savedBlockReason;
			target.HasBlockedContinuation = savedHasBlockedContinuation;
			target.BlockedContinuation = savedBlockedContinuation;
			target.BlockWakeKey = savedBlockWakeKey;
			target.BlockWaiter = savedBlockWaiter;
			target.BlockDeadlineTimestamp = savedBlockDeadlineTimestamp;
			target.DeadlineClockGeneration = savedDeadlineClockGeneration;
			NotifyRestoredDeadlineLocked(target);

			// A condition/event wake can arrive while the parked thread is
			// temporarily marked Running for signal delivery. WakeBlockedThreads
			// cannot claim it in that state, so re-check the restored wait before
			// releasing scheduler ownership. Without this handoff a completed
			// pthread wait remains parked forever after a GC suspension races it.
			if (target.State == GuestThreadRunState.Blocked &&
				target.HasBlockedContinuation &&
				target.BlockWaiter is not null &&
				target.BlockWaiter.TryWake())
			{
				target.State = GuestThreadRunState.Ready;
				target.BlockReason = null;
				target.BlockDeadlineTimestamp = 0;
				CancelBlockDeadlineTimerLocked(target);
				EnqueueReadyGuestThreadLocked(target);
			}
			else if (target.State == GuestThreadRunState.Blocked &&
				target.HasBlockedContinuation &&
				target.BlockDeadlineTimestamp != 0)
			{
				// The deadline timer may have fired while delivery held the thread.
				ArmBlockDeadlineTimerLocked(target);
			}
		}

		void DeliverException()
		{
			var previousGuestThreadHandle = GuestThreadExecution.EnterGuestThread(threadHandle);
			var previousGuestThreadState = _activeGuestThreadState;
			_activeGuestThreadState = target;
			var deliverySucceeded = false;
			string? deliveryError = null;
			var deliveryStarted = Stopwatch.GetTimestamp();
			try
			{
				ResolveGuestExceptionHandlerArguments(
					target.Context,
					arguments,
					exceptionType,
					exceptionContextAddress,
					out var handlerArg0,
					out var handlerArg1);
				deliverySucceeded = TryCallGuestFunction(
						target.Context,
						handler,
						handlerArg0,
						handlerArg1,
						exceptionStackBase + callbackStackOffset,
						callbackStackSize,
						$"kernel exception 0x{exceptionType:X2}",
						out deliveryError);
				if (!deliverySucceeded)
				{
					Console.Error.WriteLine(
						$"[LOADER][ERROR] Guest exception delivery failed: " +
						$"target=0x{threadHandle:X16} type=0x{exceptionType:X2} " +
						$"error={deliveryError ?? "unknown"}");
				}
			}
			finally
			{
				PendingGuestException? followUp = null;
				if (logGuestExceptions)
				{
					var recordAddress = FindGuestExceptionThreadRecord(
						target.Context,
						guestExceptionCallback,
						threadHandle);
					var recordedStack = 0UL;
					var registeredStackBound = 0UL;
					if (recordAddress != 0)
					{
						_ = target.Context.TryReadUInt64(recordAddress + 0x100, out registeredStackBound);
						_ = target.Context.TryReadUInt64(recordAddress + 0x18, out recordedStack);
					}
					Console.Error.WriteLine(
						$"[LOADER][TRACE] guest_exception.delivery_exit " +
						$"target=0x{threadHandle:X16} type=0x{exceptionType:X2} " +
						$"success={deliverySucceeded} error={deliveryError ?? "none"} " +
						$"elapsed_ms={Stopwatch.GetElapsedTime(deliveryStarted).TotalMilliseconds:F3} " +
						$"record=0x{recordAddress:X16} stack_bound=0x{registeredStackBound:X16} " +
						$"recorded_rsp=0x{recordedStack:X16}");
				}
				_activeGuestThreadState = previousGuestThreadState;
				GuestThreadExecution.RestoreGuestThread(previousGuestThreadHandle);
				lock (_guestThreadGate)
				{
					RestoreInterruptedGuestThread();
					if (target.State == GuestThreadRunState.Blocked &&
						!target.ExecutorActive &&
						TryRemovePendingGuestExceptionLocked(threadHandle, out var queued))
					{
						followUp = queued;
					}
				}
				if (followUp is { } pendingFollowUp &&
					!TryRaiseGuestException(
						target.Context,
						threadHandle,
						pendingFollowUp.Handler,
						pendingFollowUp.ExceptionType,
						pendingFollowUp.Arguments,
						out var followUpError))
				{
					Console.Error.WriteLine(
						$"[LOADER][ERROR] Guest exception follow-up delivery failed: " +
						$"target=0x{threadHandle:X16} type=0x{pendingFollowUp.ExceptionType:X2} " +
						$"error={followUpError ?? "unknown"}");
				}
			}
		}

		// A real sceKernelRaiseException interrupts the target pthread and runs
		// its signal handler on that same native thread.  Parked cooperative
		// guest threads have no active call frame to interrupt, but their
		// persistent execution runner is idle and preserves the native-thread
		// identity/TLS that Unity's stop-the-world collector registered.  Using
		// an unrelated temporary host thread makes the suspension acknowledge
		// appear valid while publishing roots from the wrong native execution
		// context, which lets live IL2CPP delegates be reclaimed.
		GuestExecutionRunner deliveryRunner;
		lock (_guestThreadGate)
		{
			deliveryRunner = target.ExecutionRunner ??= new GuestExecutionRunner(
				target.ThreadHandle,
				target.Name,
				MapGuestThreadPriority(target.Priority),
				target.Priority);
		}
		deliveryRunner.Schedule(DeliverException);
		return true;
	}

	private static ulong FindGuestExceptionThreadRecord(
		CpuContext context,
		ulong callback,
		ulong threadHandle)
	{
		if (callback < 65536)
		{
			return 0;
		}

		// Unity's suspend callback uses a 256-bucket table at this fixed
		// image-relative offset from the callback entry. Each node stores the
		// pthread handle at +0x08 and the next pointer at +0x00.
		var tableAddress = callback + 0x102E8B0;
		for (var bucket = 0; bucket < 256; bucket++)
		{
			if (!context.TryReadUInt64(tableAddress + unchecked((ulong)bucket * 8), out var node))
			{
				return 0;
			}

			for (var depth = 0; node >= 65536 && depth < 1024; depth++)
			{
				if (!context.TryReadUInt64(node + 0x08, out var registeredThread))
				{
					break;
				}
				if (registeredThread == threadHandle)
				{
					return node;
				}
				if (!context.TryReadUInt64(node, out node))
				{
					break;
				}
			}
		}

		return 0;
	}

	public void DeliverPendingGuestExceptionIfReady(CpuContext context)
	{
		if (HasPendingGuestExceptionForCurrentThread() &&
			GuestThreadExecution.TryGetCurrentImportCallFrame(out var frame) &&
			frame.ResumeRsp >= 104 && frame.ReturnRip >= 65536)
		{
			DeliverPendingGuestExceptionAtSafePoint(
				context,
				CaptureImportBoundaryContinuation(context, (nint)(frame.ResumeRsp - 104), frame.ReturnRip));
		}
	}

	private void DeliverPendingGuestExceptionAtSafePoint(
		CpuContext currentContext,
		GuestCpuContinuation interruptedContinuation)
	{
		if (Volatile.Read(ref _pendingGuestExceptionCount) == 0)
		{
			return;
		}

		// Keep the signal in the queue until the executor saves the pending wait.
		// This prevents the signal callback from using the interrupted thread's wait.
		if (GuestThreadExecution.HasPendingCurrentThreadBlock)
		{
			return;
		}

		var threadHandle = GuestThreadExecution.CurrentGuestThreadHandle;
		if (threadHandle == 0)
		{
			threadHandle = _currentExternalGuestThreadHandle;
		}
		PendingGuestException pending;
		lock (_guestThreadGate)
		{
			if (threadHandle == 0)
			{
				return;
			}

			if (!TryRemovePendingGuestExceptionLocked(threadHandle, out pending))
			{
				return;
			}

			_activeGuestExceptionDeliveries.Add(threadHandle);
		}

		const ulong exceptionContextSize = 0x500;
		const ulong callbackStackOffset = 0x1000;
		const ulong callbackStackSize = 0xF000;
		var exceptionContextAddress = pending.ExceptionStackBase + 0x100;
		try
		{
			if (!TryWriteGuestExceptionContext(
					currentContext,
					exceptionContextAddress,
					interruptedContinuation,
					exceptionContextSize))
			{
				Console.Error.WriteLine(
					$"[LOADER][ERROR] Guest exception safe-point context write failed: " +
					$"target=0x{threadHandle:X16} type=0x{pending.ExceptionType:X2}");
				return;
			}

			if (string.Equals(
					Environment.GetEnvironmentVariable("SHARPEMU_LOG_GUEST_EXCEPTIONS"),
					"1",
					StringComparison.Ordinal))
			{
				Console.Error.WriteLine(
					$"[LOADER][TRACE] guest_exception.safe_point_enter " +
					$"target=0x{threadHandle:X16} type=0x{pending.ExceptionType:X2} " +
					$"rip=0x{interruptedContinuation.Rip:X16}");
			}

			// The outer import that led here may already have a pending block
			// request stashed (e.g. it just registered a cooperative semaphore
			// wait and hasn't been consumed yet by TryDispatchLeafImport). The
			// handler below runs its own imports on this same native thread,
			// sharing that same ThreadStatic slot -- without suspending the
			// outer request first, an unrelated inner import can consume or
			// clobber it, silently misattributing the outer wait's block to
			// the wrong import and leaking its waiter registration forever.
			var outerPendingBlock = GuestThreadExecution.SuspendPendingBlock();
			try
			{
				ResolveGuestExceptionHandlerArguments(
					currentContext,
					pending.Arguments,
					pending.ExceptionType,
					exceptionContextAddress,
					out var handlerArg0,
					out var handlerArg1);
				if (!TryCallGuestFunction(
						currentContext,
						pending.Handler,
						handlerArg0,
						handlerArg1,
						pending.ExceptionStackBase + callbackStackOffset,
						callbackStackSize,
						$"kernel exception 0x{pending.ExceptionType:X2} safe point",
						out var callbackError))
				{
					Console.Error.WriteLine(
						$"[LOADER][ERROR] Guest exception safe-point delivery failed: " +
						$"target=0x{threadHandle:X16} type=0x{pending.ExceptionType:X2} " +
						$"error={callbackError ?? "unknown"}");
				}
			}
			finally
			{
				GuestThreadExecution.RestorePendingBlock(outerPendingBlock);
			}
		}
		finally
		{
			lock (_guestThreadGate)
			{
				_activeGuestExceptionDeliveries.Remove(threadHandle);
			}
		}
	}

	// A Unity GC suspend callback takes (mcontext, interrupted rsp), where the signal
	// convention takes (type, mcontext). The rsp is read back from the context the
	// writer just filled in, so both paths agree on the interrupted stack pointer.
	internal static void ResolveGuestExceptionHandlerArguments(
		CpuContext context,
		GuestExceptionHandlerArguments arguments,
		int exceptionType,
		ulong exceptionContextAddress,
		out ulong arg0,
		out ulong arg1)
	{
		if (arguments == GuestExceptionHandlerArguments.UnityGcSuspend)
		{
			_ = context.TryReadUInt64(exceptionContextAddress + 0xB8, out var interruptedRsp);
			arg0 = exceptionContextAddress;
			arg1 = interruptedRsp;
			return;
		}

		arg0 = unchecked((ulong)exceptionType);
		arg1 = exceptionContextAddress;
	}

	private void QueuePendingGuestExceptionLocked(
		ulong threadHandle,
		PendingGuestException pending)
	{
		_pendingGuestExceptions[threadHandle] = pending;
		Volatile.Write(ref _pendingGuestExceptionCount, _pendingGuestExceptions.Count);
		// Host-thread waits sleep on their own events; wake them to deliver at a safe point.
		SharpEmu.Libs.Threading.GuestWait.InterruptHostWaiters();
	}

	private bool TryRemovePendingGuestExceptionLocked(
		ulong threadHandle,
		out PendingGuestException pending)
	{
		if (!_pendingGuestExceptions.Remove(threadHandle, out pending))
		{
			return false;
		}

		Volatile.Write(ref _pendingGuestExceptionCount, _pendingGuestExceptions.Count);
		return true;
	}

	internal static bool TryWriteGuestExceptionContext(
		CpuContext context,
		ulong address,
		GuestCpuContinuation continuation,
		ulong size)
	{
		var bytes = new byte[checked((int)size)];
		void Write64(int offset, ulong value) =>
			BinaryPrimitives.WriteUInt64LittleEndian(bytes.AsSpan(offset, sizeof(ulong)), value);

		var hasContinuation = continuation.Rip >= 65536 && continuation.Rsp != 0;
		const int mcontext = 0;
		Write64(mcontext + 0x08, hasContinuation ? continuation.Rdi : context[CpuRegister.Rdi]);
		Write64(mcontext + 0x10, hasContinuation ? continuation.Rsi : context[CpuRegister.Rsi]);
		Write64(mcontext + 0x18, hasContinuation ? continuation.Rdx : context[CpuRegister.Rdx]);
		Write64(mcontext + 0x20, hasContinuation ? continuation.Rcx : context[CpuRegister.Rcx]);
		Write64(mcontext + 0x28, hasContinuation ? continuation.R8 : context[CpuRegister.R8]);
		Write64(mcontext + 0x30, hasContinuation ? continuation.R9 : context[CpuRegister.R9]);
		Write64(mcontext + 0x38, hasContinuation ? continuation.Rax : context[CpuRegister.Rax]);
		Write64(mcontext + 0x40, hasContinuation ? continuation.Rbx : context[CpuRegister.Rbx]);
		Write64(mcontext + 0x48, hasContinuation ? continuation.Rbp : context[CpuRegister.Rbp]);
		Write64(mcontext + 0x50, hasContinuation ? continuation.R10 : context[CpuRegister.R10]);
		Write64(mcontext + 0x58, hasContinuation ? continuation.R11 : context[CpuRegister.R11]);
		Write64(mcontext + 0x60, hasContinuation ? continuation.R12 : context[CpuRegister.R12]);
		Write64(mcontext + 0x68, hasContinuation ? continuation.R13 : context[CpuRegister.R13]);
		Write64(mcontext + 0x70, hasContinuation ? continuation.R14 : context[CpuRegister.R14]);
		Write64(mcontext + 0x78, hasContinuation ? continuation.R15 : context[CpuRegister.R15]);
		var rip = hasContinuation ? continuation.Rip : context.Rip;
		var rsp = hasContinuation ? continuation.Rsp : context[CpuRegister.Rsp];
		Write64(mcontext + 0xA0, rip);
		Write64(mcontext + 0xB0, hasContinuation ? continuation.Rflags : context.Rflags);
		Write64(mcontext + 0xB8, rsp);
		Write64(mcontext + 0xC8, 0x480); // sizeof(Orbis mcontext_t)
		Write64(mcontext + 0xF8, rsp);
		Write64(mcontext + 0x440, hasContinuation ? continuation.FsBase : context.FsBase);
		Write64(mcontext + 0x448, hasContinuation ? continuation.GsBase : context.GsBase);
		return context.Memory.TryWrite(address, bytes);
	}

	private void TraceGuestContext(string message)
	{
		if (_logGuestContext)
		{
			Console.Error.WriteLine($"[LOADER][TRACE] guest_context.{message}");
		}
	}

	private static void RunContinuationOnTemporaryThread(ulong guestThreadHandle, Action continuation)
	{
		// The program's main thread waits here meanwhile, at the class of a guest thread with the usual default priority.
		var continuationThread = SharpEmu.HLE.Host.HostHelperThread.Start($"GuestContinuationNested-{guestThreadHandle:X}", ContinuationStackBytes, () =>
		{
			var previousGuestThreadHandle = GuestThreadExecution.EnterGuestThread(guestThreadHandle);
			try
			{
				continuation();
			}
			finally
			{
				GuestThreadExecution.RestoreGuestThread(previousGuestThreadHandle);
			}
		}, SharpEmu.HLE.Host.GuestThreadQosPolicy.ClassForGuestThread(null, SharpEmu.HLE.Host.GuestThreadQosPolicy.DefaultGuestPriority));
		continuationThread.Join(Timeout.InfiniteTimeSpan);
	}

	// A module start of this process created guest threads, which the next start or the entry finds running.
	private bool _moduleStartLeftThreads;
	private IGuestThreadScheduler? _schedulerBeforeProcess;

	private bool HasGuestThreads()
	{
		lock (_guestThreadGate)
		{
			return _guestThreads.Count != 0;
		}
	}

	private void ClearGuestThreads()
	{
		IGuestThreadBlockWaiter[] waiters;
		GuestContinuationRunner[] continuationRunners;
		GuestExecutionRunner[] executionRunners;
		lock (_guestThreadGate)
		{
			waiters = _guestThreads.Values
				.Select(static thread => thread.BlockWaiter)
				.OfType<IGuestThreadBlockWaiter>()
				.ToArray();
			continuationRunners = _guestThreads.Values
				.Select(static thread => thread.ContinuationRunner)
				.Where(static runner => runner is not null)
				.Cast<GuestContinuationRunner>()
				.ToArray();
			executionRunners = _guestThreads.Values
				.Select(static thread => thread.ExecutionRunner)
				.Where(static runner => runner is not null)
				.Cast<GuestExecutionRunner>()
				.ToArray();
			_readyGuestThreads.Clear();
			Interlocked.Exchange(ref _readyGuestThreadCount, 0);
			_guestThreads.Clear();
			_guestThreadsLockFree.Clear();
			_reusableGuestThreadRegions.Clear();
			_externalGuestThreads.Clear();
			_pendingGuestExceptions.Clear();
			Volatile.Write(ref _pendingGuestExceptionCount, 0);
			_activeGuestExceptionDeliveries.Clear();
		}

		// A host thread's pthread_self stub answers with the handle it was registered under above.
		GuestFastPath.ForgetPublishedSelves();

		// Timer callbacks may be finishing a scheduler wake. Drain them outside the scheduler lock.
		foreach (var waiter in waiters)
		{
			waiter.Abandon();
		}
		foreach (var runner in continuationRunners)
		{
			runner.Dispose();
		}
		foreach (var runner in executionRunners)
		{
			runner.Dispose();
		}
	}

	private bool TryCreateGuestThreadState(CpuContext creatorContext, GuestThreadStartRequest request, out GuestThreadState thread, out string? error)
	{
		thread = null!;
		if (!TryGetVirtualMemory(creatorContext, out var virtualMemory))
		{
			error = "creator context memory is not backed by IVirtualMemory";
			return false;
		}
		var requestedStackSize = request.StackSize;
		if (requestedStackSize > GuestThreadStackSizeLimit)
		{
			requestedStackSize = GuestThreadStackSizeLimit;
		}

		var stackSize = requestedStackSize == 0
			? GuestThreadStackSize
			: AlignUp(requestedStackSize + GuestThreadStackHeadroom, 0x1000UL);
		if (stackSize < GuestThreadStackSize)
		{
			stackSize = GuestThreadStackSize;
		}

		ulong stackBase = 0;
		ulong tlsBase = 0;
		lock (_guestThreadGate)
		{
			var count = _reusableGuestThreadRegions.Count;
			for (var i = 0; i < count; i++)
			{
				var region = _reusableGuestThreadRegions.Dequeue();
				if (stackBase == 0 && ReferenceEquals(region.Memory, virtualMemory) && region.StackSize >= stackSize)
				{
					stackBase = region.StackBase;
					stackSize = region.StackSize;
					tlsBase = region.TlsBase;
				}
				else
				{
					_reusableGuestThreadRegions.Enqueue(region);
				}
			}
		}
		if (stackBase == 0)
		{
			if (!TryMapGuestThreadRegion(virtualMemory, GuestThreadStackBaseAddress, stackSize, ProgramHeaderFlags.Read | ProgramHeaderFlags.Write, out stackBase, out error))
			{
				return false;
			}
			if (!TryMapGuestThreadTlsRegion(virtualMemory, out tlsBase, out error))
			{
				return false;
			}
		}
		else
		{
			Span<byte> zero = stackalloc byte[4096];
			zero.Clear();
			var start = tlsBase - GuestThreadTlsPrefixSize;
			for (ulong offset = 0; offset < GuestThreadTlsPrefixSize + GuestThreadTlsSize; offset += (ulong)zero.Length)
			{
				if (!virtualMemory.TryWrite(start + offset, zero[..(int)Math.Min((ulong)zero.Length, GuestThreadTlsPrefixSize + GuestThreadTlsSize - offset)]))
				{
					error = "failed to reset reused guest TLS";
					return false;
				}
			}
		}

		var trackedMemory = new TrackedCpuMemory(virtualMemory);
		var context = new CpuContext(trackedMemory, creatorContext.TargetGeneration)
		{
			Rip = request.EntryPoint,
			Rflags = 0x202,
			FsBase = tlsBase,
			GsBase = tlsBase,
		};
		context[CpuRegister.Rsp] = stackBase + stackSize - sizeof(ulong);
		context[CpuRegister.Rdi] = request.Argument;
		context[CpuRegister.Rsi] = 0;
		context[CpuRegister.Rdx] = 0;
		context[CpuRegister.Rcx] = 0;
		context[CpuRegister.R8] = 0;
		context[CpuRegister.R9] = 0;
		if (!InitializeGuestThreadFrame(context) || !InitializeGuestThreadTls(context, tlsBase, request.ThreadHandle))
		{
			error = "failed to initialize guest thread stack/TLS";
			return false;
		}

		thread = new GuestThreadState
		{
			ThreadHandle = request.ThreadHandle,
			EntryPoint = request.EntryPoint,
			Argument = request.Argument,
			Name = string.IsNullOrWhiteSpace(request.Name) ? $"Thread-{request.ThreadHandle:X}" : request.Name,
			Priority = request.Priority,
			AffinityMask = request.AffinityMask,
			Context = context,
			StackBase = stackBase,
			StackSize = stackSize,
			State = GuestThreadRunState.Ready,
			Recycler = request.Recycler,
		};
		RegisterGuestThreadMappings(virtualMemory, stackBase, stackSize, tlsBase);
		error = null;
		return true;
	}

	// The kernel's guest VA map reports a live thread's stack and TLS; an exited thread's
	// regions wait for reuse and are no longer the guest's.
	private static void RegisterGuestThreadMappings(IVirtualMemory memory, ulong stackBase, ulong stackSize, ulong tlsBase)
	{
		GuestHostMappings.Register(memory, stackBase, stackSize, ProgramHeaderFlags.Read | ProgramHeaderFlags.Write,
			KernelMemoryCompatExports.HostMappingKind.Stack);
		GuestHostMappings.Register(memory, tlsBase - GuestThreadTlsPrefixSize, GuestThreadTlsPrefixSize + GuestThreadTlsSize,
			ProgramHeaderFlags.Read | ProgramHeaderFlags.Write, KernelMemoryCompatExports.HostMappingKind.ThreadLocalStorage);
	}

	private static void UnregisterGuestThreadMappings(IVirtualMemory memory, ulong stackBase, ulong stackSize, ulong tlsBase)
	{
		GuestHostMappings.Unregister(memory, stackBase, stackSize);
		GuestHostMappings.Unregister(memory, tlsBase - GuestThreadTlsPrefixSize, GuestThreadTlsPrefixSize + GuestThreadTlsSize);
	}

	private static bool TryGetVirtualMemory(CpuContext context, out IVirtualMemory virtualMemory)
	{
		if (context.Memory is IVirtualMemory directMemory)
		{
			virtualMemory = directMemory;
			return true;
		}
		if (context.Memory is TrackedCpuMemory trackedMemory && trackedMemory.Inner is IVirtualMemory trackedInner)
		{
			virtualMemory = trackedInner;
			return true;
		}

		virtualMemory = null!;
		return false;
	}

	internal static bool TryMapGuestThreadRegionForTest(
		IVirtualMemory virtualMemory,
		ulong baseAddress,
		ulong size,
		out ulong mappedBase) =>
		TryMapGuestThreadRegion(
			virtualMemory,
			baseAddress,
			size,
			ProgramHeaderFlags.Read | ProgramHeaderFlags.Write,
			out mappedBase,
			out _);

	private static bool TryMapGuestThreadRegion(
		IVirtualMemory virtualMemory,
		ulong baseAddress,
		ulong size,
		ProgramHeaderFlags protection,
		out ulong mappedBase,
		out string? error)
	{
		lock (GuestThreadRegionMapGate)
		{
			return TryMapGuestThreadRegionLocked(virtualMemory, baseAddress, size, protection, out mappedBase, out error);
		}
	}

	private static bool TryMapGuestThreadRegionLocked(
		IVirtualMemory virtualMemory,
		ulong baseAddress,
		ulong size,
		ProgramHeaderFlags protection,
		out ulong mappedBase,
		out string? error)
	{
		for (int i = 0; i < GuestThreadRegionSlots; i++)
		{
			var candidateBase = baseAddress - ((ulong)i * GuestThreadRegionStride);
			if (!IsGuestThreadRegionFree(virtualMemory, candidateBase, size))
			{
				continue;
			}
			try
			{
				virtualMemory.Map(
					candidateBase,
					size,
					fileOffset: 0,
					fileData: ReadOnlySpan<byte>.Empty,
					protection: protection);
				// Callback and exception stacks stay runtime memory; a thread stack is
				// re-registered as a stack once its thread exists.
				GuestHostMappings.Register(virtualMemory, candidateBase, size, protection, KernelMemoryCompatExports.HostMappingKind.Runtime);
				mappedBase = candidateBase;
				error = null;
				return true;
			}
			catch (InvalidOperationException)
			{
			}
		}

		mappedBase = 0;
		error = $"failed to map guest thread region near 0x{baseAddress:X16}";
		return false;
	}

	private static bool TryMapGuestThreadTlsRegion(
		IVirtualMemory virtualMemory,
		out ulong tlsBase,
		out string? error)
	{
		lock (GuestThreadRegionMapGate)
		{
			return TryMapGuestThreadTlsRegionLocked(virtualMemory, out tlsBase, out error);
		}
	}

	private static bool TryMapGuestThreadTlsRegionLocked(
		IVirtualMemory virtualMemory,
		out ulong tlsBase,
		out string? error)
	{
		for (int i = 0; i < GuestThreadRegionSlots; i++)
		{
			var candidateBase = GuestThreadTlsBaseAddress - ((ulong)i * GuestThreadRegionStride);
			var mappedBase = candidateBase - GuestThreadTlsPrefixSize;
			var mappedSize = GuestThreadTlsSize + GuestThreadTlsPrefixSize;
			if (!IsGuestThreadRegionFree(virtualMemory, mappedBase, mappedSize))
			{
				continue;
			}
			try
			{
				virtualMemory.Map(
					mappedBase,
					mappedSize,
					fileOffset: 0,
					fileData: ReadOnlySpan<byte>.Empty,
					protection: ProgramHeaderFlags.Read | ProgramHeaderFlags.Write);
				GuestHostMappings.Register(virtualMemory, mappedBase, mappedSize, ProgramHeaderFlags.Read | ProgramHeaderFlags.Write,
					KernelMemoryCompatExports.HostMappingKind.ThreadLocalStorage);
				tlsBase = candidateBase;
				error = null;
				return true;
			}
			catch (InvalidOperationException)
			{
			}
		}

		tlsBase = 0;
		error = $"failed to map guest TLS region near 0x{GuestThreadTlsBaseAddress:X16}";
		return false;
	}

	private static bool IsGuestThreadRegionFree(IVirtualMemory virtualMemory, ulong candidateBase, ulong size)
	{
		var candidateEnd = candidateBase + size;
		foreach (var region in virtualMemory.SnapshotRegions())
		{
			var regionStart = region.VirtualAddress;
			var regionEnd = regionStart + region.MemorySize;
			if (candidateBase < regionEnd && regionStart < candidateEnd)
			{
				return false;
			}
		}

		return true;
	}

	private static bool InitializeGuestThreadFrame(CpuContext context)
	{
		var stackTop = context[CpuRegister.Rsp] + sizeof(ulong);
		var sentinelFrame = AlignDown(stackTop - 0x20, 16);
		var seedRsp = sentinelFrame - sizeof(ulong);
		if (!context.TryWriteUInt64(sentinelFrame, 0) ||
			!context.TryWriteUInt64(sentinelFrame + sizeof(ulong), 0) ||
			!context.TryWriteUInt64(seedRsp, 0))
		{
			return false;
		}

		context[CpuRegister.Rbp] = sentinelFrame;
		context[CpuRegister.Rsp] = seedRsp;
		return true;
	}

	private static bool InitializeGuestThreadTls(CpuContext context, ulong tlsBase, ulong threadHandle)
	{
		if (!context.TryWriteUInt64(tlsBase - 0xF0, 0) ||
			!context.TryWriteUInt64(tlsBase + 0x00, tlsBase) ||
			!context.TryWriteUInt64(tlsBase + 0x10, threadHandle) ||
			!context.TryWriteUInt64(tlsBase + 0x28, 0xC0DEC0DECAFEBA00UL) ||
			!context.TryWriteUInt64(tlsBase + 0x60, tlsBase))
		{
			return false;
		}

		// Seed initialized thread-locals into the static TLS block below the
		// thread pointer so per-thread TLS matches the main thread.
		SharpEmu.HLE.GuestTlsTemplate.SeedThreadBlock(context, tlsBase);
		return true;
	}

	private static readonly bool LegacyGuestPriorities =
		string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_GUEST_PRIORITY"), "legacy", StringComparison.OrdinalIgnoreCase);

	private static ThreadPriority MapGuestThreadPriority(int priority)
	{
		if (priority <= 478)
		{
			return LegacyGuestPriorities ? ThreadPriority.Highest : ThreadPriority.Normal;
		}
		if (priority >= 733)
		{
			return ThreadPriority.Lowest;
		}

		return LegacyGuestPriorities ? ThreadPriority.Normal : ThreadPriority.BelowNormal;
	}

	private void ApplyGuestThreadAffinity(ulong guestAffinityMask)
	{
		var hostAffinityMask = MapGuestThreadAffinity(guestAffinityMask);
		if (hostAffinityMask == 0)
		{
			SharpEmu.HLE.Host.HostLaneReservation.ApplyToGuestThread();
			return;
		}

		if (SetThreadAffinityMask(GetCurrentThread(), (nuint)hostAffinityMask) == 0 && _logGuestThreads)
		{
			Console.Error.WriteLine(
				$"[LOADER][WARN] Failed to set guest thread affinity guest=0x{guestAffinityMask:X} " +
				$"host=0x{hostAffinityMask:X} error={Marshal.GetLastWin32Error()}");
		}
	}

	private static ulong MapGuestThreadAffinity(ulong guestAffinityMask)
	{
		if (guestAffinityMask == 0 || guestAffinityMask == ulong.MaxValue || !GuestAffinityEnabled)
		{
			return 0;
		}

		var processorCount = Math.Min(Environment.ProcessorCount, 64);
		if (processorCount == 0)
		{
			return 0;
		}

		ulong hostAffinityMask = 0;
		for (var guestCpu = 0; guestCpu < 64; guestCpu++)
		{
			if ((guestAffinityMask & (1UL << guestCpu)) == 0)
			{
				continue;
			}

			var hostCpu = processorCount < 8
				? guestCpu % processorCount
				: processorCount >= 16
					? MapGuestCpuAcrossSmtLanes(guestCpu, processorCount)
					: guestCpu;
			if (hostCpu < processorCount)
			{
				hostAffinityMask |= 1UL << hostCpu;
			}
		}

		return hostAffinityMask;
	}

	/// <summary>
	/// Places guest CPUs on distinct physical cores first, then wraps onto the
	/// SMT siblings. Doubling the index alone only works while the title stays
	/// inside the first half of the guest CPU set: beyond that every mapped lane
	/// lands past the host's processor count and gets dropped, which silently
	/// leaves those threads unpinned. Demon's Souls asks for CPUs 0-12 and keeps
	/// its renderer on 9 and 11, so dropping the overflow un-pinned both the
	/// renderer and a third of its job pool onto every core at once.
	/// </summary>
	private static int MapGuestCpuAcrossSmtLanes(int guestCpu, int processorCount)
	{
		// Reserve the top lanes for the emulator itself. A title sized for a
		// console's dedicated cores will happily keep a worker per guest CPU
		// spinning on an empty queue — Demon's Souls' job pool runs ~90% busy
		// doing nothing — and spreading those across every host lane leaves the
		// GPU translation and present threads fighting them for a slice. Packing
		// near-idle spinners tighter costs them almost nothing and buys back
		// whole cores for the work that actually produces frames.
		var usableLanes = Math.Max(processorCount - EmulatorReservedLanes, 2);
		var physicalCores = usableLanes / 2;
		var lane = guestCpu % usableLanes;
		return lane < physicalCores
			? lane * 2
			: ((lane - physicalCores) * 2) + 1;
	}

	/// <summary>
	/// Guest affinity is not applied to host threads unless
	/// SHARPEMU_GUEST_AFFINITY=1. A console title pins one spinning worker per
	/// dedicated core; on a shared host, pinning traps its renderer and any lock
	/// holder on a lane next to a busy spinner of equal priority, where it waits
	/// out whole scheduler quanta. Measured with Demon's Souls on a 16-lane host:
	/// intro 10.6 → 44.7 fps and menus 11.6 → 47.5 fps with pinning off.
	/// </summary>
	private static readonly bool GuestAffinityEnabled =
		Environment.GetEnvironmentVariable("SHARPEMU_GUEST_AFFINITY") == "1";

	/// <summary>
	/// Host lanes kept away from pinned guest threads. Measured on a 16-lane host
	/// with Demon's Souls: reserving 0/4/6/8 lanes gave 6.08/6.78/7.20/5.62 fps,
	/// so the useful range is a bit over a third of the machine — too few and the
	/// emulator is crowded out, too many and the guest cannot make progress.
	/// </summary>
	private static readonly int EmulatorReservedLanes =
		int.TryParse(
			Environment.GetEnvironmentVariable("SHARPEMU_RESERVED_HOST_LANES"),
			out var reserved) && reserved >= 0
			? reserved
			: Math.Max(2, Environment.ProcessorCount * 3 / 8);

	public bool TrySetGuestThreadPriority(ulong guestThreadHandle, int guestPriority)
	{
		lock (_guestThreadGate)
		{
			if (!_guestThreads.TryGetValue(guestThreadHandle, out var thread))
			{
				return false;
			}

			thread.Priority = guestPriority;
			var host = thread.HostThread;
			if (host is not null && host.IsAlive)
			{
				try
				{
					host.Priority = MapGuestThreadPriority(guestPriority);
				}
				catch (Exception exception) when (exception is ThreadStateException or InvalidOperationException)
				{
					// The thread may have exited between the alive check and
					// the assignment; the stored priority still takes effect
					// if it is ever restarted.
				}
			}

			return true;
		}
	}

	public bool TrySetGuestThreadAffinity(ulong guestThreadHandle, ulong affinityMask)
	{
		lock (_guestThreadGate)
		{
			if (!_guestThreads.TryGetValue(guestThreadHandle, out var thread))
			{
				return false;
			}

			thread.AffinityMask = affinityMask;
			// A running thread applies its own affinity via
			// ApplyGuestThreadAffinity; cross-thread affinity is not portable,
			// so the new mask takes effect on the thread's next scheduling.
			return true;
		}
	}

	private void RunGuestThread(GuestThreadState thread, string reason)
	{
		if (_forcedGuestExit)
		{
			// Host shutdown: never enter guest code again. Teardown is about to
			// free trampolines and the guest address space, and it only waits
			// for executors that are already inside a slice.
			lock (_guestThreadGate)
			{
				thread.State = GuestThreadRunState.Faulted;
				thread.BlockReason = "host shutdown";
				thread.HostThread = null;
				thread.ExecutorActive = false;
				RecordGuestThreadFlow(thread, GuestThreadFlowProfile.EventKind.ExecutorReleased);
			}
			return;
		}
		ProfileGuestThreadRunStarted(thread);

		lock (_guestThreadGate)
		{
			if (!thread.ExecutorActive)
			{
				throw new InvalidOperationException(
					$"Guest thread '{thread.Name}' started without scheduler executor ownership.");
			}

			thread.HostThread = Thread.CurrentThread;
		}
		IGuestThreadRecycler? parkedRecycler = null;
		var previousLastError = LastError;
		var previousGuestThreadHandle = GuestThreadExecution.EnterGuestThread(thread.ThreadHandle);
		var previousGuestThreadState = _activeGuestThreadState;
		ApplyGuestThreadAffinity(thread.AffinityMask);
		Volatile.Write(ref thread.HostThreadId, unchecked((int)GetCurrentThreadId()));
		_activeGuestThreadState = thread;
		try
		{
			LastError = null;
			GuestCpuContinuation continuation = default;
			IGuestThreadBlockWaiter? blockWaiter = null;
			var resumeContinuation = false;
			using (LockGate("RunGuestThread.block"))
			{
				if (thread.HasBlockedContinuation)
				{
					continuation = thread.BlockedContinuation;
					thread.BlockedContinuation = default;
					thread.HasBlockedContinuation = false;
					thread.BlockWakeKey = null;
					blockWaiter = thread.BlockWaiter;
					thread.BlockWaiter = null;
					thread.BlockDeadlineTimestamp = 0;
					CancelBlockDeadlineTimerLocked(thread);
					resumeContinuation = true;
				}
			}

			if (resumeContinuation)
			{
				SharpEmu.Libs.VideoOut.Overlay.OverlayTelemetry.NoteGuestResumed();
			}

			if (blockWaiter is not null)
			{
				continuation = continuation with { Rax = unchecked((ulong)(long)blockWaiter.Resume()) };
			}

			if (_logGuestThreads)
			{
				Console.Error.WriteLine(
					resumeContinuation
						? $"[LOADER][INFO] Pumping guest thread '{thread.Name}' reason={reason} resume=0x{continuation.Rip:X16}"
						: $"[LOADER][INFO] Pumping guest thread '{thread.Name}' reason={reason} entry=0x{thread.EntryPoint:X16}");
			}
			string? blockReason;
			var exitReason = TestGuestSlice is { } testSlice
				? RunTestGuestSlice(testSlice, thread, resumeContinuation, continuation.Rax, out blockReason)
				: resumeContinuation
					? ExecuteBlockedGuestThreadContinuation(thread.Context, continuation, thread.Name, out blockReason)
					: ExecuteGuestThreadEntry(thread.Context, thread.EntryPoint, thread.Name, out blockReason);
			if (exitReason == GuestNativeCallExitReason.Returned && thread.Recycler is null)
			{
				// Thread exit runs TLS-key and thread_atexit destructors (pthread_exit already
				// ran them; the hook skips those). Keep the start routine's return value.
				var returnedRax = thread.Context[CpuRegister.Rax];
				GuestThreadExecution.NotifyGuestThreadEntryReturned(thread.Context);
				thread.Context[CpuRegister.Rax] = returnedRax;
			}
			if (exitReason == GuestNativeCallExitReason.Blocked)
			{
				SharpEmu.Libs.VideoOut.Overlay.OverlayTelemetry.NoteGuestParked();
			}

			using (LockGate("RunGuestThread.exit"))
			{
				RecordGuestThreadFlow(thread, GuestThreadFlowProfile.EventKind.RunStopped, blockReason);
				switch (exitReason)
				{
					case GuestNativeCallExitReason.Returned:
						thread.ExitValue = thread.Context[CpuRegister.Rax];
						if (thread.Recycler is not null)
						{
							thread.State = GuestThreadRunState.Parked;
							parkedRecycler = thread.Recycler;
							break;
						}
						thread.State = GuestThreadRunState.Exited;
						if (_logGuestThreads)
						Console.Error.WriteLine(
							$"[LOADER][INFO] Guest thread exited: name='{thread.Name}' " +
							$"exitValue=0x{thread.ExitValue:X16} imports={Interlocked.Read(ref thread.ImportCount)} " +
							$"lastNid={Volatile.Read(ref thread.LastImportNid) ?? "none"} " +
							$"entry=0x{thread.EntryPoint:X16} ret=0x{Volatile.Read(ref thread.LastReturnRip):X16}");
						break;
					case GuestNativeCallExitReason.Blocked:
						thread.State = GuestThreadRunState.Blocked;
						NotifyRestoredDeadlineLocked(thread);
						thread.BlockReason = blockReason;
						RecordGuestThreadFlow(thread, GuestThreadFlowProfile.EventKind.Blocked, blockReason);
						if (thread.HasBlockedContinuation &&
							thread.BlockWaiter is not null &&
							thread.BlockWaiter.TryWake())
						{
							thread.State = GuestThreadRunState.Ready;
							thread.BlockReason = null;
							thread.BlockDeadlineTimestamp = 0;
							CancelBlockDeadlineTimerLocked(thread);
							if (_directWakeHandoff && thread.ExecutionRunner is not null)
							{
								// This executor still owns the thread and hands it over to
								// the next slice when it releases it below (same condition).
								ProfileGuestThreadReady(thread, "block_recheck");
							}
							else
							{
								EnqueueReadyGuestThreadLocked(thread, "block_recheck");
							}
						}
						break;
					default:
						thread.State = GuestThreadRunState.Faulted;
						thread.BlockReason = blockReason;
						if (exitReason == GuestNativeCallExitReason.Exception)
						{
							// The game goes on without this thread and may only stop much later, waiting for it.
							Console.Error.WriteLine(
								$"[LOADER][ERROR] Guest thread '{thread.Name}' ended by an error of the emulator: {blockReason} " +
								$"(entry=0x{thread.EntryPoint:X16} imports={Interlocked.Read(ref thread.ImportCount)} " +
								$"lastNid={Volatile.Read(ref thread.LastImportNid) ?? "none"} " +
								$"ret=0x{Volatile.Read(ref thread.LastReturnRip):X16})");
						}
						break;
				}
				if (thread.State is GuestThreadRunState.Exited or GuestThreadRunState.Faulted)
				{
					// Joiners wait on the gate.
					Monitor.PulseAll(_guestThreadGate);
				}
			}
			if (_logGuestThreads)
			{
				Console.Error.WriteLine(
					$"[LOADER][INFO] Guest thread '{thread.Name}' state={thread.State} reason={blockReason ?? "none"}");
			}
		}
		finally
		{
			PendingGuestException? pendingAfterExecutorRelease = null;
			var handOffToNextSlice = false;
			_activeGuestThreadState = previousGuestThreadState;
			Volatile.Write(ref thread.HostThreadId, 0);
			GuestThreadExecution.RestoreGuestThread(previousGuestThreadHandle);
			LastError = previousLastError;
			// Finish slice accounting before another executor can start this thread.
			ProfileGuestThreadRunStopped(thread);
			lock (_guestThreadGate)
			{
				if (ReferenceEquals(thread.HostThread, Thread.CurrentThread))
				{
					thread.HostThread = null;
				}
				if (_directWakeHandoff && thread.State == GuestThreadRunState.Ready && thread.ExecutionRunner is not null)
				{
					// The wait was satisfied while this executor unwound (a wake that found
					// ExecutorActive, or the park-time re-check above). Keep the single-owner
					// token and pass it straight to the next slice instead of releasing it and
					// waking the dispatcher to claim it back. Any queue entry left by the wake
					// is skipped by TryClaimReadyGuestThreadLocked because the state is Running.
					RecordGuestThreadFlow(thread, GuestThreadFlowProfile.EventKind.ExecutorReleased);
					thread.State = GuestThreadRunState.Running;
					ProfileGuestThreadClaimed(thread);
					handOffToNextSlice = true;
				}
				// A signal can arrive after guest code blocks but before this
				// executor releases the thread. Deliver that signal from the saved
				// continuation after the thread becomes parked.
				else if (TryReleaseGuestThreadExecutorLocked(thread, out var pending))
				{
					pendingAfterExecutorRelease = pending;
				}
				if (thread.State == GuestThreadRunState.Exited &&
					TryGetVirtualMemory(thread.Context, out var memory))
				{
					// Before the regions can be handed to a new thread, which registers them again.
					UnregisterGuestThreadMappings(memory, thread.StackBase, thread.StackSize, thread.Context.FsBase);
					_reusableGuestThreadRegions.Enqueue((memory, thread.StackBase, thread.StackSize, thread.Context.FsBase));
					thread.ExecutionRunner?.RequestStop();
				}
			}
			if (handOffToNextSlice)
			{
				// On the thread's own runner this queues the next slice behind the current one.
				ScheduleGuestThreadExecution(thread, "handoff");
			}
			if (pendingAfterExecutorRelease is { } pendingException &&
				!TryRaiseGuestException(
					thread.Context,
					thread.ThreadHandle,
					pendingException.Handler,
					pendingException.ExceptionType,
					pendingException.Arguments,
					out var pendingError))
			{
				Console.Error.WriteLine(
					$"[LOADER][ERROR] Guest exception delivery after executor release failed: " +
					$"target=0x{thread.ThreadHandle:X16} type=0x{pendingException.ExceptionType:X2} " +
					$"error={pendingError ?? "unknown"}");
			}
		}

		// Reported once the executor is released, so the owner can restart the parked thread straight from this callback.
		parkedRecycler?.OnEntryReturned(thread.ThreadHandle, thread.ExitValue);
	}

	/// <summary>
	/// Test seam: when set, a guest thread slice runs this managed callback instead of native
	/// guest code. Arguments: thread handle, its context, whether the slice resumes a blocked
	/// continuation, and the resumed import's return value. The callback returns true when it
	/// requested a block (GuestThreadExecution.RequestCurrentThreadBlock inside a simulated
	/// import frame), which is registered exactly as the import dispatcher registers it.
	/// </summary>
	internal Func<ulong, CpuContext, bool, ulong, bool>? TestGuestSlice;

	private GuestNativeCallExitReason RunTestGuestSlice(
		Func<ulong, CpuContext, bool, ulong, bool> slice,
		GuestThreadState thread,
		bool resumed,
		ulong resumeValue,
		out string? reason)
	{
		if (!slice(thread.ThreadHandle, thread.Context, resumed, resumeValue))
		{
			reason = "returned";
			return GuestNativeCallExitReason.Returned;
		}

		if (!GuestThreadExecution.TryConsumeCurrentThreadBlock(
				out var blockReason,
				out var blockContinuation,
				out var hasBlockContinuation,
				out var blockWakeKey,
				out var blockWaiter,
				out var blockDeadlineTimestamp) ||
			!hasBlockContinuation)
		{
			reason = "test slice blocked without a block request";
			return GuestNativeCallExitReason.Exception;
		}

		RegisterBlockedGuestThreadContinuation(
			thread.ThreadHandle,
			blockContinuation,
			blockWakeKey,
			blockWaiter,
			blockDeadlineTimestamp);
		reason = blockReason;
		return GuestNativeCallExitReason.Blocked;
	}

	private bool TryReleaseGuestThreadExecutorLocked(
		GuestThreadState thread,
		out PendingGuestException pending)
	{
		thread.ExecutorActive = false;
		RecordGuestThreadFlow(thread, GuestThreadFlowProfile.EventKind.ExecutorReleased);
		if (thread.State == GuestThreadRunState.Ready)
		{
			// A wake can arrive before the previous executor releases this thread.
			Monitor.PulseAll(_guestThreadGate);
		}
		if (thread.State == GuestThreadRunState.Blocked &&
			!thread.ExceptionDeliveryActive &&
			TryRemovePendingGuestExceptionLocked(thread.ThreadHandle, out pending))
		{
			return true;
		}

		pending = default;
		return false;
	}

	private GuestNativeCallExitReason ExecuteBlockedGuestThreadContinuation(
		CpuContext context,
		GuestCpuContinuation continuation,
		string name,
		out string? reason)
	{
		TraceFocusedContinuation(
			"execute",
			GuestThreadExecution.CurrentGuestThreadHandle,
			continuation,
			name);
		ApplyGuestContinuation(context, continuation);
		return ExecuteGuestContinuationEntry(
			context,
			continuation.Rip,
			continuation.ReturnSlotAddress,
			name,
			out reason);
	}

	private static void TraceFocusedContinuation(
		string operation,
		ulong threadHandle,
		in GuestCpuContinuation continuation,
		string detail)
	{
		if (continuation.Rsp < FocusedTraceStackBase ||
			continuation.Rsp >= FocusedTraceStackBase + GuestThreadStackSize ||
			!string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_TRACE_FOCUSED_CONTINUATION"),
				"1", StringComparison.Ordinal))
		{
			return;
		}

		Console.Error.WriteLine(
			$"[LOADER][TRACE] focused_continuation.{operation} " +
			$"thread=0x{threadHandle:X16} rip=0x{continuation.Rip:X16} " +
			$"rsp=0x{continuation.Rsp:X16} slot=0x{continuation.ReturnSlotAddress:X16} " +
			$"rbp=0x{continuation.Rbp:X16} rbx=0x{continuation.Rbx:X16} " +
			$"detail={detail}");
	}

	private static void ApplyGuestContinuation(CpuContext context, GuestCpuContinuation continuation)
	{
		context.Rip = continuation.Rip;
		context.Rflags = continuation.Rflags == 0 ? 0x202UL : continuation.Rflags;
		if (continuation.FsBase != 0)
		{
			context.FsBase = continuation.FsBase;
		}
		if (continuation.GsBase != 0)
		{
			context.GsBase = continuation.GsBase;
		}

		context[CpuRegister.Rax] = continuation.Rax;
		context[CpuRegister.Rcx] = continuation.Rcx;
		context[CpuRegister.Rdx] = continuation.Rdx;
		context[CpuRegister.Rbx] = continuation.Rbx;
		context[CpuRegister.Rbp] = continuation.Rbp;
		context[CpuRegister.Rsi] = continuation.Rsi;
		context[CpuRegister.Rdi] = continuation.Rdi;
		context[CpuRegister.R8] = continuation.R8;
		context[CpuRegister.R9] = continuation.R9;
		context[CpuRegister.R10] = continuation.R10;
		context[CpuRegister.R11] = continuation.R11;
		context[CpuRegister.R12] = continuation.R12;
		context[CpuRegister.R13] = continuation.R13;
		context[CpuRegister.R14] = continuation.R14;
		context[CpuRegister.R15] = continuation.R15;
		context[CpuRegister.Rsp] = continuation.Rsp;
		context.FpuControlWord = continuation.FpuControlWord == 0
			? (ushort)0x037F
			: continuation.FpuControlWord;
		context.Mxcsr = continuation.Mxcsr == 0 ? CpuContext.InitialMxcsr : continuation.Mxcsr;
	}

	private unsafe GuestNativeCallExitReason ExecuteGuestThreadEntry(CpuContext context, ulong entryPoint, string name, out string? reason)
	{
		reason = null;
		if (context[CpuRegister.Rsp] == 0)
		{
			reason = "guest thread stack pointer is zero";
			return GuestNativeCallExitReason.Exception;
		}
		if (_translation is not null)
		{
			return ExecuteTranslatedSlice(_translation, context, entryPoint, returnSlotAddress: 0, out reason);
		}
		const uint stubSize = 512u;
		void* ptr = VirtualAlloc(null, stubSize, 12288u, 4u);
		if (ptr == null)
		{
			reason = "failed to allocate executable memory for guest thread stub";
			return GuestNativeCallExitReason.Exception;
		}
		void* hostRspStorage = NativeMemory.AllocZeroed((nuint)HostStackStateBytes);
		if (hostRspStorage == null)
		{
			VirtualFree(ptr, 0u, 32768u);
			reason = "failed to allocate writable host-RSP storage for guest thread stub";
			return GuestNativeCallExitReason.Exception;
		}
		var previousActiveBackend = _activeExecutionBackend;
		var previousActiveContext = _activeCpuContext;
		var previousSentinel = _activeEntryReturnSentinelRip;
		var previousReturnSlotAddress = _activeGuestReturnSlotAddress;
		var previousForcedExit = _activeForcedGuestExit;
		var previousYieldRequested = _activeGuestThreadYieldRequested;
		var previousYieldReason = _activeGuestThreadYieldReason;
		nint previousHostRspSlotValue = TlsGetValue(_hostRspSlotTlsIndex);
		// Guest code runs natively on this thread; the managed CpuContext keeps whatever it was
		// entered with. The stall watchdog runs elsewhere, so record the host thread id here or it
		// has no way to reach the live registers.
		var previousExecutingHostThreadId = Interlocked.Exchange(
			ref _executingHostThreadId, unchecked((int)GetCurrentThreadId()));
		try
		{
			_activeExecutionBackend = this;
			_activeCpuContext = context;
			_activeEntryReturnSentinelRip = 0;
			_activeGuestReturnSlotAddress = 0;
			_activeForcedGuestExit = false;
			_activeGuestThreadYieldRequested = false;
			_activeGuestThreadYieldReason = null;
			BindTlsBase(context);
			ExecutionPlatform.RouteGuestFaultsOnCurrentThread();
			byte* ptr2 = (byte*)ptr;
			// Rosetta does not reliably permit a generated x86 thunk to write data
			// in the same page from which it is currently executing, even when the
			// mapping reports PAGE_EXECUTE_READWRITE. Keep mutable transition state
			// in a separate writable allocation.
			ulong hostRspSlot = (ulong)hostRspStorage;
			int offset = 0;
			ptr2[offset++] = 83;
			ptr2[offset++] = 85;
			ptr2[offset++] = 87;
			ptr2[offset++] = 86;
			ptr2[offset++] = 65;
			ptr2[offset++] = 84;
			ptr2[offset++] = 65;
			ptr2[offset++] = 85;
			ptr2[offset++] = 65;
			ptr2[offset++] = 86;
			ptr2[offset++] = 65;
			ptr2[offset++] = 87;
			EmitHostNonvolatileXmmSave(ptr2, ref offset);
			ptr2[offset++] = 73;
			ptr2[offset++] = 186;
			*(ulong*)(ptr2 + offset) = hostRspSlot;
			offset += 8;
			ptr2[offset++] = 73;
			ptr2[offset++] = 137;
			ptr2[offset++] = 34;
			EmitFloatingPointControlSwitch(ptr2, ref offset, context.Mxcsr, context.FpuControlWord);
			EmitGuestStackBounds(ptr2, ref offset, context[CpuRegister.Rsp]);
			ptr2[offset++] = 72;
			ptr2[offset++] = 184;
			*(ulong*)(ptr2 + offset) = context[CpuRegister.Rsp];
			offset += 8;
			ptr2[offset++] = 72;
			ptr2[offset++] = 137;
			ptr2[offset++] = 196;
			ptr2[offset++] = 72;
			ptr2[offset++] = 131;
			ptr2[offset++] = 236;
			ptr2[offset++] = 8;
			ptr2[offset++] = 72;
			ptr2[offset++] = 189;
			*(ulong*)(ptr2 + offset) = context[CpuRegister.Rbp];
			offset += 8;
			ptr2[offset++] = 72;
			ptr2[offset++] = 184;
			*(ulong*)(ptr2 + offset) = context[CpuRegister.Rdi];
			offset += 8;
			ptr2[offset++] = 72;
			ptr2[offset++] = 137;
			ptr2[offset++] = 199;
			ptr2[offset++] = 72;
			ptr2[offset++] = 184;
			*(ulong*)(ptr2 + offset) = context[CpuRegister.Rsi];
			offset += 8;
			ptr2[offset++] = 72;
			ptr2[offset++] = 137;
			ptr2[offset++] = 198;
			ptr2[offset++] = 72;
			ptr2[offset++] = 184;
			*(ulong*)(ptr2 + offset) = context[CpuRegister.Rdx];
			offset += 8;
			ptr2[offset++] = 72;
			ptr2[offset++] = 137;
			ptr2[offset++] = 194;
			ptr2[offset++] = 72;
			ptr2[offset++] = 184;
			*(ulong*)(ptr2 + offset) = context[CpuRegister.Rcx];
			offset += 8;
			ptr2[offset++] = 72;
			ptr2[offset++] = 137;
			ptr2[offset++] = 193;
			ptr2[offset++] = 72;
			ptr2[offset++] = 184;
			*(ulong*)(ptr2 + offset) = entryPoint;
			offset += 8;
			ptr2[offset++] = byte.MaxValue;
			ptr2[offset++] = 208;
			int sentinelOffset = offset + 4;
			ptr2[offset++] = 72;
			ptr2[offset++] = 131;
			ptr2[offset++] = 196;
			ptr2[offset++] = 8;
			ptr2[offset++] = 73;
			ptr2[offset++] = 186;
			*(ulong*)(ptr2 + offset) = hostRspSlot;
			offset += 8;
			ptr2[offset++] = 73;
			ptr2[offset++] = 139;
			ptr2[offset++] = 34;
			EmitHostStackBounds(ptr2, ref offset, save: false);
			EmitHostFloatingPointControlRestore(ptr2, ref offset);
			EmitHostNonvolatileXmmRestore(ptr2, ref offset);
			ptr2[offset++] = 65;
			ptr2[offset++] = 95;
			ptr2[offset++] = 65;
			ptr2[offset++] = 94;
			ptr2[offset++] = 65;
			ptr2[offset++] = 93;
			ptr2[offset++] = 65;
			ptr2[offset++] = 92;
			ptr2[offset++] = 94;
			ptr2[offset++] = 95;
			ptr2[offset++] = 93;
			ptr2[offset++] = 91;
			ptr2[offset++] = 195;
			ulong sentinel = (ulong)ptr + (ulong)sentinelOffset;
			ActiveEntryReturnSentinelRip = (ulong)_guestReturnStub;
			_activeGuestReturnSlotAddress = context[CpuRegister.Rsp] - 16uL;
			if (!context.TryWriteUInt64(context[CpuRegister.Rsp], sentinel))
			{
				reason = $"failed to patch guest thread return sentinel at 0x{context[CpuRegister.Rsp]:X16}";
				return GuestNativeCallExitReason.Exception;
			}
			uint oldProtect = default(uint);
			if (!VirtualProtect(ptr, stubSize, 32u, &oldProtect))
			{
				reason = "failed to seal guest thread stub execute-read";
				return GuestNativeCallExitReason.Exception;
			}
			FlushInstructionCache(GetCurrentProcess(), ptr, stubSize);
			ActiveGuestThreadYieldRequested = false;
			ActiveGuestThreadYieldReason = null;
			try
			{
				// TBB execute-AV recover needs native-worker TLS (eligible/done) where the
				// platform has native workers. Other guests, and every guest on a platform
				// without them, stay on CallNativeEntry — full native-worker migration
				// increased splash hangs / UnmanagedCallersOnly (tLTN/tLTO).
				ulong nativeReturn;
				if (RoutesGuestThreadToNativeWorker(name))
				{
					nativeReturn = RunGuestEntryStub(ptr, hostRspSlot, requireNativeWorker: true);
				}
				else
				{
					if (!TlsSetValue(_hostRspSlotTlsIndex, (nint)hostRspSlot))
					{
						reason = "failed to bind host-RSP storage for guest thread stub";
						return GuestNativeCallExitReason.Exception;
					}
					nativeReturn = CallNativeEntry(ptr);
				}
				if (ActiveGuestThreadYieldRequested)
				{
					reason = ActiveGuestThreadYieldReason ?? "guest thread blocked";
					return GuestNativeCallExitReason.Blocked;
				}
				if (ActiveForcedGuestExit)
				{
					reason = LastError ?? "guest thread forced exit";
					return GuestNativeCallExitReason.ForcedExit;
				}
				context[CpuRegister.Rax] = nativeReturn;
				reason = $"returned 0x{nativeReturn:X16}";
				return GuestNativeCallExitReason.Returned;
			}
			catch (AccessViolationException ex)
			{
				reason = "access violation: " + ex.Message;
				return GuestNativeCallExitReason.Exception;
			}
			catch (Exception ex)
			{
				reason = ex.GetType().Name + ": " + ex.Message;
				return GuestNativeCallExitReason.Exception;
			}
		}
		finally
		{
			TlsSetValue(_hostRspSlotTlsIndex, previousHostRspSlotValue);
			Volatile.Write(ref _executingHostThreadId, previousExecutingHostThreadId);
			RestoreActiveExecutionThread(
				previousActiveBackend,
				previousActiveContext,
				previousSentinel,
				previousReturnSlotAddress,
				previousForcedExit,
				previousYieldRequested,
				previousYieldReason);
			NativeMemory.Free(hostRspStorage);
			VirtualFree(ptr, 0u, 32768u);
		}
	}

	private unsafe GuestNativeCallExitReason ExecuteGuestContinuationEntry(
		CpuContext context,
		ulong entryPoint,
		ulong returnSlotAddress,
		string name,
		out string? reason)
	{
		reason = null;
		if (context[CpuRegister.Rsp] == 0)
		{
			reason = "guest thread stack pointer is zero";
			return GuestNativeCallExitReason.Exception;
		}
		if (_translation is not null)
		{
			if (returnSlotAddress != 0)
			{
				return ExecuteTranslatedSlice(_translation, context, entryPoint, returnSlotAddress, out reason);
			}
			reason = "guest continuation has no return slot";
			return GuestNativeCallExitReason.Exception;
		}
		if (_sharedResumeStub && !SupportsSwappableStackBounds && !RoutesGuestThreadToNativeWorker(name))
		{
			return ExecuteGuestContinuationEntryShared(context, entryPoint, returnSlotAddress, out reason);
		}
		const uint stubSize = 512u;
		void* ptr = VirtualAlloc(null, stubSize, 12288u, 4u);
		if (ptr == null)
		{
			reason = "failed to allocate executable memory for guest thread stub";
			return GuestNativeCallExitReason.Exception;
		}
		void* hostRspStorage = NativeMemory.AllocZeroed((nuint)HostStackStateBytes);
		if (hostRspStorage == null)
		{
			VirtualFree(ptr, 0u, 32768u);
			reason = "failed to allocate writable host-RSP storage for guest continuation stub";
			return GuestNativeCallExitReason.Exception;
		}
		var previousActiveBackend = _activeExecutionBackend;
		var previousActiveContext = _activeCpuContext;
		var previousSentinel = _activeEntryReturnSentinelRip;
		var previousReturnSlotAddress = _activeGuestReturnSlotAddress;
		var previousForcedExit = _activeForcedGuestExit;
		var previousYieldRequested = _activeGuestThreadYieldRequested;
		var previousYieldReason = _activeGuestThreadYieldReason;
		nint previousHostRspSlotValue = TlsGetValue(_hostRspSlotTlsIndex);
		// Guest code runs natively on this thread; the managed CpuContext keeps whatever it was
		// entered with. The stall watchdog runs elsewhere, so record the host thread id here or it
		// has no way to reach the live registers.
		var previousExecutingHostThreadId = Interlocked.Exchange(
			ref _executingHostThreadId, unchecked((int)GetCurrentThreadId()));
		try
		{
			_activeExecutionBackend = this;
			_activeCpuContext = context;
			_activeEntryReturnSentinelRip = 0;
			_activeGuestReturnSlotAddress = returnSlotAddress;
			_activeForcedGuestExit = false;
			_activeGuestThreadYieldRequested = false;
			_activeGuestThreadYieldReason = null;
			BindTlsBase(context);
			ExecutionPlatform.RouteGuestFaultsOnCurrentThread();
			byte* ptr2 = (byte*)ptr;
			ulong hostRspSlot = (ulong)hostRspStorage;
			var emitter = new NativeCodeEmitter(ptr2);

			emitter.Emit(0x53); // push rbx
			emitter.Emit(0x55); // push rbp
			emitter.Emit(0x57); // push rdi
			emitter.Emit(0x56); // push rsi
			emitter.Emit(0x41); emitter.Emit(0x54); // push r12
			emitter.Emit(0x41); emitter.Emit(0x55); // push r13
			emitter.Emit(0x41); emitter.Emit(0x56); // push r14
			emitter.Emit(0x41); emitter.Emit(0x57); // push r15
			EmitHostNonvolatileXmmSave(ptr2, ref emitter.Offset);
			emitter.EmitMovR64Immediate(0x49, 0xBA, hostRspSlot); // mov r10, hostRspSlot
			emitter.Emit(0x49); emitter.Emit(0x89); emitter.Emit(0x22); // mov [r10], rsp
			// Restore the fiber's floating-point control environment before
			// abandoning the host stack. This path is used when a blocked guest
			// continuation migrates to another managed worker.
			EmitFloatingPointControlSwitch(ptr2, ref emitter.Offset, context.Mxcsr, context.FpuControlWord);
			EmitGuestStackBounds(ptr2, ref emitter.Offset, context[CpuRegister.Rsp]);
			emitter.EmitMovR64Immediate(0x48, 0xB8, context[CpuRegister.Rsp]); // mov rax, guest rsp
			emitter.Emit(0x48); emitter.Emit(0x89); emitter.Emit(0xC4); // mov rsp, rax
			emitter.Emit(0x48); emitter.Emit(0x83); emitter.Emit(0xEC); emitter.Emit(0x08); // reserve transfer slot
			emitter.EmitMovR64Immediate(0x48, 0xB8, entryPoint); // mov rax, entryPoint
			emitter.Emit(0x48); emitter.Emit(0x89); emitter.Emit(0x04); emitter.Emit(0x24); // mov [rsp],rax
			emitter.EmitMovR64Immediate(0x48, 0xBB, context[CpuRegister.Rbx]); // mov rbx, imm64
			emitter.EmitMovR64Immediate(0x48, 0xBD, context[CpuRegister.Rbp]); // mov rbp, imm64
			emitter.EmitMovR64Immediate(0x48, 0xBF, context[CpuRegister.Rdi]); // mov rdi, imm64
			emitter.EmitMovR64Immediate(0x48, 0xBE, context[CpuRegister.Rsi]); // mov rsi, imm64
			emitter.EmitMovR64Immediate(0x48, 0xBA, context[CpuRegister.Rdx]); // mov rdx, imm64
			emitter.EmitMovR64Immediate(0x48, 0xB9, context[CpuRegister.Rcx]); // mov rcx, imm64
			emitter.EmitMovR64Immediate(0x49, 0xB8, context[CpuRegister.R8]); // mov r8, imm64
			emitter.EmitMovR64Immediate(0x49, 0xB9, context[CpuRegister.R9]); // mov r9, imm64
			emitter.EmitMovR64Immediate(0x49, 0xBA, context[CpuRegister.R10]); // mov r10, imm64
			emitter.EmitMovR64Immediate(0x49, 0xBC, context[CpuRegister.R12]); // mov r12, imm64
			emitter.EmitMovR64Immediate(0x49, 0xBD, context[CpuRegister.R13]); // mov r13, imm64
			emitter.EmitMovR64Immediate(0x49, 0xBE, context[CpuRegister.R14]); // mov r14, imm64
			emitter.EmitMovR64Immediate(0x49, 0xBF, context[CpuRegister.R15]); // mov r15, imm64
			emitter.EmitMovR64Immediate(0x49, 0xBB, context[CpuRegister.R11]); // mov r11, imm64
			emitter.EmitMovR64Immediate(0x48, 0xB8, context[CpuRegister.Rax]); // mov rax, imm64
			emitter.Emit(0xC3); // ret through the synthetic transfer slot
			ActiveEntryReturnSentinelRip = (ulong)_guestReturnStub;
			if (returnSlotAddress == 0 || !context.TryWriteUInt64(returnSlotAddress, (ulong)_guestReturnStub))
			{
				reason = $"failed to patch guest continuation return slot at 0x{returnSlotAddress:X16}";
				return GuestNativeCallExitReason.Exception;
			}
			uint oldProtect = default(uint);
			if (!VirtualProtect(ptr, stubSize, 32u, &oldProtect))
			{
				reason = "failed to seal guest continuation stub execute-read";
				return GuestNativeCallExitReason.Exception;
			}
			FlushInstructionCache(GetCurrentProcess(), ptr, stubSize);
			ActiveGuestThreadYieldRequested = false;
			ActiveGuestThreadYieldReason = null;
			try
			{
				ulong nativeReturn;
				if (RoutesGuestThreadToNativeWorker(name))
				{
					nativeReturn = RunGuestEntryStub(ptr, hostRspSlot, requireNativeWorker: true);
				}
				else
				{
					if (!TlsSetValue(_hostRspSlotTlsIndex, (nint)hostRspSlot))
					{
						reason = "failed to bind host-RSP storage for guest continuation stub";
						return GuestNativeCallExitReason.Exception;
					}
					nativeReturn = CallNativeEntry(ptr);
				}
				if (ActiveGuestThreadYieldRequested)
				{
					reason = ActiveGuestThreadYieldReason ?? "guest thread blocked";
					return GuestNativeCallExitReason.Blocked;
				}
				if (ActiveForcedGuestExit)
				{
					reason = LastError ?? "guest thread forced exit";
					return GuestNativeCallExitReason.ForcedExit;
				}
				context[CpuRegister.Rax] = nativeReturn;
				reason = $"returned 0x{nativeReturn:X16}";
				return GuestNativeCallExitReason.Returned;
			}
			catch (AccessViolationException ex)
			{
				reason = "access violation: " + ex.Message;
				return GuestNativeCallExitReason.Exception;
			}
			catch (Exception ex)
			{
				reason = ex.GetType().Name + ": " + ex.Message;
				return GuestNativeCallExitReason.Exception;
			}
		}
		finally
		{
			TlsSetValue(_hostRspSlotTlsIndex, previousHostRspSlotValue);
			Volatile.Write(ref _executingHostThreadId, previousExecutingHostThreadId);
			RestoreActiveExecutionThread(
				previousActiveBackend,
				previousActiveContext,
				previousSentinel,
				previousReturnSlotAddress,
				previousForcedExit,
				previousYieldRequested,
				previousYieldReason);
			NativeMemory.Free(hostRspStorage);
			VirtualFree(ptr, 0u, 32768u);
		}
	}

	// Resuming a blocked guest thread used to emit a fresh continuation trampoline per resume
	// (VirtualAlloc, emit, VirtualProtect, run, VirtualFree). Under Rosetta every fresh executable
	// page is translated again: ~17 us p50 per resume in a standalone mmap/mprotect/call/munmap
	// loop, most of a cross-thread wake. This entry stub is emitted once; it saves the host frame
	// exactly like the per-resume trampoline did and then jumps into the shared context-transfer
	// stub, which loads the target registers from a per-call data frame. Not used where emitted
	// code must swap thread stack bounds or for the native-worker path. The frame is passed as
	// argument 1 and 4 so the stub can read it from rcx under either host calling convention.
	// SHARPEMU_SHARED_RESUME_STUB=0 restores the per-resume trampoline.
	private static readonly bool _sharedResumeStub =
		!string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_SHARED_RESUME_STUB"), "0", StringComparison.Ordinal);

	// Host-RSP state (HostStackStateBytes, padded to keep the frame 16-byte aligned), then the
	// transfer frame, then the host-RSP slot address the entry stub stores the host stack into.
	private const int ResumeBlockHostStateQwords = 4;
	private const int ResumeFrameHostRspSlotIndex = GuestContextTransferFrameQwords;

	private nint _guestResumeEntryStub;

	private unsafe GuestNativeCallExitReason ExecuteGuestContinuationEntryShared(
		CpuContext context,
		ulong entryPoint,
		ulong returnSlotAddress,
		out string? reason)
	{
		reason = null;
		var entryStub = GetOrCreateGuestResumeEntryStub();
		if (entryStub == 0)
		{
			reason = "failed to allocate guest resume entry stub";
			return GuestNativeCallExitReason.Exception;
		}
		var guestRsp = context[CpuRegister.Rsp];
		var block = (ulong*)NativeMemory.AllocZeroed(
			(nuint)(ResumeBlockHostStateQwords + ResumeFrameHostRspSlotIndex + 1),
			sizeof(ulong));
		if (block == null)
		{
			reason = "failed to allocate writable host-RSP storage for guest continuation stub";
			return GuestNativeCallExitReason.Exception;
		}
		var hostRspSlot = (ulong)block;
		var frame = block + ResumeBlockHostStateQwords;
		frame[0] = entryPoint;
		frame[1] = guestRsp;
		frame[2] = context[CpuRegister.Rax];
		frame[3] = context[CpuRegister.Rcx];
		frame[4] = context[CpuRegister.Rdx];
		frame[5] = context[CpuRegister.Rbx];
		frame[6] = context[CpuRegister.Rbp];
		frame[7] = context[CpuRegister.Rsi];
		frame[8] = context[CpuRegister.Rdi];
		frame[9] = context[CpuRegister.R8];
		frame[10] = context[CpuRegister.R9];
		frame[11] = context[CpuRegister.R10];
		frame[12] = context[CpuRegister.R11];
		frame[13] = context[CpuRegister.R12];
		frame[14] = context[CpuRegister.R13];
		frame[15] = context[CpuRegister.R14];
		frame[16] = context[CpuRegister.R15];
		frame[17] = context.Mxcsr;
		frame[18] = context.FpuControlWord;
		frame[19] = 1; // load MXCSR verbatim, as the per-resume trampoline did
		frame[ResumeFrameHostRspSlotIndex] = hostRspSlot;

		var previousActiveBackend = _activeExecutionBackend;
		var previousActiveContext = _activeCpuContext;
		var previousSentinel = _activeEntryReturnSentinelRip;
		var previousReturnSlotAddress = _activeGuestReturnSlotAddress;
		var previousForcedExit = _activeForcedGuestExit;
		var previousYieldRequested = _activeGuestThreadYieldRequested;
		var previousYieldReason = _activeGuestThreadYieldReason;
		nint previousHostRspSlotValue = TlsGetValue(_hostRspSlotTlsIndex);
		var previousExecutingHostThreadId = Interlocked.Exchange(
			ref _executingHostThreadId, unchecked((int)GetCurrentThreadId()));
		try
		{
			_activeExecutionBackend = this;
			_activeCpuContext = context;
			_activeEntryReturnSentinelRip = 0;
			_activeGuestReturnSlotAddress = returnSlotAddress;
			_activeForcedGuestExit = false;
			_activeGuestThreadYieldRequested = false;
			_activeGuestThreadYieldReason = null;
			BindTlsBase(context);
			ExecutionPlatform.RouteGuestFaultsOnCurrentThread();
			// The transfer stub returns through [rsp-8], the slot the trampoline used to fill.
			if (!context.TryWriteUInt64(guestRsp - sizeof(ulong), entryPoint))
			{
				reason = $"guest continuation transfer slot is not writable at 0x{guestRsp - sizeof(ulong):X16}";
				return GuestNativeCallExitReason.Exception;
			}
			ActiveEntryReturnSentinelRip = (ulong)_guestReturnStub;
			if (returnSlotAddress == 0 || !context.TryWriteUInt64(returnSlotAddress, (ulong)_guestReturnStub))
			{
				reason = $"failed to patch guest continuation return slot at 0x{returnSlotAddress:X16}";
				return GuestNativeCallExitReason.Exception;
			}
			ActiveGuestThreadYieldRequested = false;
			ActiveGuestThreadYieldReason = null;
			try
			{
				if (!TlsSetValue(_hostRspSlotTlsIndex, (nint)hostRspSlot))
				{
					reason = "failed to bind host-RSP storage for guest continuation stub";
					return GuestNativeCallExitReason.Exception;
				}
				var nativeReturn = ((delegate* unmanaged[Cdecl]<ulong*, ulong, ulong, ulong*, ulong>)entryStub)(frame, 0, 0, frame);
				if (ActiveGuestThreadYieldRequested)
				{
					reason = ActiveGuestThreadYieldReason ?? "guest thread blocked";
					return GuestNativeCallExitReason.Blocked;
				}
				if (ActiveForcedGuestExit)
				{
					reason = LastError ?? "guest thread forced exit";
					return GuestNativeCallExitReason.ForcedExit;
				}
				context[CpuRegister.Rax] = nativeReturn;
				reason = $"returned 0x{nativeReturn:X16}";
				return GuestNativeCallExitReason.Returned;
			}
			catch (AccessViolationException ex)
			{
				reason = "access violation: " + ex.Message;
				return GuestNativeCallExitReason.Exception;
			}
			catch (Exception ex)
			{
				reason = ex.GetType().Name + ": " + ex.Message;
				return GuestNativeCallExitReason.Exception;
			}
		}
		finally
		{
			TlsSetValue(_hostRspSlotTlsIndex, previousHostRspSlotValue);
			Volatile.Write(ref _executingHostThreadId, previousExecutingHostThreadId);
			RestoreActiveExecutionThread(
				previousActiveBackend,
				previousActiveContext,
				previousSentinel,
				previousReturnSlotAddress,
				previousForcedExit,
				previousYieldRequested,
				previousYieldReason);
			NativeMemory.Free(block);
		}
	}

	// SysV entry: rdi = transfer frame. Saves the host non-volatile state in the same layout as
	// the per-resume trampoline (the guest return stub restores it from the host-RSP slot),
	// stores the host stack into frame[ResumeFrameHostRspSlotIndex] and continues in the shared
	// context-transfer stub with rax = frame.
	private unsafe nint GetOrCreateGuestResumeEntryStub()
	{
		if (Volatile.Read(ref _guestResumeEntryStub) != 0)
		{
			return _guestResumeEntryStub;
		}

		var transferStub = GetOrCreateGuestContextTransferStub();
		if (transferStub == 0)
		{
			return 0;
		}

		lock (_guestContextTransferStubGate)
		{
			if (_guestResumeEntryStub != 0)
			{
				return _guestResumeEntryStub;
			}

			const uint stubSize = 256;
			var code = (byte*)VirtualAlloc(null, stubSize, 12288u, 64u);
			if (code == null)
			{
				return 0;
			}

			var emitter = new NativeCodeEmitter(code);
			emitter.Emit(0x53); // push rbx
			emitter.Emit(0x55); // push rbp
			emitter.Emit(0x57); // push rdi
			emitter.Emit(0x56); // push rsi
			emitter.Emit(0x41); emitter.Emit(0x54); // push r12
			emitter.Emit(0x41); emitter.Emit(0x55); // push r13
			emitter.Emit(0x41); emitter.Emit(0x56); // push r14
			emitter.Emit(0x41); emitter.Emit(0x57); // push r15
			EmitHostNonvolatileXmmSave(code, ref emitter.Offset);
			emitter.Emit(0x48); emitter.Emit(0x89); emitter.Emit(0xC8); // mov rax, rcx (frame: SysV arg 4, Win64 arg 1)
			emitter.Emit(0x4C); emitter.Emit(0x8B); emitter.Emit(0x90); // mov r10, [rax+disp32]
			emitter.Emit((uint)(ResumeFrameHostRspSlotIndex * sizeof(ulong)));
			emitter.Emit(0x49); emitter.Emit(0x89); emitter.Emit(0x22); // mov [r10], rsp
			// Every way back to the host restores the host's MXCSR and x87 control word from the
			// block (EmitHostFloatingPointControlRestore); the transfer stub loads the guest's.
			EmitHostFloatingPointControlSave(code, ref emitter.Offset);
			emitter.EmitMovR64Immediate(0x49, 0xBB, (ulong)transferStub); // mov r11, transfer stub
			emitter.Emit(0x41); emitter.Emit(0xFF); emitter.Emit(0xE3); // jmp r11
			Debug.Assert(emitter.Offset <= stubSize, "Guest resume entry stub exceeded its allocation.");

			uint oldProtect = 0;
			if (!VirtualProtect(code, stubSize, 32u, &oldProtect))
			{
				VirtualFree(code, 0u, 32768u);
				return 0;
			}

			FlushInstructionCache(GetCurrentProcess(), code, stubSize);
			Volatile.Write(ref _guestResumeEntryStub, (nint)code);
			return (nint)code;
		}
	}

	// Guest threads a stall snapshot lists; SHARPEMU_SNAPSHOT_MAX_THREADS=<n> raises it.
	private static readonly int SnapshotMaxThreads =
		int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_SNAPSHOT_MAX_THREADS"), out var snapshotThreads) && snapshotThreads > 0
			? snapshotThreads
			: 48;

	// The continuation trampoline is rebuilt on every blocked-thread resume.
	// Keep its tiny writer on the stack: capturing local emit functions create a
	// managed display-class allocation on this extremely hot path.
	private unsafe ref struct NativeCodeEmitter(byte* code)
	{
		private readonly byte* _code = code;
		public int Offset;

		public void Emit(byte value)
		{
			_code[Offset++] = value;
		}

		public void Emit(ushort value)
		{
			*(ushort*)(_code + Offset) = value;
			Offset += sizeof(ushort);
		}

		public void Emit(uint value)
		{
			*(uint*)(_code + Offset) = value;
			Offset += sizeof(uint);
		}

		private void Emit(ulong value)
		{
			*(ulong*)(_code + Offset) = value;
			Offset += sizeof(ulong);
		}

		public void EmitMovR64Immediate(byte rex, byte opcode, ulong value)
		{
			Emit(rex);
			Emit(opcode);
			Emit(value);
		}
	}

	private static ulong AlignDown(ulong value, ulong alignment)
	{
		if (alignment == 0)
		{
			return value;
		}
		return value & ~(alignment - 1);
	}

	private static unsafe void EmitByte(byte* code, ref int offset, byte value)
	{
		code[offset++] = value;
	}

	private static unsafe void EmitUInt32(byte* code, ref int offset, uint value)
	{
		*(uint*)(code + offset) = value;
		offset += sizeof(uint);
	}

	// R10 holds the host state block. The guest starts with its context's MXCSR and x87 control word (a new thread gets
	// the console's) instead of the host thread's, which the block keeps for every way back to the host: their control
	// bits are callee-saved on the host.
	private static unsafe void EmitFloatingPointControlSwitch(byte* code, ref int offset, uint mxcsr, ushort fpuControlWord)
	{
		ReadOnlySpan<byte> save = [0x41, 0x0F, 0xAE, 0x5A, HostMxcsrOffset, 0x41, 0xD9, 0x7A, HostFpuControlWordOffset]; // stmxcsr [r10+24]; fnstcw [r10+28]
		foreach (var value in save) EmitByte(code, ref offset, value);
		ReadOnlySpan<byte> storeMxcsr = [0x48, 0x83, 0xEC, 0x08, 0xC7, 0x04, 0x24]; // sub rsp,8; mov dword [rsp],imm32
		foreach (var value in storeMxcsr) EmitByte(code, ref offset, value);
		EmitUInt32(code, ref offset, mxcsr);
		ReadOnlySpan<byte> storeControlWord = [0x0F, 0xAE, 0x14, 0x24, 0x66, 0xC7, 0x04, 0x24]; // ldmxcsr [rsp]; mov word [rsp],imm16
		foreach (var value in storeControlWord) EmitByte(code, ref offset, value);
		EmitByte(code, ref offset, (byte)fpuControlWord);
		EmitByte(code, ref offset, (byte)(fpuControlWord >> 8));
		ReadOnlySpan<byte> load = [0xD9, 0x2C, 0x24, 0x48, 0x83, 0xC4, 0x08]; // fldcw [rsp]; add rsp,8
		foreach (var value in load) EmitByte(code, ref offset, value);
	}

	// R10 holds the host state block. Saves what EmitHostFloatingPointControlRestore loads, for an
	// entry that leaves the guest's control words to the transfer frame.
	private static unsafe void EmitHostFloatingPointControlSave(byte* code, ref int offset)
	{
		ReadOnlySpan<byte> save = [0x41, 0x0F, 0xAE, 0x5A, HostMxcsrOffset, 0x41, 0xD9, 0x7A, HostFpuControlWordOffset]; // stmxcsr [r10+24]; fnstcw [r10+28]
		foreach (var value in save) EmitByte(code, ref offset, value);
	}

	// R10 holds the host state block.
	private static unsafe void EmitHostFloatingPointControlRestore(byte* code, ref int offset)
	{
		ReadOnlySpan<byte> restore = [0x41, 0x0F, 0xAE, 0x52, HostMxcsrOffset, 0x41, 0xD9, 0x6A, HostFpuControlWordOffset]; // ldmxcsr [r10+24]; fldcw [r10+28]
		foreach (var value in restore) EmitByte(code, ref offset, value);
	}

	private static unsafe void EmitHostNonvolatileXmmSave(byte* code, ref int offset)
	{
		EmitByte(code, ref offset, 0x48);
		EmitByte(code, ref offset, 0x81);
		EmitByte(code, ref offset, 0xEC);
		EmitUInt32(code, ref offset, HostXmmSaveAreaSize);
		for (int xmm = 6; xmm <= 15; xmm++)
		{
			EmitMovdquRspXmm(code, ref offset, store: true, xmm, (byte)((xmm - 6) * 16));
		}
	}

	private static unsafe void EmitHostNonvolatileXmmRestore(byte* code, ref int offset)
	{
		for (int xmm = 6; xmm <= 15; xmm++)
		{
			EmitMovdquRspXmm(code, ref offset, store: false, xmm, (byte)((xmm - 6) * 16));
		}
		EmitByte(code, ref offset, 0x48);
		EmitByte(code, ref offset, 0x81);
		EmitByte(code, ref offset, 0xC4);
		EmitUInt32(code, ref offset, HostXmmSaveAreaSize);
	}

	private static unsafe void EmitMovdquRspXmm(byte* code, ref int offset, bool store, int xmm, byte displacement)
	{
		EmitByte(code, ref offset, 0xF3);
		if (xmm >= 8)
		{
			EmitByte(code, ref offset, 0x44);
		}
		EmitByte(code, ref offset, 0x0F);
		EmitByte(code, ref offset, store ? (byte)0x7F : (byte)0x6F);
		if (displacement < 0x80)
		{
			EmitByte(code, ref offset, (byte)(0x44 | ((xmm & 7) << 3)));
			EmitByte(code, ref offset, 0x24);
			EmitByte(code, ref offset, displacement);
		}
		else
		{
			EmitByte(code, ref offset, (byte)(0x84 | ((xmm & 7) << 3)));
			EmitByte(code, ref offset, 0x24);
			EmitUInt32(code, ref offset, displacement);
		}
	}

	private unsafe bool ExecuteEntry(CpuContext context, ulong entryPoint, bool moduleStart, out OrbisGen2Result result)
	{
		Console.Error.WriteLine($"[LOADER][INFO] ExecuteEntry starting at 0x{entryPoint:X16}");
		Console.Error.WriteLine($"[LOADER][INFO] RSP=0x{context[CpuRegister.Rsp]:X16}, RDI=0x{context[CpuRegister.Rdi]:X16}");
		SharpEmu.HLE.Host.HostLaneReservation.ApplyToGuestThread();
		ulong num = context[CpuRegister.Rsp];
		if (num == 0)
		{
			LastError = "Guest stack pointer is zero";
			result = OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
			return false;
		}
		Console.Error.WriteLine($"[LOADER][INFO] StackTop: 0x{num:X16}");
		const uint stubSize = 512u;
		void* ptr = VirtualAlloc(null, stubSize, 12288u, 4u);
		if (ptr == null)
		{
			LastError = "Failed to allocate executable memory for stub";
			result = OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
			return false;
		}
		void* hostRspStorage = NativeMemory.AllocZeroed((nuint)HostStackStateBytes);
		if (hostRspStorage == null)
		{
			VirtualFree(ptr, 0u, 32768u);
			LastError = "Failed to allocate writable host-RSP storage for stub";
			result = OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
			return false;
		}
		var previousActiveBackend = _activeExecutionBackend;
		var previousActiveContext = _activeCpuContext;
		var previousSentinel = _activeEntryReturnSentinelRip;
		var previousReturnSlotAddress = _activeGuestReturnSlotAddress;
		var previousForcedExit = _activeForcedGuestExit;
		var previousYieldRequested = _activeGuestThreadYieldRequested;
		var previousYieldReason = _activeGuestThreadYieldReason;
		nint previousHostRspSlotValue = TlsGetValue(_hostRspSlotTlsIndex);
		// Guest code runs natively on this thread; the managed CpuContext keeps whatever it was
		// entered with. The stall watchdog runs elsewhere, so record the host thread id here or it
		// has no way to reach the live registers.
		var previousExecutingHostThreadId = Interlocked.Exchange(
			ref _executingHostThreadId, unchecked((int)GetCurrentThreadId()));
		try
		{
			_activeExecutionBackend = this;
			_activeCpuContext = context;
			_activeEntryReturnSentinelRip = 0;
			_activeGuestReturnSlotAddress = 0;
			_activeForcedGuestExit = false;
			_activeGuestThreadYieldRequested = false;
			_activeGuestThreadYieldReason = null;
			BindTlsBase(context);
			ExecutionPlatform.RouteGuestFaultsOnCurrentThread();
			byte* ptr2 = (byte*)ptr;
			ulong num2 = (ulong)hostRspStorage;
			int num3 = 0;
			ptr2[num3++] = 83;
			ptr2[num3++] = 85;
			ptr2[num3++] = 87;
			ptr2[num3++] = 86;
			ptr2[num3++] = 65;
			ptr2[num3++] = 84;
			ptr2[num3++] = 65;
			ptr2[num3++] = 85;
			ptr2[num3++] = 65;
			ptr2[num3++] = 86;
			ptr2[num3++] = 65;
			ptr2[num3++] = 87;
			EmitHostNonvolatileXmmSave(ptr2, ref num3);
			ptr2[num3++] = 73;
			ptr2[num3++] = 186;
			*(ulong*)(ptr2 + num3) = num2;
			num3 += 8;
			ptr2[num3++] = 73;
			ptr2[num3++] = 137;
			ptr2[num3++] = 34;
			EmitFloatingPointControlSwitch(ptr2, ref num3, context.Mxcsr, context.FpuControlWord);
			EmitGuestStackBounds(ptr2, ref num3, context[CpuRegister.Rsp]);
			ptr2[num3++] = 72;
			ptr2[num3++] = 184;
			*(ulong*)(ptr2 + num3) = context[CpuRegister.Rsp];
			num3 += 8;
			ptr2[num3++] = 72;
			ptr2[num3++] = 137;
			ptr2[num3++] = 196;
			ptr2[num3++] = 72;
			ptr2[num3++] = 131;
			ptr2[num3++] = 236;
			ptr2[num3++] = 8;
			ptr2[num3++] = 72;
			ptr2[num3++] = 189;
			*(ulong*)(ptr2 + num3) = context[CpuRegister.Rbp];
			num3 += 8;
			ptr2[num3++] = 72;
			ptr2[num3++] = 184;
			*(ulong*)(ptr2 + num3) = context[CpuRegister.Rdi];
			num3 += 8;
			ptr2[num3++] = 72;
			ptr2[num3++] = 137;
			ptr2[num3++] = 199;
			ptr2[num3++] = 72;
			ptr2[num3++] = 184;
			*(ulong*)(ptr2 + num3) = context[CpuRegister.Rsi];
			num3 += 8;
			ptr2[num3++] = 72;
			ptr2[num3++] = 137;
			ptr2[num3++] = 198;
			ptr2[num3++] = 72;
			ptr2[num3++] = 184;
			*(ulong*)(ptr2 + num3) = context[CpuRegister.Rdx];
			num3 += 8;
			ptr2[num3++] = 72;
			ptr2[num3++] = 137;
			ptr2[num3++] = 194;
			ptr2[num3++] = 72;
			ptr2[num3++] = 184;
			*(ulong*)(ptr2 + num3) = context[CpuRegister.Rcx];
			num3 += 8;
			ptr2[num3++] = 72;
			ptr2[num3++] = 137;
			ptr2[num3++] = 193;
			ptr2[num3++] = 72;
			ptr2[num3++] = 184;
			*(ulong*)(ptr2 + num3) = entryPoint;
			num3 += 8;
			ptr2[num3++] = byte.MaxValue;
			ptr2[num3++] = 208;
			int num4 = num3 + 4;
			ptr2[num3++] = 72;
			ptr2[num3++] = 131;
			ptr2[num3++] = 196;
			ptr2[num3++] = 8;
			ptr2[num3++] = 73;
			ptr2[num3++] = 186;
			*(ulong*)(ptr2 + num3) = num2;
			num3 += 8;
			ptr2[num3++] = 73;
			ptr2[num3++] = 139;
			ptr2[num3++] = 34;
			EmitHostStackBounds(ptr2, ref num3, save: false);
			EmitHostFloatingPointControlRestore(ptr2, ref num3);
			EmitHostNonvolatileXmmRestore(ptr2, ref num3);
			ptr2[num3++] = 65;
			ptr2[num3++] = 95;
			ptr2[num3++] = 65;
			ptr2[num3++] = 94;
			ptr2[num3++] = 65;
			ptr2[num3++] = 93;
			ptr2[num3++] = 65;
			ptr2[num3++] = 92;
			ptr2[num3++] = 94;
			ptr2[num3++] = 95;
			ptr2[num3++] = 93;
			ptr2[num3++] = 91;
			ptr2[num3++] = 195;
			ulong value = (ulong)ptr + (ulong)num4;
			ActiveEntryReturnSentinelRip = (ulong)_guestReturnStub;
			_activeGuestReturnSlotAddress = context[CpuRegister.Rsp] - 16uL;
			if (!context.TryWriteUInt64(context[CpuRegister.Rsp], value))
			{
				LastError = $"Failed to patch native return sentinel at 0x{context[CpuRegister.Rsp]:X16}";
				result = OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
				return false;
			}
			uint num5 = default(uint);
			if (!VirtualProtect(ptr, stubSize, 32u, &num5))
			{
				LastError = "Failed to seal native entry stub execute-read";
				result = OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
				return false;
			}
			FlushInstructionCache(GetCurrentProcess(), ptr, stubSize);
			if (_hostRspSlotStorage != 0)
			{
				*(ulong*)_hostRspSlotStorage = num2;
			}
			if (!TlsSetValue(_hostRspSlotTlsIndex, (nint)num2))
			{
				LastError = "Failed to bind host-RSP storage for native entry stub";
				result = OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
				return false;
			}
			if (string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_SENTINEL_PROBE"), "1", StringComparison.Ordinal))
			{
				Console.Error.WriteLine("[LOADER][INFO] Running unresolved sentinel probe...");
				CallNativeEntry((void*)65534);
				Console.Error.WriteLine("[LOADER][INFO] Sentinel probe returned.");
			}
			Console.Error.WriteLine("[LOADER][INFO] Calling guest entry...");
			_mainExecutionThreadHandle = OpenThreadForContext(GetCurrentThreadId());
			_mainExecutionThreadId = unchecked((int)GetCurrentThreadId());
			StartStallWatchdog();
			StartReadyThreadDispatcher();
			StartIdleThreadMonitor();
			StartGuestCpuCensus();
			ulong num6 = ulong.MaxValue;
			var nativeReturned = false;
			try
			{
				Volatile.Write(ref _hostShutdownEntryInFlight, 1);
				try
				{
					num6 = _translation is null ? CallNativeEntry(ptr) : RunTranslatedEntry(_translation, context, entryPoint);
					nativeReturned = true;
				}
				finally { Volatile.Write(ref _hostShutdownEntryInFlight, 0); }
				Console.Error.WriteLine($"[LOADER][INFO] Guest returned: {num6}");
				// A host stop has already invalidated the session. Draining guest
				// continuations here can re-enter a blocked HLE call after its owner
				// has exited, preventing the embedded GUI from receiving its exit
				// callback. A module start has nothing to wait for: its threads live on with the process.
				if (!ActiveForcedGuestExit && !moduleStart)
				{
					PumpUntilGuestThreadsIdle(context, "entry_return");
				}
			}
			catch (AccessViolationException ex)
			{
				Console.Error.WriteLine("[LOADER][ERROR] Access Violation during execution: " + ex.Message);
				Console.Error.WriteLine("[LOADER][ERROR] This usually means:");
				Console.Error.WriteLine("  1. Invalid memory access in guest code");
				Console.Error.WriteLine("  2. Unpatched import/TLS call");
				Console.Error.WriteLine("  3. Stack corruption");
				if (string.IsNullOrEmpty(LastError)) LastError = "Access Violation during execution: " + ex.Message;
				nativeReturned = false;
				num6 = ulong.MaxValue;
			}
			catch (Exception ex2)
			{
				Console.Error.WriteLine("[LOADER][ERROR] Exception during execution: " + ex2.GetType().Name + ": " + ex2.Message);
				nativeReturned = false;
				LastError = "Exception during execution: " + ex2.GetType().Name + ": " + ex2.Message;
				num6 = ulong.MaxValue;
			}
			return CompleteNativeEntryResult(num6, nativeReturned, out result);
		}
		finally
		{
			Interlocked.Exchange(ref _mainExecutionThreadHandle, null)?.Dispose();
			StopIdleThreadMonitor();
			StopGuestCpuCensus();
			StopReadyThreadDispatcher();
			StopStallWatchdog();
			ActiveEntryReturnSentinelRip = 0uL;
			TlsSetValue(_hostRspSlotTlsIndex, previousHostRspSlotValue);
			Volatile.Write(ref _executingHostThreadId, previousExecutingHostThreadId);
			if (_hostRspSlotStorage != 0)
			{
				*(long*)_hostRspSlotStorage = 0L;
			}
			RestoreActiveExecutionThread(
				previousActiveBackend,
				previousActiveContext,
				previousSentinel,
				previousReturnSlotAddress,
				previousForcedExit,
				previousYieldRequested,
				previousYieldReason);
			NativeMemory.Free(hostRspStorage);
			VirtualFree(ptr, 0u, 32768u);
		}
	}


	private void MarkExecutionProgress()
	{
		Volatile.Write(ref _lastProgressTimestamp, Stopwatch.GetTimestamp());
	}

	private static int GetStallWatchdogSeconds()
	{
		if (int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_STALL_WATCHDOG_SECONDS"), out var result))
		{
			return Math.Max(0, result);
		}
		return 20;
	}

	// How many times the watchdog's period a stall must last before it ends the run: the
	// one-minute load average per core, from one up to eight. The period is for a host
	// with a core to spare per runnable thread, and a guest phase that makes no import
	// call for seconds (Demon's Souls' resource-dependency pass) took over twenty under a
	// load of a hundred and fifty on ten cores. A host without a load average keeps one.
	private static double GetStallWatchdogLoadFactor()
	{
		var load = ExecutionPlatform.HostLoadAverage;
		if (!double.IsFinite(load) || load <= 0)
		{
			return 1.0;
		}

		return Math.Clamp(load / Math.Max(Environment.ProcessorCount, 1), 1.0, 8.0);
	}


	private void StartStallWatchdog() => RunStallWatchdog(GetStallWatchdogSeconds(), Environment.Exit);

	// What the watchdog asks whether the GPU side is getting on; a test gives the backend one of its own.
	internal GuestGpuProgress GpuProgress { get; init; } = GuestGpuProgress.Shared;

	// endRun ends the process with an exit code; a test counts the calls instead.
	internal void RunStallWatchdog(int stallWatchdogSeconds, Action<int> endRun)
	{
		if (stallWatchdogSeconds <= 0 || _stallWatchdogThread != null)
		{
			return;
		}
		_stallWatchdogStop = false;

		// A synchronous HLE call can legitimately run past the stall window
		// (e.g. a first-boot asset-tree index) without the guest being stuck.
		// Let it refresh the same "last progress" timestamp the watchdog
		// checks, instead of only ever being reset by import dispatch.
		GuestThreadExecution.HostWorkProgressObserved += MarkExecutionProgress;

		// Woken threads are driven by SharpEmu-ReadyDispatch (gate pulses) and deadlines by
		// the guest timer service, so no polling dispatcher runs here.

		long num = (long)((double)stallWatchdogSeconds * Stopwatch.Frequency);
		int periodicSnapshotSeconds =
			int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_PERIODIC_SNAPSHOT_SECONDS"), out var pss)
				? Math.Max(0, pss)
				: 0;
		long periodicSnapshotTicks = (long)((double)periodicSnapshotSeconds * Stopwatch.Frequency);
		long lastPeriodicSnapshot = Stopwatch.GetTimestamp();
		// The guest's last progress of its own, and what the count was last moved on to for the GPU side's: the report
		// says how long the guest was silent, not how long since either side did something.
		long silentSince = 0;
		long countedFrom = 0;
		_stallWatchdogThread = new Thread(new ThreadStart(delegate
		{
			while (!_stallWatchdogStop)
			{
				Thread.Sleep(200);
				if (_stallWatchdogStop)
				{
					break;
				}
				if (GuestExecutionPause.IsEngaged)
				{
					MarkExecutionProgress();
					continue;
				}
				if (periodicSnapshotTicks > 0 &&
					Stopwatch.GetTimestamp() - lastPeriodicSnapshot >= periodicSnapshotTicks)
				{
					lastPeriodicSnapshot = Stopwatch.GetTimestamp();
					Console.Error.WriteLine("[LOADER][ERROR] --- periodic snapshot ---");
					LogStallWatchdogSnapshot("ERROR");
					LogStallWaits("ERROR");
					Console.Error.Flush();
				}
				// Sampled on every pass, as the sample dates the work it finds done.
				var gpu = GpuProgress.Sample();
				var progress = Volatile.Read(ref _lastProgressTimestamp);
				var now = Stopwatch.GetTimestamp();
				if (progress != countedFrom)
				{
					silentSince = progress;
				}
				long num2 = now - progress;
				if (num2 < num)
				{
					continue;
				}
				if (HasReadyGuestThread())
				{
					Console.Error.WriteLine(
						$"[LOADER][WARN] No import progress for {stallWatchdogSeconds}s, but a guest thread is ready; dispatcher will resume it.");
					LogStallWatchdogSnapshot("WARN");
					Console.Error.Flush();
					MarkExecutionProgress();
					continue;
				}
				if (IsExpectedBlockingImportStall(out var blockingNid, out var blockingName))
				{
					Console.Error.WriteLine(
						$"[LOADER][WARN] No import progress for {stallWatchdogSeconds}s while waiting in {blockingName} ({blockingNid}); continuing.");
					LogStallWatchdogSnapshot("WARN");
					Console.Error.Flush();
					MarkExecutionProgress();
					continue;
				}
				if (AreAllLiveGuestThreadsExpectedlyBlocked())
				{
					Console.Error.WriteLine(
						$"[LOADER][WARN] No import progress for {stallWatchdogSeconds}s, but every live guest thread is parked in an expected blocking primitive; continuing.");
					LogStallWatchdogSnapshot("WARN");
					Console.Error.Flush();
					MarkExecutionProgress();
					continue;
				}
				// The guest waits for its frame without a call, and the clock hold keeps its other threads' sleeps and
				// audio pushes from returning, for as long as the GPU side takes. That is a stall only once the GPU side
				// has done nothing for the period either: the count goes on from its last progress.
				var gpuProgress = gpu.LastProgress;
				if (gpuProgress != 0 && now - gpuProgress < num)
				{
					Console.Error.WriteLine(
						$"[LOADER][WARN] No import progress for {StallSeconds(silentSince, now)}s, but the GPU side is still working ({gpu.Describe(now)}); continuing.");
					Console.Error.Flush();
					if (Interlocked.CompareExchange(ref _lastProgressTimestamp, gpuProgress, progress) == progress)
					{
						countedFrom = gpuProgress;
					}
					continue;
				}
				var loadFactor = GetStallWatchdogLoadFactor();
				if (num2 < (long)(num * loadFactor))
				{
					continue;
				}
				if (Interlocked.Exchange(ref _stallWatchdogTriggered, 1) != 0)
				{
					continue;
				}
				// Only named: a frame waiting for the host is no reason to go on by itself. A compile that gets anywhere is
				// GPU progress above, and one that hangs, or a wait for a stuck GPU thread, must not keep the run alive.
				var heldFrames = HostCompileStall.Shared.HeldFramesRecently(out var frameWait)
					? $"a frame has waited for the host for {frameWait.TotalSeconds.ToString("F1", System.Globalization.CultureInfo.InvariantCulture)}s"
					: "no frame was waiting for the host";
				LastError = $"Execution stalled with no import progress for {StallSeconds(silentSince, now)}s " +
					$"(period={stallWatchdogSeconds}s load_factor={loadFactor:F1} imports={Volatile.Read(ref _importDispatchCount)}); " +
					$"the GPU side did nothing for the period either ({gpu.Describe(now)}), and {heldFrames}.";
				Console.Error.WriteLine("[LOADER][ERROR] " + LastError);
				LogStallWatchdogSnapshot("ERROR");
				LogStallWaits("ERROR");
				Console.Error.Flush();
				// The GPU side may have taken seconds to describe itself, and the run may have been closed meanwhile.
				if (_stallWatchdogStop)
				{
					return;
				}
				endRun(4);
			}
		}))
		{
			IsBackground = true,
			Name = "SharpEmu-StallWatchdog"
		};
		_stallWatchdogThread.Start();
	}

	private static string StallSeconds(long since, long now) =>
		((now - since) / (double)Stopwatch.Frequency).ToString("F0", System.Globalization.CultureInfo.InvariantCulture);

	private bool HasReadyGuestThread()
	{
		using (LockGate("HasReadyGuestThread"))
		{
			foreach (var thread in _guestThreads.Values)
			{
				if (thread.State is GuestThreadRunState.Ready)
				{
					return true;
				}
			}
		}

		return false;
	}

	// A thread parked in a blocking wait is idle by design, not stalled.
	private bool IsExpectedBlockingImportStall(out string nid, out string name)
	{
		nid = string.Empty;
		name = string.Empty;
		var cpuContext = _cpuContext;
		if (cpuContext is null)
		{
			return false;
		}

		var importAddress = cpuContext.Rip & 0xFFFFFFFFFFFFFFF0uL;
		foreach (var entry in _importEntries)
		{
			if (entry.Address != importAddress)
			{
				continue;
			}

			nid = entry.Nid;
			name = _moduleManager.TryGetExport(nid, out var export)
				? $"{export.LibraryName}:{export.Name}"
				: nid;
			return nid is
				"Op8TBGY5KHg" or // pthread_cond_wait
				"27bAgiJmOh0" or // pthread_cond_timedwait
				"fzyMKs9kim0" or // sceKernelWaitEqueue
				"Vo5V8KAwCmk";   // sceSystemServiceHideSplashScreen: held while the shader prewarm runs
		}

		return false;
	}

	private bool AreAllLiveGuestThreadsExpectedlyBlocked()
	{
		using (LockGate("AreAllLiveGuestThreadsExpectedlyBlocked"))
		{
			var sawBlockedThread = false;
			foreach (var thread in _guestThreads.Values)
			{
				if (thread.State is GuestThreadRunState.Exited or GuestThreadRunState.Faulted or GuestThreadRunState.Parked)
				{
					continue;
				}

				if (thread.State != GuestThreadRunState.Blocked)
				{
					return false;
				}

				if (Volatile.Read(ref thread.LastImportNid) is not (
					"Op8TBGY5KHg" or // pthread_cond_wait
					"27bAgiJmOh0" or // pthread_cond_timedwait
					"WKAXJ4XBPQ4" or // scePthreadCondWait
					"BmMjYxmew1w" or // scePthreadCondTimedwait
					"fzyMKs9kim0" or // sceKernelWaitEqueue
					"Zxa0VhQVTsk"))  // sceKernelWaitSema
				{
					return false;
				}

				sawBlockedThread = true;
			}

			return sawBlockedThread;
		}
	}

	private void StopStallWatchdog()
	{
		_stallWatchdogStop = true;
		Thread? stallWatchdogThread = _stallWatchdogThread;
		if (stallWatchdogThread == null)
		{
			return;
		}
		if (!ReferenceEquals(Thread.CurrentThread, stallWatchdogThread))
		{
			try
			{
				stallWatchdogThread.Join(300);
			}
			catch
			{
			}
		}
		_stallWatchdogThread = null;
	}

	private bool _watchReleasedDeadlines;
	private bool _clockResumeSubscribed;
	private bool _checkReleasedDeadlines;
	private int _clockPulsePending;

	private void SetClockResumeSubscriptionLocked(bool enabled)
	{
		if (enabled == _clockResumeSubscribed) return;
		if (enabled) GuestClockHold.Resumed += OnGuestClockResumed;
		else GuestClockHold.Resumed -= OnGuestClockResumed;
		_clockResumeSubscribed = enabled;
	}

	private void OnGuestClockResumed()
	{
		if (Monitor.TryEnter(_guestThreadGate))
		{
			try { SignalClockReleaseLocked(); }
			finally { Monitor.Exit(_guestThreadGate); }
			return;
		}

		// A guest wake can hold the gate while waiting for the render worker.
		if (Interlocked.Exchange(ref _clockPulsePending, 1) == 0)
			SharpEmu.Libs.Kernel.GuestTimerThread.Shared.Post(PulseReleasedDeadlines);
	}

	private void PulseReleasedDeadlines()
	{
		lock (_guestThreadGate)
		{
			Interlocked.Exchange(ref _clockPulsePending, 0);
			SignalClockReleaseLocked();
		}
	}

	private void SignalClockReleaseLocked()
	{
		if (!_clockResumeSubscribed) return;
		_checkReleasedDeadlines = true;
		Monitor.PulseAll(_guestThreadGate);
	}

	private void NotifyRestoredDeadlineLocked(GuestThreadState thread)
	{
		// Release may have happened before the continuation became visible, including during exception delivery.
		if (!_watchReleasedDeadlines || thread.BlockDeadlineTimestamp == 0 ||
			thread.DeadlineClockGeneration == IGuestThreadBlockWaiter.NoGuestClockDeadline)
			return;

		var generation = GuestClockHold.Generation;
		var remaining = thread.BlockWaiter!.RemainingTimeoutTicks(generation);

		SetClockResumeSubscriptionLocked(true);
		// Recheck after subscribing so a release racing the park cannot be lost.
		if (remaining >= 0 || generation != GuestClockHold.Generation)
		{
			_checkReleasedDeadlines = true;
			Monitor.PulseAll(_guestThreadGate);
		}
	}

	private int CheckReleasedDeadlinesLocked()
	{
		// With the periodic dispatcher disabled, service only deadlines affected by a clock hold.
		// The final resume signals this monitor again when a new hold interrupts the interval.
		var next = long.MaxValue;
		var now = Stopwatch.GetTimestamp();
		var generation = GuestClockHold.Generation;
		if ((generation & 1) == 0)
		{
			var hasFiniteWait = false;
			foreach (var thread in _guestThreads.Values)
			{
				if (thread.State != GuestThreadRunState.Blocked || !thread.HasBlockedContinuation ||
					thread.BlockDeadlineTimestamp == 0 || thread.DeadlineClockGeneration == IGuestThreadBlockWaiter.NoGuestClockDeadline)
					continue;
				var remaining = thread.BlockWaiter!.RemainingTimeoutTicks(generation);
				if (remaining < 0)
				{
					hasFiniteWait = true;
					continue;
				}
				remaining = Math.Max(remaining, thread.BlockDeadlineTimestamp - now);
				if (remaining <= 0)
				{
					thread.BlockWaiter.TryWake();
					ReadyTimedOutThreadLocked(thread);
				}
				else
				{
					hasFiniteWait = true;
					next = Math.Min(next, remaining);
				}
			}
			SetClockResumeSubscriptionLocked(hasFiniteWait);
		}
		_checkReleasedDeadlines = next != long.MaxValue;
		return _checkReleasedDeadlines
			? (int)Math.Clamp(Math.Ceiling(next * 1000.0 / Stopwatch.Frequency), 1, int.MaxValue)
			: Timeout.Infinite;
	}

	// Ready work must not depend on another guest import to start execution.
	private void StartReadyThreadDispatcher()
	{
		if (_readyDispatchThread != null)
		{
			return;
		}
		var logSnapshots = string.Equals(
			Environment.GetEnvironmentVariable("SHARPEMU_LOG_GUEST_THREAD_SNAPSHOTS"),
			"1",
			StringComparison.Ordinal);
		var nextSnapshotTimestamp = Stopwatch.GetTimestamp() + Stopwatch.Frequency;
		// SHARPEMU_LOG_GUEST_THREAD_SNAPSHOTS=changes prints a thread only when what it is doing changed.
		var snapshotsOnChange = string.Equals(
			Environment.GetEnvironmentVariable("SHARPEMU_LOG_GUEST_THREAD_SNAPSHOTS"),
			"changes",
			StringComparison.Ordinal);
		logSnapshots |= snapshotsOnChange;
		var lastSnapshots = new Dictionary<ulong, string>();
		var snapshotsStarted = Environment.TickCount64;
		_readyDispatchStop = false;
		lock (_guestThreadGate)
		{
			_watchReleasedDeadlines = _stallWatchdogThread is null;
			if (_watchReleasedDeadlines)
			{
				foreach (var thread in _guestThreads.Values)
					if (thread.State == GuestThreadRunState.Blocked) NotifyRestoredDeadlineLocked(thread);
			}
		}
		_readyDispatchThread = SharpEmu.HLE.Host.HostHelperThread.Start("SharpEmu-ReadyDispatch", 4 * 1024 * 1024, delegate
		{
			while (!_readyDispatchStop)
			{
				GuestThreadState? readyThread;
				lock (_guestThreadGate)
				{
					if (_readyDispatchStop) break;
					var waitMilliseconds = _checkReleasedDeadlines ? CheckReleasedDeadlinesLocked() : Timeout.Infinite;
					if (!TryClaimReadyGuestThreadLocked(out readyThread))
					{
						// Queue checks and notifications share this gate to prevent lost wakes.
						if (logSnapshots && (waitMilliseconds < 0 || waitMilliseconds > 1000)) waitMilliseconds = 1000;
						Monitor.Wait(_guestThreadGate, waitMilliseconds);
					}
				}
				if (readyThread is not null)
				{
					ScheduleGuestThreadExecution(readyThread, "ready-dispatch");
				}
				if (logSnapshots && Stopwatch.GetTimestamp() >= nextSnapshotTimestamp)
				{
					lock (_guestThreadGate)
					{
						foreach (var thread in _guestThreads.Values)
						{
							// What the thread is doing, without its import count: a thread is printed again only when
							// that changes, so a run of hundreds of threads logs their transitions, not a census a second.
							var doing =
								$"state={thread.State} executor={thread.ExecutorActive} " +
								$"nid={Volatile.Read(ref thread.LastImportNid) ?? "none"} " +
								$"ret=0x{Volatile.Read(ref thread.LastReturnRip):X16} " +
								$"block={thread.BlockReason ?? "none"} " +
								$"wake={thread.BlockWakeKey ?? "none"}";
							if (snapshotsOnChange &&
								lastSnapshots.TryGetValue(thread.ThreadHandle, out var previous) && previous == doing)
							{
								continue;
							}

							lastSnapshots[thread.ThreadHandle] = doing;
							Console.Error.WriteLine(
								$"[LOADER][TRACE] guest_thread.snapshot t={Environment.TickCount64 - snapshotsStarted}ms " +
								$"handle=0x{thread.ThreadHandle:X16} name='{thread.Name}' {doing} " +
								$"imports={Interlocked.Read(ref thread.ImportCount)} " +
								$"host_managed={thread.HostThread?.ManagedThreadId ?? 0} " +
								$"host_tid={Volatile.Read(ref thread.HostThreadId)}");
						}
					}
					nextSnapshotTimestamp = Stopwatch.GetTimestamp() + Stopwatch.Frequency;
				}
			}
		});
	}

	private void StopReadyThreadDispatcher()
	{
		lock (_guestThreadGate)
		{
			_readyDispatchStop = true;
			// A held deadline (WakeExpiredBlockedGuestThread) subscribes even while the stall watchdog runs.
			SetClockResumeSubscriptionLocked(false);
			_watchReleasedDeadlines = false;
			_checkReleasedDeadlines = false;
			Monitor.PulseAll(_guestThreadGate);
		}
		var readyDispatchThread = _readyDispatchThread;
		if (readyDispatchThread == null)
		{
			return;
		}
		if (!readyDispatchThread.IsCurrentThread)
		{
			try
			{
				readyDispatchThread.Join(Timeout.InfiniteTimeSpan);
			}
			catch
			{
			}
		}
		_readyDispatchThread = null;
	}

	private void EnqueueReadyGuestThreadLocked(GuestThreadState thread, string? source = null)
	{
		ProfileGuestThreadReady(thread, source);
		_readyGuestThreads.Enqueue(thread);
		// All queue and count mutations hold this gate. Publish the count to lock-free readers.
		Volatile.Write(ref _readyGuestThreadCount, _readyGuestThreadCount + 1);
		Monitor.PulseAll(_guestThreadGate);
	}

	// Dequeue every currently-ready guest thread and start a native thread for
	// each, mirroring Pump's dispatch step. Dequeue and the Ready->Running
	// transition happen under _guestThreadGate, so this races safely with a
	// concurrent Pump: each ready thread is claimed once (the State check skips
	// any that another dispatcher already took).
	private void DispatchReadyGuestThreads()
	{
		while (true)
		{
			GuestThreadState? thread = null;
			lock (_guestThreadGate)
			{
				_ = TryClaimReadyGuestThreadLocked(out thread);
			}

			if (thread == null)
			{
				return;
			}

			ScheduleGuestThreadExecution(thread, "ready-dispatch");
		}
	}

	private void ScheduleGuestThreadExecution(GuestThreadState thread, string reason)
	{
		// The runner is created once under the gate and never replaced, so a set reference
		// can be used without taking the gate again.
		var runner = thread.ExecutionRunner;
		if (runner is null)
		{
			lock (_guestThreadGate)
			{
				runner = thread.ExecutionRunner ??= new GuestExecutionRunner(
					thread.ThreadHandle,
					thread.Name,
					MapGuestThreadPriority(thread.Priority),
					thread.Priority);
			}
		}
		ProfileGuestThreadScheduled(thread);
		runner.Schedule(() =>
		{
			SharpEmu.HLE.Host.GuestThreadQosPolicy.ApplyPendingForCurrentThread(thread.ThreadHandle);
			RunGuestThread(thread, reason);
		});
	}

	// Caller must hold _guestThreadGate. A guest wait can be satisfied before
	// RunGuestThread has finished restoring its host/TLS state, so Ready alone
	// is not sufficient to authorize another executor. ExecutorActive is the
	// scheduler's authoritative single-owner token and covers both asynchronous
	// host threads and synchronous Pump("entry_return") execution.
	private bool TryClaimReadyGuestThreadLocked(out GuestThreadState? thread)
	{
		thread = null;
		var candidatesToInspect = _readyGuestThreads.Count;
		for (var index = 0; index < candidatesToInspect; index++)
		{
			var candidate = _readyGuestThreads.Dequeue();
			Interlocked.Decrement(ref _readyGuestThreadCount);
			if (candidate.State != GuestThreadRunState.Ready)
			{
				continue;
			}

			if (candidate.ExecutorActive)
			{
				RecordGuestThreadFlow(candidate, GuestThreadFlowProfile.EventKind.ClaimDeferred);
				_readyGuestThreads.Enqueue(candidate);
				Interlocked.Increment(ref _readyGuestThreadCount);
				candidate.ExecutorClaimDeferrals++;
				if (_logGuestThreads &&
					(candidate.ExecutorClaimDeferrals <= 4 ||
					(candidate.ExecutorClaimDeferrals & (candidate.ExecutorClaimDeferrals - 1)) == 0))
				{
					Console.Error.WriteLine(
						$"[LOADER][TRACE] guest_threads.defer_active_executor " +
						$"handle=0x{candidate.ThreadHandle:X16} name='{candidate.Name}' " +
						$"host_managed={candidate.HostThread?.ManagedThreadId ?? 0} " +
						$"host_tid={Volatile.Read(ref candidate.HostThreadId)} " +
						$"deferrals={candidate.ExecutorClaimDeferrals}");
				}
				continue;
			}

			candidate.ExecutorActive = true;
			candidate.State = GuestThreadRunState.Running;
			ProfileGuestThreadClaimed(candidate);
			thread = candidate;
			return true;
		}

		return false;
	}

	// Logged at the level of the report it follows: a wait the watchdog recognizes as expected warns, a stall is an error.
	private void LogStallWatchdogSnapshot(string level)
	{
		try
		{
			var cpuContext = _cpuContext;
			if (cpuContext is null)
			{
				return;
			}
			// Guest code executes natively, so the managed context still holds the values execution
			// was entered with - reporting its RIP names the entry point, not where the guest is
			// stuck. Suspend the executing host thread and read the live registers instead; fall
			// back to the managed context only when that thread cannot be reached.
			ulong rip;
			ulong rsp;
			var executingHostThreadId = Volatile.Read(ref _executingHostThreadId);
			if (TryCaptureHostThreadContext(executingHostThreadId, out var live))
			{
				rip = live.Rip;
				rsp = live.Rsp;
				Console.Error.WriteLine(
					$"[LOADER][{level}] Stall snapshot: rip=0x{rip:X16} rsp=0x{rsp:X16} rbp=0x{live.Rbp:X16} " +
					$"rax=0x{live.Rax:X16} rbx=0x{live.Rbx:X16} rcx=0x{live.Rcx:X16} rdx=0x{live.Rdx:X16} " +
					$"source=live host_tid={executingHostThreadId} entry_rip=0x{cpuContext.Rip:X16}");
			}
			else
			{
				rip = cpuContext.Rip;
				rsp = cpuContext[CpuRegister.Rsp];
				Console.Error.WriteLine(
					$"[LOADER][{level}] Stall snapshot: rip=0x{rip:X16} rsp=0x{rsp:X16} rbp=0x{cpuContext[CpuRegister.Rbp]:X16} " +
					$"rax=0x{cpuContext[CpuRegister.Rax]:X16} rbx=0x{cpuContext[CpuRegister.Rbx]:X16} " +
					$"rcx=0x{cpuContext[CpuRegister.Rcx]:X16} rdx=0x{cpuContext[CpuRegister.Rdx]:X16} " +
					$"rsi=0x{cpuContext[CpuRegister.Rsi]:X16} rdi=0x{cpuContext[CpuRegister.Rdi]:X16} " +
					$"source=entry-context host_tid={executingHostThreadId} " +
					"(registers are as execution was entered, not where it is stopped)");
			}
			ulong num = rip & 0xFFFFFFFFFFFFFFF0uL;
			for (int i = 0; i < _importEntries.Length; i++)
			{
				if (_importEntries[i].Address != num)
				{
					continue;
				}
				string text = _importEntries[i].Nid;
				if (_moduleManager.TryGetExport(text, out ExportedFunction export))
				{
					Console.Error.WriteLine($"[LOADER][{level}] Stall import-stub: rip=0x{num:X16} nid={text} -> {export.LibraryName}:{export.Name}");
				}
				else
				{
					Console.Error.WriteLine($"[LOADER][{level}] Stall import-stub: rip=0x{num:X16} nid={text}");
				}
				break;
			}
			Span<byte> destination = stackalloc byte[16];
			if (cpuContext.Memory.TryRead(rip, destination))
			{
				Console.Error.WriteLine($"[LOADER][{level}] Stall bytes @rip: {BitConverter.ToString(destination.ToArray()).Replace("-", " ")}");
			}
			else if (cpuContext.Memory.TryRead(num, destination))
			{
				Console.Error.WriteLine($"[LOADER][{level}] Stall bytes @rip_align: {BitConverter.ToString(destination.ToArray()).Replace("-", " ")}");
			}
			if (rsp != 0 && cpuContext.TryReadUInt64(rsp, out var value) && cpuContext.TryReadUInt64(rsp + 8, out var value2))
			{
				Console.Error.WriteLine($"[LOADER][{level}] Stall stack: [rsp]=0x{value:X16} [rsp+8]=0x{value2:X16}");
				// Two words name the wait, not who waits: the guest image addresses further up the
				// stack are the caller chain (return-address candidates, so a few are stale).
				var chain = new System.Text.StringBuilder();
				for (ulong offset = 0, found = 0; offset < 0x1000 && found < 32; offset += 8)
				{
					if (!cpuContext.TryReadUInt64(rsp + offset, out var word))
					{
						break;
					}

					if (word >= GuestImageBase && word < GuestImageLimit)
					{
						chain.Append($" +0x{offset:X}=app+0x{word - GuestImageBase:X}");
						found++;
					}
				}

				if (chain.Length != 0)
				{
					Console.Error.WriteLine($"[LOADER][{level}] Stall stack chain:{chain}");
				}
			}

			LogMainThreadStallContext(level);
			LogSnapshotPeeks();
			var threads = SnapshotGuestThreads();
			if (threads.Length != 0)
			{
				var logged = 0;
				foreach (var thread in threads)
				{
					var hostThreadId = Volatile.Read(ref thread.HostThreadId);
					var hostContextText = string.Empty;
					if (TryCaptureHostThreadContext(hostThreadId, out var hostContext))
					{
						hostContextText =
							$" host_tid={hostThreadId} host_rip=0x{hostContext.Rip:X16} host_rsp=0x{hostContext.Rsp:X16} " +
							$"host_rbp=0x{hostContext.Rbp:X16} host_rax=0x{hostContext.Rax:X16} host_rbx=0x{hostContext.Rbx:X16} " +
							$"host_rcx=0x{hostContext.Rcx:X16} host_rdx=0x{hostContext.Rdx:X16}";
					}
					else if (hostThreadId != 0)
					{
						hostContextText = $" host_tid={hostThreadId} host_ctx=unavailable";
					}

					Console.Error.WriteLine(
						$"[LOADER][{level}] Stall guest-thread: handle=0x{thread.ThreadHandle:X16} name='{thread.Name}' " +
						$"state={thread.State} imports={Interlocked.Read(ref thread.ImportCount)} " +
						$"nid={Volatile.Read(ref thread.LastImportNid) ?? "none"} ret=0x{Volatile.Read(ref thread.LastReturnRip):X16} " +
						$"rdi=0x{Volatile.Read(ref thread.LastImportRdi):X16} rsi=0x{Volatile.Read(ref thread.LastImportRsi):X16} " +
						$"rdx=0x{Volatile.Read(ref thread.LastImportRdx):X16} block={thread.BlockReason ?? "none"}{hostContextText}");
					logged++;
					if (logged >= SnapshotMaxThreads && threads.Length > logged)
					{
						Console.Error.WriteLine($"[LOADER][{level}] Stall guest-thread: ... {threads.Length - logged} more");
						break;
					}
				}
			}
		}
		catch
		{
		}
	}


	// Native TLS and raw thread primitives come from the registered execution
	// platform (W10): kernel32 on Windows, pthread keys on POSIX. The engine
	// itself holds no OS declaration for them.
	private static uint TlsAlloc() => ReservedTlsSlots.Take();

	private static bool TlsFree(uint dwTlsIndex) => ExecutionPlatform.FreeTlsSlot(dwTlsIndex);

	private static bool TlsSetValue(uint dwTlsIndex, nint lpTlsValue) =>
		ExecutionPlatform.SetTlsValue(dwTlsIndex, lpTlsValue);

	private static nint TlsGetValue(uint dwTlsIndex) => ExecutionPlatform.GetTlsValue(dwTlsIndex);

	private static uint GetCurrentThreadId() => ExecutionPlatform.CurrentThreadId;

	private static nint GetCurrentThread() => ExecutionPlatform.CurrentThreadHandle;

	private static nuint SetThreadAffinityMask(nint hThread, nuint dwThreadAffinityMask) =>
		ExecutionPlatform.TrySetThreadAffinity(hThread, dwThreadAffinityMask);

    private static bool CloseHandle(nint handle) => ExecutionPlatform.CloseThreadHandle(handle);

	/// <summary>
	/// Set when <see cref="Dispose"/> intentionally left the native session
	/// state (import trampolines, TLS, exception handlers) alive because guest
	/// worker threads were still executing guest code. The owning runtime must
	/// then keep the guest address space mapped as well; freeing either under a
	/// running worker faults the whole process, which hosts the GUI launcher.
	/// </summary>
	internal bool GuestSessionLeaked { get; private set; }

	private bool WaitForGuestThreadQuiescence(TimeSpan timeout)
	{
		var deadline = Stopwatch.GetTimestamp() + (long)(timeout.TotalSeconds * Stopwatch.Frequency);
		while (true)
		{
			var busyCount = 0;
			string? busyName = null;
			var now = Stopwatch.GetTimestamp();
			using (LockGate("WaitForGuestThreadQuiescence"))
			{
				foreach (var thread in _guestThreads.Values)
				{
					if (thread.ExecutorActive)
					{
						busyCount++;
						busyName ??= thread.Name;
					}
				}
			}

			if (busyCount == 0)
			{
				return true;
			}

			if (now >= deadline)
			{
				Console.Error.WriteLine(
					$"[LOADER][WARN] {busyCount} guest worker(s) (first: '{busyName}') did not leave guest code " +
					"during shutdown; the native session state stays alive to avoid faulting them.");
				return false;
			}

			Thread.Sleep(5);
		}
	}

	public unsafe void Dispose()
	{
		// Guest workers unwind cooperatively at their next import or block
		// boundary once the forced-exit flag is set. Everything freed below is
		// still reachable from a worker inside guest code, so drain the
		// scheduler first and leak the session rather than fault a straggler.
		_forcedGuestExit = true;
		StopReadyThreadDispatcher();
		StopStallWatchdog();
		var quiescent = WaitForGuestThreadQuiescence(TimeSpan.FromSeconds(5));
		if (ReferenceEquals(GuestThreadExecution.Scheduler, this))
		{
			// The process ended between a module start that left threads and the next call.
			GuestThreadExecution.Scheduler = _schedulerBeforeProcess;
		}

		if (!quiescent)
		{
			GuestSessionLeaked = true;
			WriteGuestFlowTraces();
			DsTrace.Shutdown();
			return;
		}

		WriteGuestFlowTraces();
		DsTrace.Shutdown();
		ClearGuestThreads();
		_nativeFunctionTrace?.Dispose();
		_nativeFunctionTrace = null;
		if (ReferenceEquals(_faultRecoveryBackend, this))
		{
			// The platform's fault hooks stay installed (they chain to the
			// previous handler when no backend is active), but must stop
			// dispatching into a disposed backend.
			_faultRecoveryBackend = null;
		}
		ClearImportHandlerTrampolines();
		_importEntries = Array.Empty<ImportStubEntry>();
		_runtimeSymbolsByName.Clear();
		StopReadyThreadDispatcher();
		StopStallWatchdog();
		// The platform removes whatever fault interception it installed, where
		// that is safe; an integration that cannot prove no guest thread will
		// fault again deliberately leaves its hooks in place.
		ExecutionPlatform.RemoveFaultHandling();
		if (_selfHandle.IsAllocated)
		{
			_selfHandle.Free();
			_selfHandlePtr = 0;
		}
		if (_ownedTlsBaseAddress != 0)
		{
			VirtualFree((void*)_ownedTlsBaseAddress, 0u, 32768u);
			_ownedTlsBaseAddress = 0;
		}
		_tlsBaseAddress = 0;
		_ownsTlsBaseAddress = false;
		if (_tlsModuleBases.Count > 0)
		{
			foreach (var (_, num3) in _tlsModuleBases)
			{
				if (num3 != 0)
				{
					VirtualFree((void*)num3, 0u, 32768u);
				}
			}
			_tlsModuleBases.Clear();
		}
		foreach (var region in _tlsStubRegions)
		{
			if (region.Base != _tlsHandlerAddress)
			{
				VirtualFree((void*)region.Base, 0u, 32768u);
			}
		}
		_tlsStubRegions.Clear();
		_activeTlsStubRegion = null;
		if (_tlsHandlerAddress != 0)
		{
			VirtualFree((void*)_tlsHandlerAddress, 0u, 32768u);
			_tlsHandlerAddress = 0;
		}
		foreach (var slab in _tlsLoadSlabs) VirtualFree((void*)slab, 0u, 32768u);
		_tlsLoadSlabs.Clear();
		if (_hostRspSlotStorage != 0)
		{
			VirtualFree((void*)_hostRspSlotStorage, 0u, 32768u);
			_hostRspSlotStorage = 0;
		}
		if (_workerAbortStack != 0)
		{
			VirtualFree((void*)_workerAbortStack, 0u, 32768u);
			_workerAbortStack = 0;
		}
		if (_guestTlsBaseTlsIndex != uint.MaxValue)
		{
			TlsFree(_guestTlsBaseTlsIndex);
			_guestTlsBaseTlsIndex = uint.MaxValue;
		}
		if (_hostRspSlotTlsIndex != uint.MaxValue)
		{
			TlsFree(_hostRspSlotTlsIndex);
			_hostRspSlotTlsIndex = uint.MaxValue;
		}
		if (_workerDoneEventTlsIndex != uint.MaxValue)
		{
			TlsFree(_workerDoneEventTlsIndex);
			_workerDoneEventTlsIndex = uint.MaxValue;
		}
		if (_unresolvedReturnStub != 0)
		{
			VirtualFree((void*)_unresolvedReturnStub, 0u, 32768u);
			_unresolvedReturnStub = 0;
		}
		if (_guestReturnStub != 0)
		{
			if (_translation is null) VirtualFree((void*)_guestReturnStub, 0u, 32768u);
			_guestReturnStub = 0;
		}
		_translation?.Dispose();
		if (_workerAbortStub != 0)
		{
			VirtualFree((void*)_workerAbortStub, 0u, 32768u);
			_workerAbortStub = 0;
		}
		if (_guestContextTransferStub != 0)
		{
			VirtualFree((void*)_guestContextTransferStub, 0u, 32768u);
			_guestContextTransferStub = 0;
		}
		if (_guestResumeEntryStub != 0)
		{
			VirtualFree((void*)_guestResumeEntryStub, 0u, 32768u);
			_guestResumeEntryStub = 0;
		}
		foreach (var frame in _guestContextTransferFrames.Values)
		{
			if (frame != 0)
			{
				NativeMemory.Free((void*)frame);
			}
		}
		_guestContextTransferFrames.Dispose();
		if (_lowIndexedTableScratch != 0)
		{
			VirtualFree((void*)_lowIndexedTableScratch, 0u, 32768u);
			_lowIndexedTableScratch = 0;
		}
		if (_stackGuardCompareScratch != 0)
		{
			VirtualFree((void*)_stackGuardCompareScratch, 0u, 32768u);
			_stackGuardCompareScratch = 0;
		}
		if (_nullObjectStoreScratch != 0)
		{
			VirtualFree((void*)_nullObjectStoreScratch, 0u, 32768u);
			_nullObjectStoreScratch = 0;
		}
		Volatile.Write(ref _globalUnresolvedReturnStub, 0uL);
	}

	private unsafe static void* VirtualAlloc(void* lpAddress, nuint dwSize, uint flAllocationType, uint flProtect) =>
		HostMemory.Alloc(lpAddress, dwSize, flAllocationType, flProtect);

	private unsafe static bool VirtualFree(void* lpAddress, nuint dwSize, uint dwFreeType) =>
		HostMemory.Free(lpAddress, dwSize, dwFreeType);

	private unsafe static bool VirtualProtect(void* lpAddress, nuint dwSize, uint flNewProtect, uint* lpflOldProtect)
	{
		var success = HostMemory.Protect(lpAddress, dwSize, flNewProtect, out var oldProtect);
		if (lpflOldProtect != null)
		{
			*lpflOldProtect = oldProtect;
		}

		return success;
	}

	private unsafe static void* GetCurrentProcess() => null;

	private unsafe static bool FlushInstructionCache(void* hProcess, void* lpBaseAddress, nuint dwSize)
	{
		_ = hProcess;
		HostMemory.FlushInstructionCache(lpBaseAddress, dwSize);
		return true;
	}

	private unsafe static nuint VirtualQuery(void* lpAddress, out MEMORY_BASIC_INFORMATION64 lpBuffer, nuint dwLength)
	{
		_ = dwLength;
		var result = HostMemory.Query(lpAddress, out var info);
		lpBuffer = default;
		lpBuffer.BaseAddress = info.BaseAddress;
		lpBuffer.AllocationBase = info.AllocationBase;
		lpBuffer.AllocationProtect = info.AllocationProtect;
		lpBuffer.RegionSize = info.RegionSize;
		lpBuffer.State = info.State;
		lpBuffer.Protect = info.Protect;
		return result;
	}
}
