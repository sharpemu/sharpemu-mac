// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using System.Text;
using SharpEmu.HLE;
using SharpEmu.Libs.VideoOut;

namespace SharpEmu.Core.Cpu.Native;

/// <summary>
/// Guest software interrupts. The SDK's assert macros end in `int 0x41` (other libraries use 0x42 and 0x45). User code
/// may not raise them, so on a PS5 the process gets SIGBUS "general protection fault" and ends there. SharpEmu skips a
/// single `int 0x41` and goes on, says which check failed and why it may have, and ends a game that is stuck on one.
/// </summary>
public sealed partial class DirectExecutionBackend
{
	private const byte GuestBreakVector = 0x41;
	private const int MaxReportedGuestBreakSites = 16;
	private const int MaxGuestBreakFrames = 12;
	private const int MaxReportedFailedImports = 32;
	private const int MaxReportedRecentImports = 12;

	private readonly GuestBreakSites _guestBreaks = new();
	private readonly FailedImportLog _failedImports = new();
	private bool _ignoreGuestInt41;
	private bool _ignoreGuestInt41WithoutLimit;

	// A general-protection fault carries no address. Windows reports one as an access to all ones and the POSIX fault
	// bridges do the same for a software interrupt; a page fault carries the data address instead. Where the platform
	// guarantees that for every such fault, GPU-tracked and lazily committed pages, which fault thousands of times per
	// frame, skip the read of the faulting instruction.
	private static unsafe bool MayBeSoftwareInterrupt(EXCEPTION_RECORD* exceptionRecord) =>
		exceptionRecord->ExceptionCode == StatusAccessViolation &&
		((ExecutionPlatform.Capabilities & Platform.DirectExecutionCapabilities.GeneralProtectionFaultsReportAllOnesAddress) == 0 ||
		exceptionRecord->NumberParameters < 2 ||
		exceptionRecord->ExceptionInformation[1] == ulong.MaxValue);

	/// <summary>The N of the `int N` at <paramref name="rip"/>, or -1 for any other instruction.</summary>
	private static unsafe int ReadSoftwareInterrupt(ulong rip)
	{
		var opcode = stackalloc byte[2];
		return rip >= 0x10000 && ExecutionPlatform.TryReadExecutableHostMemory(rip, opcode, 2) && opcode[0] == 0xCD
			? opcode[1]
			: -1;
	}

	private unsafe bool TrySkipGuestBreak(void* contextRecord, ulong rip)
	{
		if (!_ignoreGuestInt41)
		{
			return false;
		}

		var rbp = ReadCtxU64(contextRecord, 160);
		var trap = _guestBreaks.Record(rip, ReadGuestReturnAddress(rbp), Stopwatch.GetTimestamp(), VideoOutExports.CompletedFlips);
		if (trap.Stuck && !_ignoreGuestInt41WithoutLimit)
		{
			Console.Error.WriteLine(
				$"[LOADER][FATAL] The game ran int 0x41 at {FormatGuestCodeAddress(rip)} {trap.Count} times, the last ones within " +
				$"{trap.Elapsed.TotalSeconds.ToString("F1", CultureInfo.InvariantCulture)} s. It is stuck on its own failed check, where a PS5 would have ended it the first time. It ends here (SHARPEMU_IGNORE_INT41=always goes on).");
			Console.Error.Flush();
			return false;
		}

		WriteCtxU64(contextRecord, 248, rip + 2);
		if (trap.Count == 1)
		{
			var report = new StringBuilder();
			report.AppendLine(
				$"[LOADER][WARN] The game stopped itself with int 0x41 at {FormatGuestCodeAddress(rip)}: one of its own checks failed (an assert, " +
				"see its message above). A PS5 ends the game here. SharpEmu skips the break, so what follows can be wrong " +
				"(SHARPEMU_IGNORE_INT41=0 ends it here).");
			if (trap.SiteNumber <= MaxReportedGuestBreakSites)
			{
				AppendGuestBreakReport(report, rbp);
			}
			Console.Error.Write(report.ToString());
			Console.Error.Flush();
		}
		else if (long.IsPow2(trap.Count))
		{
			Console.Error.WriteLine($"[LOADER][WARN] The game ran int 0x41 at {FormatGuestCodeAddress(rip)} again, {trap.Count} times so far.");
			Console.Error.Flush();
		}
		return true;
	}

	private void AppendGuestBreakReport(StringBuilder report, ulong rbp)
	{
		report.Append("[LOADER][WARN]   Thread: ").Append(_activeGuestThreadState is { } thread ? $"'{thread.Name}'" : "main")
			.Append($" (managed {Environment.CurrentManagedThreadId}). Called from:");
		var frame = rbp;
		for (var depth = 0; depth < MaxGuestBreakFrames; depth++)
		{
			var returnAddress = ReadGuestReturnAddress(frame);
			if (returnAddress == 0)
			{
				break;
			}

			report.Append(depth == 0 ? " " : " < ").Append(FormatGuestCodeAddress(returnAddress));
			if (!TryReadDiagnosticHostQword(frame, out var next) || next <= frame)
			{
				break;
			}
			frame = next;
		}
		report.AppendLine();
		AppendFailedImports(report, "[LOADER][WARN]");

		// The ring leaves guest worker threads out, so on one of those it would show another thread's calls.
		if (_activeGuestThreadState is null && _recentImportTraceCount != 0)
		{
			report.Append("[LOADER][WARN]   Last imports of the main thread, newest last:");
			var count = Math.Min(_recentImportTraceCount, MaxReportedRecentImports);
			for (var index = count; index > 0; index--)
			{
				var entry = _recentImportTrace[(_recentImportTraceWriteIndex - index + _recentImportTrace.Length) % _recentImportTrace.Length];
				report.Append(index == count ? " " : ", ").Append(DescribeImport(entry.Nid));
			}
			report.AppendLine();
		}
	}

	private void AppendFailedImports(StringBuilder report, string prefix)
	{
		var failures = _failedImports.Snapshot(MaxReportedFailedImports);
		if (failures.Length == 0)
		{
			report.AppendLine($"{prefix}   No import has returned an error to the game.");
			return;
		}

		report.AppendLine($"{prefix}   Last imports that returned an error to the game, newest last:");
		foreach (var failure in failures)
		{
			report.AppendLine(
				$"{prefix}     {DescribeImport(failure.Nid)} = 0x{failure.Result:X8} (x{failure.Count}, managed {failure.ManagedThreadId}) " +
				$"rdi=0x{failure.Rdi:X} rsi=0x{failure.Rsi:X} rdx=0x{failure.Rdx:X} rcx=0x{failure.Rcx:X} r8=0x{failure.R8:X} r9=0x{failure.R9:X} " +
				$"to {FormatGuestCodeAddress(failure.ReturnRip)}");
		}
	}

	private void DumpFailedImports()
	{
		var report = new StringBuilder();
		AppendFailedImports(report, "[LOADER][INFO]");
		Console.Error.Write(report.ToString());
	}

	private static string DescribeImport(string nid) => Aerolib.Instance.TryGetName(nid, out var name) ? name : nid;

	/// <summary>The return address of the frame at <paramref name="frame"/>, or 0 where there is no readable frame.</summary>
	private static ulong ReadGuestReturnAddress(ulong frame) =>
		IsCanonicalUserAddress(frame) && (frame & 7) == 0 && TryReadDiagnosticHostQword(frame + 8, out var address) ? address : 0;

	private string FormatGuestCodeAddress(ulong address) => address switch
	{
		_ when address >= GuestImageBase && address < GuestImageLimit => $"app+0x{address - GuestImageBase:X}",
		_ when TryFormatNearestRuntimeSymbol(address, out var symbol) => $"0x{address:X} [{symbol}]",
		_ => $"0x{address:X}",
	};
}
