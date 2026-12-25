// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;

namespace SharpEmu.Core.Cpu.Native;

public sealed unsafe partial class DirectExecutionBackend
{
	private const int MaxReportedThreadPlaces = 40;
	private const int MaxReportedThreadFrames = 8;

	// The report is written while the game is stuck or crashing, when a thread may hold the gate for good.
	private static readonly TimeSpan ThreadReportGateLimit = TimeSpan.FromSeconds(1);

	/// <summary>
	/// Logs where every guest thread last called the emulator. A thread that runs guest code since then shows the call
	/// it made before; calls that never reach the import dispatcher (the fast mutex path) are not seen here.
	/// </summary>
	private void LogGuestThreads(string level)
	{
		var entries = new List<GuestThreadReport.Entry>();
		if (_cpuContext is { } main)
		{
			var call = _recentImportTraceCount == 0
				? "none"
				: DescribeImport(_recentImportTrace[(_recentImportTraceWriteIndex - 1 + _recentImportTrace.Length) % _recentImportTrace.Length].Nid);
			entries.Add(new("main", "first thread", $"{call}(rdi=0x{main[CpuRegister.Rdi]:X}, rsi=0x{main[CpuRegister.Rsi]:X})", DescribeCallers(main)));
		}

		if (!Monitor.TryEnter(_guestThreadGate, ThreadReportGateLimit))
		{
			Console.Error.WriteLine($"[LOADER][{level}]   Guest threads: not listed, a thread holds the scheduler's lock.");
			return;
		}

		try
		{
			foreach (var thread in _guestThreads.Values)
			{
				if (thread.State == GuestThreadRunState.Exited)
				{
					continue;
				}

				var state = thread.State == GuestThreadRunState.Blocked
					? $"blocked ({thread.BlockReason ?? "no reason given"}{(thread.BlockWakeKey is { Length: > 0 } key ? ", " + key : string.Empty)})"
					: thread.State.ToString().ToLowerInvariant();
				var call = thread.LastImportNid is { } nid
					? $"{DescribeImport(nid)}(rdi=0x{thread.LastImportRdi:X}, rsi=0x{thread.LastImportRsi:X})"
					: "none";
				entries.Add(new($"'{thread.Name}'", state, call, thread.Context is { } context ? DescribeCallers(context) : string.Empty));
			}
		}
		finally
		{
			Monitor.Exit(_guestThreadGate);
		}

		Console.Error.WriteLine($"[LOADER][{level}]   Guest threads, where each last called the emulator:");
		foreach (var line in GuestThreadReport.Lines(entries, MaxReportedThreadPlaces))
		{
			Console.Error.WriteLine($"[LOADER][{level}]     {line}");
		}
	}

	// The registers a context keeps are those of the thread's last import: rsp at its return address, rbp at the caller's frame.
	private string DescribeCallers(CpuContext context)
	{
		var callers = new List<string>();
		if (TryReadDiagnosticHostQword(context[CpuRegister.Rsp], out var returnAddress) && returnAddress != 0)
		{
			callers.Add(FormatGuestCodeAddress(returnAddress));
		}

		var frame = context[CpuRegister.Rbp];
		while (callers.Count < MaxReportedThreadFrames)
		{
			returnAddress = ReadGuestReturnAddress(frame);
			if (returnAddress == 0)
			{
				break;
			}

			callers.Add(FormatGuestCodeAddress(returnAddress));
			if (!TryReadDiagnosticHostQword(frame, out var next) || next <= frame)
			{
				break;
			}
			frame = next;
		}

		return string.Join(" < ", callers);
	}
}
