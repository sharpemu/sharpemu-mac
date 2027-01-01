// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;

namespace SharpEmu.Libs.Agc;

public static partial class AgcExports
{
    public sealed partial class CommandStreamTranslation
    {
        /// <summary>
        /// Starts the compile of the pipeline a deferred draw or dispatch still in the queue will ask for, when its programs
        /// are resolved (RenderExecutor.StartPipelineAhead, StartComputePipelineAhead). On the thread that runs the deferred work, which may be inside
        /// another draw. <see cref="PipelineAheadResult.Unresolved"/>: ask again later.
        /// </summary>
        /// <remarks>
        /// A job behind a closed gate starts it from what it is expected to resolve to, when that is known
        /// (ParallelProgramPrefetch.PastGates). It is not looked at again then: should it resolve to something else, the draw
        /// starts that itself.
        /// </remarks>
        public PipelineAheadResult StartPipelineAhead(DeferredWork work, int distance)
        {
            if (_executor is not { } executor)
            {
                return PipelineAheadResult.Kind;
            }

            if (work is PendingDispatch dispatch)
            {
                return dispatch.Job switch
                {
                    { State: 0 } queued => StartExpectedPipeline(executor, dispatch, queued, distance),
                    { State: 1, ComputeResult: { } program } => executor.StartComputePipelineAhead(program, dispatch.GroupsX,
                        dispatch.GroupsY, dispatch.GroupsZ, dispatch.DispatchInitiator, dispatch.IndirectArgumentsAddress, distance),
                    // No job either when it runs no group.
                    _ => PipelineAheadResult.NoPrograms,
                };
            }

            if (work is not PendingDraw draw)
            {
                return PipelineAheadResult.Kind;
            }

            if (draw.Job is not { } job)
            {
                return PipelineAheadResult.Repeat;
            }

            // The state is written last (ParallelProgramPrefetch): a resolved job's programs are there.
            switch (job.State)
            {
                case 0:
                    return StartExpectedPipeline(executor, draw, job, distance);
                case 1 when job.Programs is { } programs:
                    return StartPipelineAhead(executor, draw, programs, job.Inputs.BaseVertexUserData, distance);
                default:
                    return PipelineAheadResult.NoPrograms;
            }
        }

        private PipelineAheadResult StartExpectedPipeline(RenderExecutor executor, PendingDraw draw, ParallelProgramPrefetch.Job job, int distance)
        {
            if (Volatile.Read(ref job.Expected) is not { } programs)
            {
                return PipelineAheadResult.Unresolved;
            }

            job.Expected = null;
            return Counted(StartPipelineAhead(executor, draw, programs, job.ExpectedBaseVertexUserData, distance));
        }

        private PipelineAheadResult StartExpectedPipeline(RenderExecutor executor, PendingDispatch dispatch, ParallelProgramPrefetch.Job job, int distance)
        {
            if (Volatile.Read(ref job.ExpectedCompute) is not { } program)
            {
                return PipelineAheadResult.Unresolved;
            }

            job.ExpectedCompute = null;
            return Counted(executor.StartComputePipelineAhead(program, dispatch.GroupsX, dispatch.GroupsY, dispatch.GroupsZ,
                dispatch.DispatchInitiator, dispatch.IndirectArgumentsAddress, distance));
        }

        private PipelineAheadResult Counted(PipelineAheadResult result)
        {
            if (result == PipelineAheadResult.Started)
            {
                _parallel?.NoteStartedPastGate();
            }

            return result;
        }

        // programsBaseVertex: the base vertex register the programs were resolved for (GraphicsProgramInputs.BaseVertexUserData).
        private static PipelineAheadResult StartPipelineAhead(RenderExecutor executor, PendingDraw draw, GraphicsPrograms programs,
            int programsBaseVertex, int distance)
        {
            var indirect = (draw.Indexed ? draw.IndexedArguments.IndirectArgumentsAddress : draw.AutoArguments.IndirectArgumentsAddress) != 0;
            var (count, instances, baseVertex) = draw.Indexed
                ? (draw.IndexedArguments.IndexCount, draw.IndexedArguments.InstanceCount, draw.IndexedArguments.BaseVertexUserData)
                : (draw.AutoArguments.VertexCount, draw.AutoArguments.InstanceCount, draw.AutoArguments.BaseVertexUserData);
            if (!indirect && (count == 0 || instances == 0))
            {
                return PipelineAheadResult.Kind;
            }

            // The one input a job does not know (RenderExecutor.ProgramInputsOf): the draw resolves its programs again.
            if (baseVertex != programsBaseVertex)
            {
                return PipelineAheadResult.Inputs;
            }

            return executor.StartPipelineAhead(draw.Banks, programs, draw.Indexed,
                draw.Indexed ? draw.IndexedArguments.IndexTypeAndSize : 0, distance);
        }
    }
}
