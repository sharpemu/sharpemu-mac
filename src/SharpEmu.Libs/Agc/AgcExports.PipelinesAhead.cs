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
                    { State: 0 } => PipelineAheadResult.Unresolved,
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
                    return PipelineAheadResult.Unresolved;
                case 1 when job.Programs is { } programs:
                    var indirect = (draw.Indexed ? draw.IndexedArguments.IndirectArgumentsAddress : draw.AutoArguments.IndirectArgumentsAddress) != 0;
                    var (count, instances, baseVertex) = draw.Indexed
                        ? (draw.IndexedArguments.IndexCount, draw.IndexedArguments.InstanceCount, draw.IndexedArguments.BaseVertexUserData)
                        : (draw.AutoArguments.VertexCount, draw.AutoArguments.InstanceCount, draw.AutoArguments.BaseVertexUserData);
                    if (!indirect && (count == 0 || instances == 0))
                    {
                        return PipelineAheadResult.Kind;
                    }

                    // The one input a job does not know (RenderExecutor.ProgramInputsOf): the draw resolves its programs again.
                    if (baseVertex != job.Inputs.BaseVertexUserData)
                    {
                        return PipelineAheadResult.Inputs;
                    }

                    return executor.StartPipelineAhead(draw.Banks, programs, draw.Indexed,
                        draw.Indexed ? draw.IndexedArguments.IndexTypeAndSize : 0, distance);
                default:
                    return PipelineAheadResult.NoPrograms;
            }
        }
    }
}
