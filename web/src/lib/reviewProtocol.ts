// Stamped on every event, so a recorded interval names the interface that produced it.
export const REVIEW_INTERFACE_VERSION = 'socrates-review-ui';

export type ControlPolicy = '' | 'probability' | 'midpoint' | 'scan';

// The client assembles the roster the server admits: six reviewers, seed 17, eight
// queries, runtime inputs for exactly the declared A, B or H group, and an optional
// control policy for counterbalanced crossover studies on H.
export function formalStudyInput(
    name: string,
    mode: string,
    participants: string[],
    raw: string,
    controlPolicy?: ControlPolicy,
) {
    if (participants.length !== 6 || new Set(participants).size !== 6 || participants.some(p => !p))
        throw new Error('Enter six distinct reviewer IDs.');
    const source = JSON.parse(raw);
    if (mode === 'interactive' && source.seconds_budget != null)
        throw new Error('Interactive review uses eight queries without an additional time budget.');
    const allocation = source.allocation;
    const group = mode === 'interactive' ? 'H' : mode === 'train' ? 'A' : 'B';
    const ids: string[] = allocation?.groups?.[group];
    if (!Array.isArray(ids))
        throw new Error(`Provide the fixed allocation with its ${group} roster.`);
    const inputs = source.frozen_inputs || source;
    const episodes = Object.fromEntries(ids.map(id => {
        if (!inputs.episodes?.[id])
            throw new Error(`Missing runtime inputs for trajectory ${id}.`);
        return [id, inputs.episodes[id]];
    }));
    const resolvedControl = controlPolicy || source.control_policy || undefined;
    return {
        name,
        mode: mode === 'interactive' ? 'interactive' : 'random',
        fold: group === 'H' ? undefined : group,
        participants,
        seed: 17,
        query_budget: 8,
        allocation,
        trajectory_ids: source.trajectory_ids || ids,
        practice_task_ids: source.practice_task_ids || [],
        prompt_development_task_ids: source.prompt_development_task_ids || [],
        frozen_inputs: { ...inputs, episodes },
        ...(mode === 'interactive' && resolvedControl ? { control_policy: resolvedControl } : {}),
    };
}
