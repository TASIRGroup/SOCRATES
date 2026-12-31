import { useEffect, useState } from 'react';

type Row = {
    episode_id: string;
    number: number | null;
    task_id: string;
    instruction: string;
    step_count: number;
    status: 'completed' | 'in_progress' | 'not_started';
    queries: number;
    active_seconds: number;
    can_open?: boolean;
};

type Roster = {
    rows: Row[];
    completed: number;
    total: number;
    ordinal: number;
    revision: number;
    block_break_due?: boolean;
};

const labels = { completed: 'Completed', in_progress: 'In progress', not_started: 'Not started' };

// The roster shows the reviewer's assigned order and their own progress. Only the next
// trajectory in that order opens, and a completed review stays closed.
export default function InteractiveTrajectoryRoster({ study, participant, busy, onOpen }: {
    study: string;
    participant: string;
    busy: boolean;
    onOpen: (body: {
        episode_id: string;
        ordinal: number;
        revision: number;
    }) => Promise<void>;
}) {
    const [data, setData] = useState<Roster | null>(null);
    const [search, setSearch] = useState('');
    const [status, setStatus] = useState('all');
    const [error, setError] = useState('');
    const [refresh, setRefresh] = useState(0);
    useEffect(() => {
        let cancelled = false;
        setData(null);
        setError('');
        if (!study || !participant)
            return;
        void fetch(`/api/random-inspection/studies/${study}/interactive-roster`, { headers: { 'X-SOCRATES-Reviewer': participant } })
            .then(async (response) => {
                const value = await response.json();
                if (!response.ok)
                    throw new Error(value.detail || 'Unable to load trajectories');
                return value;
            })
            .then(value => { if (!cancelled) setData(value); })
            .catch(e => { if (!cancelled) setError(e.message); });
        return () => { cancelled = true; };
    }, [study, participant, refresh]);
    if (!study || !participant)
        return <p className="review-help px-1">Select a study and reviewer to view trajectories.</p>;
    const rows = data?.rows.filter(row => (status === 'all' || row.status === status) &&
        `${String(row.number).padStart(3, '0')} ${row.task_id} ${row.instruction}`.toLowerCase().includes(search.toLowerCase())) || [];
    return <section className="review-panel space-y-3 p-4" aria-label="Interactive trajectory list">
    <div className="flex flex-wrap items-center gap-3">
      <h3 className="text-[15px] font-semibold">RQ1 · {participant} · Completed {data ? `${data.completed}/${data.total}` : '…'}</h3>
      <input aria-label="Search interactive trajectories" className="review-field min-w-48 flex-1" placeholder="Search number, task or trajectory" value={search} onChange={e => setSearch(e.target.value)}/>
      <select aria-label="Trajectory status" className="review-field !w-auto" value={status} onChange={e => setStatus(e.target.value)}>
        <option value="all">All statuses</option>{Object.entries(labels).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
      </select>
      <button className="review-btn" disabled={busy} onClick={() => setRefresh(x => x + 1)}>Refresh</button>
    </div>
    {error && <p role="alert" className="text-[13px] text-[color:var(--bad)]">{error}</p>}
    {!data && !error && <p className="review-help">Loading trajectories…</p>}
    {data && <><p className="review-help">{rows.length}/{data.total} trajectories · Follow your assigned order. {data.block_break_due ? 'Resume the review and select Continue after your block break.' : 'Completed reviews cannot be reset.'}</p>
      <div className="overflow-x-auto"><table className="review-table">
        <thead><tr>{['No.', 'Trajectory and task', 'Steps', 'Status', 'Checks', 'Time (s)', 'Action'].map(label => <th key={label}>{label}</th>)}</tr></thead>
        <tbody>{rows.map(row => <tr key={row.episode_id}>
          <td className="font-mono text-[color:var(--subtle)]">{row.number === null ? '—' : String(row.number).padStart(3, '0')}</td>
          <td className="max-w-xl"><div className="font-semibold">{row.task_id}</div><div className="line-clamp-2 text-[color:var(--muted)]" title={row.instruction}>{row.instruction}</div></td>
          <td className="tabular-nums">{row.step_count}</td>
          <td><span className={`review-chip ${row.status === 'completed' ? 'review-chip--good' : row.status === 'in_progress' ? 'review-chip--warn' : ''}`}>{labels[row.status]}</span></td>
          <td className="tabular-nums">{row.queries}/8</td><td className="tabular-nums">{row.active_seconds.toFixed(2)}</td>
          <td><button className="review-btn whitespace-nowrap !px-3 !py-1.5 !text-xs" disabled={busy || data.block_break_due || row.can_open === false || row.status === 'completed'} onClick={() => {
                    void onOpen({ episode_id: row.episode_id, ordinal: data.ordinal, revision: data.revision }).finally(() => setRefresh(x => x + 1));
                }}>{row.status === 'completed' ? 'Completed' : row.status === 'in_progress' ? 'Continue' : 'Start'}</button></td>
        </tr>)}</tbody>
      </table>{!rows.length && <p className="review-help p-4">No matching trajectories.</p>}</div></>}
  </section>;
}
