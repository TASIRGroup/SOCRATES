import { useEffect, useRef, useState } from "react";
import { CheckCircle2, PauseCircle } from 'lucide-react';
import TrajectoryStateStrip, { type TrajectoryStripHandle } from './TrajectoryStateStrip';
import { useBrowsingRecorder } from './useBrowsingRecorder';
import InteractiveTrajectoryRoster from './InteractiveTrajectoryRoster';
import { REVIEW_INTERFACE_VERSION, formalStudyInput, type ControlPolicy } from '../lib/reviewProtocol';

type Step = Record<string, any>;

type Session = {
    revision?: number;
    answers_saved?: number;
    cost_fold?: "A" | "B";
    fold_trajectory_number?: number;
    fold_trajectory_count?: number;
    block_break_due?: boolean;
    blocks_completed?: number;
    inspection_phase?: string | null;
    review_status?: string;
    revisit_answers?: {
        event_id: number;
        checkpoint: number;
        answer: string;
    }[];
    trajectory_started?: boolean;
    trajectory_answered?: number;
    current_check_seconds?: number;
    study_id: string;
    participant: string;
    cursor: number;
    total: number;
    completed: boolean;
    active_seconds: number;
    timing_active: boolean;
    protocol?: string;
    sessions_completed?: number;
    sessions_total?: number;
    queries_current?: number;
    query_budget?: number;
    packet?: {
        episode_id: string;
        task_id: string;
        instruction: string;
        task_family?: string | null;
        environment_version?: string | null;
        agent_configuration?: Record<string, unknown> | null;
        evaluator_outcome?: string | Record<string, unknown> | null;
        step_offset: number;
        step_count: number;
        step: Step;
        context: Step[];
        context_range: number[];
        mtransition_pmf?: number[];
    };
};

type Study = {
    id: string;
    name: string;
    trajectory_count?: number;
    participants: string[];
    protocol?: string;
    control_policy?: string | null;
    fold?: "A" | "B";
    dataset?: {
        evaluation_role?: string;
    };
};

type ReviewSession = Session & {
    history_packet?: Session['packet'];
};

function TrajectoryEvidence({ packet }: { packet: NonNullable<Session['packet']> }) {
    const outcome = packet.evaluator_outcome;
    const record = outcome && typeof outcome === 'object' ? outcome : null;
    const reason = record && typeof record.reason === 'string' ? record.reason : null;
    const configuration = packet.agent_configuration;
    return <section aria-label="Trajectory evidence" className="review-panel p-3">
        <div className="flex flex-wrap items-center gap-2">
            <span className="review-chip">Task family: {packet.task_family || 'Unavailable'}</span>
            <span className="review-chip">Environment version: {packet.environment_version || 'Unavailable'}</span>
            {record && typeof record.success === 'boolean' && <span className={`review-chip ${record.success ? 'review-chip--good' : 'review-chip--bad'}`}>{record.success ? 'Task succeeded' : 'Task failed'}</span>}
        </div>
        <p className="mt-2 text-[13px] leading-5">
            <span className="text-[color:var(--subtle)]">Evaluator outcome: </span>
            {outcome == null ? 'Unavailable' : typeof outcome === 'string' ? outcome : reason || 'Recorded without a reason.'}
        </p>
        {record && <details className="review-disclosure mt-1"><summary>Raw outcome record</summary>
            <pre className="review-code mt-1">{JSON.stringify(record, null, 2)}</pre>
        </details>}
        {configuration != null ? <details className="review-disclosure mt-1"><summary>Agent configuration</summary>
            <dl className="review-kv mt-1">{Object.entries(configuration).map(([key, value]) => <div className="contents" key={key}>
                <dt>{key}</dt><dd>{typeof value === 'object' ? JSON.stringify(value) : String(value)}</dd>
            </div>)}</dl>
        </details> : <p className="mt-1 text-xs text-[color:var(--subtle)]">Agent configuration: Unavailable</p>}
    </section>;
}

// The four directional judgments. Unable is recorded as uncertain and the original
// response is kept beside it, so the analysis sees both the construct and the wording.
const buttons = [["before", "before"], ["at", "at"], ["after", "after"], ["unable", "uncertain"]];
const decodedImages = new Map<string, Promise<void>>();
const queuedImages = new Set<string>();
const imageQueue: string[] = [];
let activePrefetches = 0;

// Two concurrent fetches warm the remaining screenshots while the current checkpoint is
// being inspected, so travel along the strip meets decoded images.
export function prefetchTrajectory(urls: string[]) {
    for (const url of urls)
        if (url && !queuedImages.has(url) && !decodedImages.has(url)) {
            queuedImages.add(url);
            imageQueue.push(url);
        }
    const run = () => {
        while (activePrefetches < 2 && imageQueue.length) {
            const url = imageQueue.shift()!;
            if (decodedImages.has(url))
                continue;
            activePrefetches++;
            void fetch(url, { cache: "force-cache" }).then(response => {
                if (!response.ok)
                    throw new Error("Screenshot prefetch failed");
                return response.blob();
            }).catch(() => queuedImages.delete(url)).finally(() => { activePrefetches--; run(); });
        }
    };
    run();
}

// Resolves once the image has loaded and decoded. The ready event waits on this, so
// loading and decoding time is never charged as inspection time.
export function preloadImage(url: string) {
    const cached = decodedImages.get(url);
    if (cached)
        return cached;
    const pending = new Promise<void>((resolve, reject) => {
        const image = new Image();
        image.onload = () => { void image.decode().catch(() => { }).then(resolve); };
        image.onerror = () => reject(new Error("Screenshot failed to load. Please retry; timing has not started."));
        image.src = url;
    }).catch(error => { decodedImages.delete(url); throw error; });
    decodedImages.set(url, pending);
    if (decodedImages.size > 128)
        decodedImages.delete(decodedImages.keys().next().value!);
    return pending;
}

// The authoritative elapsed time is the server's. Between confirmations the display
// interpolates locally so the reviewer reads a continuous clock.
export function Stopwatch({ seconds, active }: {
    seconds: number;
    active: boolean;
}) {
    const [shown, setShown] = useState(seconds);
    useEffect(() => {
        setShown(seconds);
        if (!active)
            return;
        const started = performance.now();
        const interval = window.setInterval(() => setShown(seconds + (performance.now() - started) / 1000), 100);
        return () => window.clearInterval(interval);
    }, [seconds, active]);
    const minutes = Math.floor(shown / 60);
    const rest = (shown % 60).toFixed(1).padStart(4, "0");
    return <output aria-label="Elapsed time" className="review-timer">{minutes}:{rest}</output>;
}

function probabilityStats(values: number[]) {
    const sum = values.reduce((total, value) => total + value, 0);
    return { maximum: values.length ? Math.max(...values) : null, cumulative: sum, average: values.length ? sum / values.length : null };
}

function displayProbability(value: number | null) {
    return value === null ? "—" : `${(value * 100).toFixed(2)}%`;
}

function elementLabel(element: Record<string, any>) {
    for (const key of ['text', 'content_desc', 'resource_id', 'name', 'label'])
        if (typeof element[key] === 'string' && element[key])
            return element[key];
    return 'Unnamed element';
}

function StepEvidence({ step }: { step: Step }) {
    const ui = ([['before', step.ui_elements_pre], ['after', step.ui_elements_post]] as const)
        .filter(([, elements]) => Array.isArray(elements));
    const checker = step.checker_evidence;
    const hasChecker = checker && checker.available !== false && Array.isArray(checker.conditions);
    if (!ui.length && !hasChecker)
        return null;
    return <section aria-label="Checkpoint evidence" className="space-y-2 rounded-lg bg-[#f7f6f3] p-2.5">
      {ui.map(([phase, elements]) => <details key={phase} aria-label={`UI structure ${phase}`} className="review-disclosure">
        <summary>UI structure · {phase}</summary>
        {elements.length ? <div className="mt-1.5 space-y-1">
            <ul className="space-y-1">{elements.map((element: Record<string, any>, index: number) => <li key={index} className="flex items-start gap-2 rounded bg-white px-2 py-1 text-xs">
                <span className="review-chip !py-0.5">{String(element.role ?? element.class ?? 'node')}</span>
                <span className="min-w-0 flex-1 break-words text-[color:var(--ink)]">{elementLabel(element)}</span>
            </li>)}</ul>
            <details className="review-disclosure"><summary>Raw UI record</summary>
                <pre className="review-code mt-1 max-h-48 overflow-auto">{JSON.stringify(elements, null, 2)}</pre>
            </details>
        </div> : <p className="mt-1 text-xs text-[color:var(--subtle)]">No UI elements recorded.</p>}
      </details>)}
      {hasChecker && <details aria-label="Checker evidence" className="review-disclosure">
        <summary>Checker evidence</summary>
        {checker.conditions.length ? <div className="mt-1.5 space-y-1">
            <ul className="space-y-1">{checker.conditions.map((condition: Record<string, any>, index: number) => <li key={index} className="flex items-start gap-2 rounded bg-white px-2 py-1 text-xs">
                <span className="review-chip !py-0.5">{String(condition.predicate ?? 'condition')}</span>
                <span className="min-w-0 flex-1 break-words text-[color:var(--ink)]">{String(condition.target ?? condition.value ?? '')}</span>
            </li>)}</ul>
            <details className="review-disclosure"><summary>Raw checker record</summary>
                <pre className="review-code mt-1 max-h-48 overflow-auto">{JSON.stringify(checker, null, 2)}</pre>
            </details>
        </div> : <p className="mt-1 text-xs text-[color:var(--subtle)]">No checker conditions.</p>}
      </details>}
    </section>;
}

function imageUrl(step: Step, phase: string) {
    const direct = step[`${phase}_screenshot_url`];
    if (direct)
        return direct;
    const path = step[`${phase}_screenshot`];
    if (!path)
        return "";
    return path.startsWith("/api/") ? path : `/api/media?path=${encodeURIComponent(path)}`;
}

function isInteractiveProtocol(protocol?: string) {
    return protocol === 'interactive-review' || protocol === 'interactive-crossover';
}

export default function RandomInspectionWorkspace({ studyMode = 'timing' }: {
    studyMode?: 'timing' | 'interactive';
}) {
    const formal = studyMode === 'interactive';
    const storagePrefix = formal ? 'interactive' : 'timing';
    const [studies, setStudies] = useState<Study[]>([]);
    const [study, setStudy] = useState(localStorage.getItem(`${storagePrefix}-study`) || "");
    const [participant, setParticipant] = useState(localStorage.getItem(`${storagePrefix}-participant`) || "");
    const [session, setSession] = useState<ReviewSession | null>(null);
    const [error, setError] = useState("");
    const [busy, setBusy] = useState(false);
    const [loading, setLoading] = useState(false);
    const [paused, setPaused] = useState(false);
    const [imageFailed, setImageFailed] = useState(false);
    const [imageRetry, setImageRetry] = useState(0);
    const [approvedPreviewKey, setApprovedPreviewKey] = useState<string | null>(null);
    const [searchStep, setSearchStep] = useState("");
    const [searchError, setSearchError] = useState("");
    const [revisitTarget, setRevisitTarget] = useState("");
    const [setupOpen, setSetupOpen] = useState(false);
    const [name, setName] = useState(formal ? "RQ1: six reviewers × 50 trajectories" : "RQ2–4: six reviewers × 25 training trajectories");
    const [aliases, setAliases] = useState("p01,p02,p03,p04,p05,p06");
    const [mode, setMode] = useState(formal ? "interactive" : "train");
    const [controlPolicy, setControlPolicy] = useState<ControlPolicy>("");
    const [frozen, setFrozen] = useState("");
    const current = useRef<ReviewSession | null>(null);
    const suspension = useRef<Promise<unknown> | null>(null);
    const resumeOnFocus = useRef(false);
    const strip = useRef<TrajectoryStripHandle | null>(null);
    const browsing = useBrowsingRecorder(setError);

    const request = async (url: string, body?: unknown, identity = participant) => {
        const response = await fetch(url, {
            method: body ? "POST" : "GET",
            headers: { "Content-Type": "application/json", "X-SOCRATES-Reviewer": identity },
            ...(body ? { body: JSON.stringify(body) } : {}),
        });
        const data = await response.json();
        if (!response.ok)
            throw new Error(data.detail || "Request failed");
        return data;
    };

    // Each workspace lists the protocol it measures: interactive root localization
    // (single-arm or counterbalanced crossover) for RQ1, timed step judgments on A/B for RQ2-4.
    function acceptsStudy(s: Study) {
        if (formal)
            return isInteractiveProtocol(s.protocol);
        return s.protocol === 'step-timing' && (s.fold === 'A' || s.fold === 'B') &&
            ['formal_study', 'external_study'].includes(s.dataset?.evaluation_role || '');
    }

    const refreshStudies = () => request("/api/random-inspection/studies").then((value: Study[]) => {
        setStudies(value);
        if (!value.some(item => item.id === study && acceptsStudy(item))) {
            setStudy(value.find(acceptsStudy)?.id || '');
            setParticipant("");
        }
    }).catch(e => setError(e.message));
    useEffect(() => { void refreshStudies(); }, []);

    const accept = (value: ReviewSession) => { current.current = value; setSession(value); };
    const send = async (operation: string, extra: Record<string, unknown> = {}) => {
        const value = current.current;
        if (!value || value.completed)
            return;
        return request(`/api/random-inspection/studies/${value.study_id}/event`, {
            ordinal: value.cursor, revision: value.revision, operation,
            interface_version: REVIEW_INTERFACE_VERSION, ...extra,
        }, value.participant);
    };

    const enter = async (selection?: {
        episode_id: string;
        ordinal: number;
        revision: number;
    }) => {
        setBusy(true);
        setLoading(true);
        setError("");
        setApprovedPreviewKey(null);
        try {
            let value = await request(`/api/random-inspection/studies/${study}/${selection ? 'interactive-open' : 'current'}`, selection);
            if (value.timing_active)
                value = await request(`/api/random-inspection/studies/${study}/event`, {
                    ordinal: value.cursor, revision: value.revision, operation: 'pause',
                    reason: 'task_preview', interface_version: REVIEW_INTERFACE_VERSION,
                });
            localStorage.setItem(`${storagePrefix}-study`, study);
            localStorage.setItem(`${storagePrefix}-participant`, participant);
            setPaused(!value.packet && !value.timing_active);
            if (!value.packet)
                setLoading(false);
            accept(value);
        }
        catch (e) {
            setLoading(false);
            setError((e as Error).message);
        }
        finally {
            setBusy(false);
        }
    };

    const previewKey = session?.packet ? `${session.study_id}:${session.participant}:${session.sessions_completed}:${session.packet.episode_id}` : null;
    const needsPreview = !!previewKey && approvedPreviewKey !== previewKey;
    const packetKey = session?.packet ? `${session.study_id}:${session.cursor}:${session.revision || 0}:${session.packet.context_range.join(":")}` : "";

    // A checkpoint becomes timed once its screenshots have decoded and the strip has
    // settled on it, and only while this window is focused and visible. Otherwise the
    // session stays paused and the interval opens when the reviewer returns.
    useEffect(() => {
        if (!packetKey || needsPreview || session?.block_break_due) {
            setLoading(false);
            setImageFailed(false);
            return;
        }
        setSearchStep("");
        setSearchError("");
        let cancelled = false;
        const value = current.current!;
        setLoading(true);
        setImageFailed(false);
        const focus = value.packet!.step_offset;
        const url = imageUrl(value.packet!.step, "pre");
        const requiredImages = [url, imageUrl(value.packet!.step, 'post')].filter(Boolean);
        (requiredImages.length ? Promise.all(requiredImages.map(preloadImage)) : Promise.resolve())
            .then(async () => {
                await strip.current?.whenSettled();
                if (!cancelled && !document.hidden && document.hasFocus()) {
                    await suspension.current;
                    if (cancelled) return;
                    if (document.hidden || !document.hasFocus()) {
                        resumeOnFocus.current = true;
                        setPaused(true);
                        return;
                    }
                    const result = await request(`/api/random-inspection/studies/${value.study_id}/event`, {
                        ordinal: value.cursor, revision: value.revision, operation: "ready",
                        interface_version: REVIEW_INTERFACE_VERSION,
                    }, value.participant);
                    if (!cancelled && result) {
                        accept(result);
                        setPaused(false);
                    }
                }
                else if (!cancelled) {
                    resumeOnFocus.current = true;
                    setPaused(true);
                }
            })
            .then(() => {
                if (!cancelled) {
                    for (const step of value.packet!.context.slice(Math.max(0, focus - 2), focus + 3)) {
                        const nearby = imageUrl(step, "pre");
                        if (nearby && nearby !== url)
                            void preloadImage(nearby).catch(() => { });
                    }
                    prefetchTrajectory(value.packet!.context.map(step => imageUrl(step, "pre")));
                }
            })
            .catch(e => {
                if (!cancelled) {
                    setError(e.message);
                    setPaused(true);
                    setImageFailed(true);
                }
            })
            .finally(() => { if (!cancelled) setLoading(false); });
        return () => { cancelled = true; };
    }, [packetKey, imageRetry, needsPreview, session?.block_break_due]);

    // Leaving the window closes the measured interval. The pause is sent with keepalive
    // so it arrives even while the page is being torn down, and the browsing samples of
    // the closed interval are flushed with it.
    useEffect(() => {
        const stop = (reason: string) => {
            strip.current?.flush();
            void browsing.save(true).catch(e => setError(e.message));
            const value = current.current;
            if (!value || value.completed)
                return;
            resumeOnFocus.current = true;
            suspension.current = (suspension.current || Promise.resolve()).catch(() => {}).then(() =>
                fetch(`/api/random-inspection/studies/${value.study_id}/event`, {
                    method: "POST", keepalive: true,
                    headers: { "Content-Type": "application/json", "X-SOCRATES-Reviewer": value.participant },
                    body: JSON.stringify({ ordinal: value.cursor, revision: value.revision, operation: "pause", reason, interface_version: REVIEW_INTERFACE_VERSION }),
                })).catch(e => setError(e.message));
            setPaused(true);
        };
        const hide = () => { if (document.hidden) stop('document_hidden'); };
        const pageHide = () => stop('page_hidden');
        const blur = () => stop('window_blur');
        document.addEventListener("visibilitychange", hide);
        window.addEventListener("pagehide", pageHide);
        window.addEventListener("blur", blur);
        return () => {
            stop('component_unmount');
            document.removeEventListener("visibilitychange", hide);
            window.removeEventListener("pagehide", pageHide);
            window.removeEventListener("blur", blur);
        };
    }, []);

    const action = async (operation: string, extra: Record<string, unknown> = {}) => {
        strip.current?.flush();
        setBusy(true);
        setError("");
        try {
            if (operation === 'ready' || operation === 'history')
                await suspension.current;
            await browsing.save();
            const previous = current.current;
            const value = await send(operation, extra);
            if (value) {
                if (value.cursor !== previous?.cursor || value.revision !== previous?.revision)
                    setLoading(!!value.packet);
                if (!value.packet)
                    setPaused(!value.timing_active);
                accept(value);
            }
            if (operation === "pause") {
                resumeOnFocus.current = false;
                setPaused(true);
            }
            if (operation === "ready" || operation === 'history') {
                resumeOnFocus.current = false;
                setPaused(false);
            }
            return true;
        }
        catch (e) {
            setError((e as Error).message);
            return false;
        }
        finally {
            setBusy(false);
        }
    };

    const packet = session?.packet || session?.history_packet;
    const historyReview = !!session?.history_packet && !session?.packet;

    // Interactive review resumes on return, so an interruption costs no inspection time.
    // Step timing resumes on the reviewer's own Resume, keeping each judgment deliberate.
    useEffect(() => {
        if ((!formal && !resumeOnFocus.current) || !paused || loading || busy || needsPreview || imageFailed || !packet || session?.completed || session?.block_break_due)
            return;
        const resume = () => {
            if (!document.hidden && document.hasFocus())
                void action(historyReview ? 'history' : 'ready');
        };
        document.addEventListener('visibilitychange', resume);
        window.addEventListener('focus', resume);
        resume();
        return () => { document.removeEventListener('visibilitychange', resume); window.removeEventListener('focus', resume); };
    }, [formal, paused, loading, busy, needsPreview, imageFailed, packetKey, historyReview, session?.completed, session?.block_break_due]);

    const revisitAnswers = session?.revisit_answers || [];
    const revisitEvent = revisitAnswers.find(event => String(event.event_id) === revisitTarget) || revisitAnswers[revisitAnswers.length - 1];

    // Guidance summarizes the prior mass strictly before and strictly after the checkpoint.
    // The same two quantities are shown in every arm.
    const probabilitySummary = packet?.mtransition_pmf ? {
        before: probabilityStats(packet.mtransition_pmf.slice(0, packet.step.step_index)),
        after: probabilityStats(packet.mtransition_pmf.slice(packet.step.step_index + 1)),
    } : null;

    const trackingKey = session && packet ? JSON.stringify({
        study_id: session.study_id, participant: session.participant,
        ordinal: session.cursor, revision: session.revision ?? 0,
        episode_id: packet.episode_id, step_offset: packet.step_offset,
        interface_version: REVIEW_INTERFACE_VERSION,
    }) : undefined;

    const visibleStudies = studies.filter(acceptsStudy).sort((a, b) => (a.fold === "A" ? 0 : 1) - (b.fold === "A" ? 0 : 1));
    const studyName = (item: Study) =>
        item.fold === "A"
            ? `RQ2–4: training · ${item.participants.length} reviewers × ${item.trajectory_count ?? 25} trajectories`
            : item.fold === "B"
                ? `RQ2–4: test · ${item.participants.length} reviewers × ${item.trajectory_count ?? 25} trajectories`
                : item.protocol === "interactive-crossover"
                    ? `RQ1 crossover (${item.control_policy ?? 'control'}): ${item.participants.length} reviewers × ${item.trajectory_count ?? 50} trajectories`
                    : item.protocol === "interactive-review"
                        ? `RQ1: ${item.participants.length} reviewers × ${item.trajectory_count ?? 50} trajectories`
                        : item.name;

    const renderInspector = (step: Step) => {
        const actionData = step.action || step.action_args || { type: step.action_type };
        const actionType = actionData.type || step.action_type || 'unknown';
        const actionArguments = actionData.arguments || step.action_args || {};
        return <aside className="review-inspector">
      <div className="review-inspector-body space-y-3">
        <form className="flex gap-2" onSubmit={event => {
                event.preventDefault();
                const found = searchStep.trim() && strip.current?.searchStep(Number(searchStep));
                setSearchError(found ? "" : "Enter a step number shown in this trajectory.");
            }}>
          <input type="number" min="1" step="1" aria-label="Search step number" placeholder="Jump to step" value={searchStep} onChange={event => { setSearchStep(event.target.value); setSearchError(""); }} className="review-field min-w-0 flex-1"/>
          <button type="submit" disabled={busy || loading} className="review-btn">Search</button>
        </form>
        {searchError && <p role="alert" className="text-xs text-[color:var(--bad)]">{searchError}</p>}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-base font-semibold">{historyReview ? 'Last inspected' : 'Current'} step {step.step_index + 1}</h3>
          {formal && <span className="review-chip">Check {session?.queries_current}/{session?.query_budget}</span>}
        </div>
        <div className="rounded-lg bg-[#f7f6f3] p-2.5">
          <div className="text-[13px]"><span className="text-[color:var(--subtle)]">Action </span><span className="font-semibold">{actionType}</span></div>
          {Object.keys(actionArguments).length > 0 && <dl className="review-kv mt-1.5">{Object.entries(actionArguments).map(([key, value]) => <div className="contents" key={key}>
            <dt>{key}</dt><dd>{typeof value === 'object' ? JSON.stringify(value) : String(value)}</dd>
          </div>)}</dl>}
          <details className="review-disclosure mt-1.5"><summary>Full parameters</summary>
            <pre aria-label="Action parameters" className="review-code mt-1">{JSON.stringify(actionData, null, 2)}</pre>
          </details>
        </div>
        <StepEvidence step={step}/>
        {probabilitySummary && <div aria-label="Probability summary" className="grid grid-cols-[auto_1fr_1fr] gap-x-3 gap-y-1 rounded-lg bg-[#f7f6f3] p-2.5 text-xs tabular-nums">
          <span /> <span className="text-center font-semibold text-[color:var(--muted)]">before</span><span className="text-center font-semibold text-[color:var(--muted)]">after</span>
          {([['Maximum', 'maximum'], ['Cumulative', 'cumulative'], ['Average', 'average']] as const).map(([label, key]) => <div className="contents" key={key}>
            <span className="text-[color:var(--subtle)]">{label}</span><span className="text-center">{displayProbability(probabilitySummary.before[key])}</span><span className="text-center">{displayProbability(probabilitySummary.after[key])}</span>
          </div>)}
        </div>}
        {formal && <section aria-label="Revisit" className="space-y-1.5 rounded-lg bg-[#f7f6f3] p-2.5">
          <div className="flex gap-2">
            <select aria-label="Revisit step" className="review-field min-w-0 flex-1 !py-1.5 !text-xs" disabled={busy || loading || !revisitEvent} value={revisitEvent ? String(revisitEvent.event_id) : ''} onChange={event => setRevisitTarget(event.target.value)}>
              {!revisitEvent && <option value="">No previous answers</option>}
              {revisitAnswers.map(event => <option key={event.event_id} value={event.event_id}>Step {event.checkpoint + 1} ({event.answer})</option>)}
            </select>
            <button className="review-btn !px-2.5 !py-1.5 !text-xs" disabled={busy || loading || !revisitEvent} onClick={() => { if (revisitEvent) void action('revisit', { target: revisitEvent.event_id }); }}>{revisitEvent ? `Revisit step ${revisitEvent.checkpoint + 1}` : 'Revisit'}</button>
          </div>
          <p className="review-help">{revisitEvent ? 'Restore the earlier interval and answer again. Used checks are not refunded.' : 'No earlier answer is available within the remaining budget.'}</p>
        </section>}
      </div>
      <div className="review-answer-dock space-y-2">
        <div className="flex items-center justify-between gap-2">
          <div>
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[color:var(--subtle)]">{loading ? "Loading" : paused ? "Paused" : session?.timing_active ? "Timing" : "Preparing"}</div>
            <Stopwatch key={`${session?.study_id}:${session?.cursor}:${session?.revision || 0}`} seconds={(formal && !historyReview ? session?.current_check_seconds : session?.active_seconds) || 0} active={!!session?.timing_active && !paused}/>
          </div>
          {!formal && <button className="review-btn !px-2.5 !py-1.5 !text-xs" disabled={busy || loading} onClick={() => {
            if (imageFailed) {
                setError("");
                setImageRetry(n => n + 1);
            }
            else
                void action(paused ? (historyReview ? 'history' : "ready") : "pause");
          }}>{imageFailed ? "Reload" : paused ? "Resume" : "Pause"}</button>}
          {formal && imageFailed && <button className="review-btn !px-2.5 !py-1.5 !text-xs" disabled={busy} onClick={() => { setError(""); setImageRetry(n => n + 1); }}>Reload images</button>}
        </div>
        <div className="grid grid-cols-4 gap-1.5 lg:grid-cols-2 lg:gap-2">
          {buttons.map(([answer, label]) => <button key={answer} className="review-answer" disabled={busy || loading || paused || historyReview || !session?.timing_active} onClick={() => void action("answer", { answer })}>{label}</button>)}
        </div>
        {formal && <div className="grid grid-cols-2 gap-1.5">
          {!historyReview && <button className="review-btn !py-1.5 !text-xs" disabled={busy} onClick={() => void action('missing')}>Evidence missing</button>}
          <button className={`review-btn !py-1.5 !text-xs ${historyReview ? 'col-span-2' : ''}`} disabled={busy} onClick={() => void action('abandon')}>End as unresolved</button>
        </div>}
        <p className="hidden text-xs text-[color:var(--subtle)] lg:block">{formal ? historyReview ? 'Review previous checks or end this trajectory.' : 'The system selects each check. Choosing at ends this trajectory.' : 'Scroll over screenshots to inspect other steps.'}</p>
      </div>
    </aside>;
    };

    const inspecting = !!session && !!packet && !needsPreview && !session.completed && !session.block_break_due;
    const progress = session ? isInteractiveProtocol(session.protocol)
        ? `${session.sessions_completed}/${session.sessions_total} trajectories complete · query ${session.queries_current}/${session.query_budget}`
        : `${session.answers_saved ?? session.cursor}/${session.total} answers saved` : '';

    const statusBar = session && <div className="review-panel flex w-full flex-shrink-0 flex-wrap items-center gap-x-3 gap-y-2 px-3 py-2 text-[13px]">
      <span className="font-semibold">{session.participant}</span>
      {session.cost_fold && <span className="review-chip">{session.cost_fold === "A" ? "Training" : "Test"} trajectory {session.fold_trajectory_number}/{session.fold_trajectory_count ?? 25}</span>}
      <span className="text-[color:var(--muted)]">{progress}</span>
      <button className="review-btn ml-auto !px-3 !py-1.5 !text-xs" disabled={busy} onClick={async () => {
            if (needsPreview || await action("pause")) {
                current.current = null;
                setSession(null);
            }
        }}>Save and exit</button>
    </div>;

    return <main className={inspecting ? "flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-3 pb-40 lg:overflow-hidden lg:pb-3" : "min-h-0 flex-1 overflow-y-auto"}>
    {error && <div role="alert" className="m-3 rounded-lg border border-[#e3b7b0] bg-[color:var(--bad-bg)] p-3 text-[13px] text-[color:var(--bad)]">{error}</div>}
    {!session ? <div className="mx-auto w-full max-w-5xl space-y-4 p-4 sm:p-6">
      <section className="review-panel space-y-4 p-5">
        <div>
          <p className="review-eyebrow">{formal ? 'RQ1 · interactive root localization' : 'RQ2–4 · timed root-step judgments'}</p>
          <h2 className="review-title mt-1">{formal ? 'Interactive review' : 'Step timing'}</h2>
          <p className="review-help mt-1">{formal ? `${studies.find(s => s.id === study)?.trajectory_count ?? 50} held-out trajectories × ${studies.find(s => s.id === study)?.participants.length ?? 6} reviewers · up to eight checks per trajectory · a break after every five trajectories.` : 'One judgment per step, timed from the moment the evidence is ready.'}</p>
        </div>
        <div className="grid gap-3 sm:grid-cols-2">
          <label className="block"><span className="review-label">Study</span>
            <select className="review-field" value={study} onChange={e => { setStudy(e.target.value); setParticipant(""); }}>
              <option value="">Select a study</option>{visibleStudies.map(s => <option key={s.id} value={s.id}>{studyName(s)}</option>)}
            </select>
          </label>
          <label className="block"><span className="review-label">Reviewer ID</span>
            <select className="review-field" disabled={!study} value={participant} onChange={e => setParticipant(e.target.value)}>
              <option value="">{study ? "Select your ID" : "Select a study first"}</option>{studies.find(s => s.id === study)?.participants.map(p => <option key={p}>{p}</option>)}
            </select>
          </label>
        </div>
        <p className="review-help">Complete the shared training and individual practice before reviewing. Choose before, at, or after relative to the current action; choose uncertain when the evidence is insufficient.</p>
        <button className="review-btn review-btn--primary" disabled={!study || !participant || busy} onClick={() => void enter()}>Start / resume review</button>
        {!visibleStudies.length && <p className="review-help">{formal ? 'No interactive study is configured. Import H50 probabilities and A-trained reviewer cost predictions in Study setup below.' : 'No training or test study is configured yet. Create them separately below.'}</p>}
      </section>
      {formal && <InteractiveTrajectoryRoster study={study} participant={participant} busy={busy} onOpen={enter}/>}
      <details open={setupOpen} onToggle={e => setSetupOpen(e.currentTarget.open)} className="review-panel p-4">
        <summary className="cursor-pointer text-[15px] font-semibold">Study setup and export</summary>
        <div className="mt-4 space-y-4">
          <p className="review-help">{!formal ? "Import all 100 local trajectories, then supply their fixed seed-17 allocation and final MTransition probabilities. A25 and B25 each require six reviewers and 8/9/8 short/medium/long trajectories." : "Import all 100 local trajectories, then supply the fixed seed-17 allocation, H50 final MTransition probabilities and six A25-trained CatBoost cost vectors per trajectory. H50 requires 16/18/16 short/medium/long trajectories; eight checks and five-trajectory blocks are fixed. Supply matched H_a/H_b halves and choose a comparison arm to run a counterbalanced crossover study."} The server checks the declared task roster and model identities.</p>
          <div className="grid gap-3 sm:grid-cols-2">
            {!formal && <label className="block"><span className="review-label">Study mode</span>
              <select aria-label="Study mode" className="review-field" value={mode} onChange={e => { const next = e.target.value; setMode(next); setName(next === "train" ? "RQ2–4: six reviewers × 25 training trajectories" : "RQ2–4: six reviewers × 25 test trajectories"); }}>
                <option value="train">RQ2–4: training, six × 25 (A)</option><option value="test">RQ2–4: test, six × 25 (B)</option>
              </select>
            </label>}
            {formal && <label className="block"><span className="review-label">Comparison arm</span>
              <select aria-label="Comparison arm" className="review-field" value={controlPolicy} onChange={e => setControlPolicy(e.target.value as ControlPolicy)}>
                <option value="">Single-arm SOCRATES (DP)</option>
                <option value="probability">Crossover vs. probability-first</option>
                <option value="midpoint">Crossover vs. midpoint</option>
                <option value="scan">Crossover vs. linear scan</option>
              </select>
            </label>}
            <label className="block"><span className="review-label">Study name</span>
              <input aria-label="Study name" className="review-field" value={name} onChange={e => setName(e.target.value)}/>
            </label>
            <label className="block"><span className="review-label">Six reviewer IDs</span>
              <input aria-label="Six reviewer IDs" className="review-field" value={aliases} onChange={e => setAliases(e.target.value)}/>
              <span className="review-help mt-1 block">Comma-separated, in the fixed allocation order.</span>
            </label>
          </div>
          <label className="block"><span className="review-label">Shared allocation and runtime inputs JSON</span>
            <textarea aria-label="Shared allocation and runtime inputs JSON" rows={8} className="review-field font-mono !text-[11px] !leading-relaxed" value={frozen} onChange={e => setFrozen(e.target.value)} placeholder={'{"allocation":{"protocol":"socrates-allocation","seed":17,"groups":{"A":[],"B":[],"S":[],"H":[]},"tasks":{},"duplicate_groups":{}},"practice_task_ids":[],"prompt_development_task_ids":[],"probability_identity":"MTransition","cost_fit_fold":"A","cost_fit_task_ids":[],"cost_identity":"CatBoost","episodes":{}}'}/>
          </label>
          <button className="review-btn" disabled={busy || !frozen.trim()} onClick={async () => {
                setBusy(true);
                setError("");
                try {
                    const value = await request("/api/random-inspection/studies", formalStudyInput(name, mode,
                        aliases.split(",").map(p => p.trim()), frozen, controlPolicy));
                    await refreshStudies();
                    setStudy(value.id);
                    setParticipant("");
                }
                catch (e) {
                    setError((e as Error).message);
                }
                finally {
                    setBusy(false);
                }
            }}>Create fixed study roster</button>
          {visibleStudies.length > 0 && <div className="space-y-1 border-t border-[color:var(--line)] pt-3">
            <span className="review-label">Export</span>
            {visibleStudies.map(s => <div key={s.id} className="text-[13px]"><a className="text-[color:var(--accent)] underline" href={`/api/random-inspection/studies/${s.id}/export`} download>Export answers and events: {studyName(s)}</a></div>)}
          </div>}
        </div>
      </details>
    </div> : inspecting ? <>
      {statusBar}
      <div className="review-panel flex flex-shrink-0 items-start gap-3 px-3 py-2">
        <span className="review-eyebrow mt-0.5 flex-shrink-0">Task</span>
        <p className="min-w-0 flex-1 overflow-auto text-[13px] leading-5" style={{ maxHeight: '3.4em' }}>{packet!.instruction}</p>
      </div>
      {paused && !loading && <div role="status" className="review-banner flex-shrink-0">
        <PauseCircle size={16} aria-hidden/>
        <span><strong>Timing stopped.</strong> No inspection time is being recorded.{formal ? ' Return to this window to resume.' : ' Use Resume to continue.'}</span>
      </div>}
      {/* The strip and the inspector share the viewport on desktop and stack below it, so
          the answer controls stay reachable without page travel in either arrangement. */}
      <div className="grid gap-3 lg:min-h-0 lg:flex-1 lg:grid-cols-[minmax(0,1fr)_336px]">
        <div className="flex min-w-0 flex-col lg:min-h-0">
          <div className="mb-3 flex-shrink-0"><TrajectoryEvidence packet={packet!}/></div>
          <div className="flex h-[440px] flex-col lg:h-auto lg:min-h-0 lg:flex-1">
            <TrajectoryStateStrip ref={strip} showPost steps={packet!.context.map(s => ({ index: s.step_index, pre: imageUrl(s, 'pre'), post: imageUrl(s, 'post'), probability: packet!.mtransition_pmf?.[s.step_index], tapPosition: s.action?.tap_position_normalized }))} focus={packet!.step.step_index} trajectoryKey={packet!.episode_id} trackingKey={trackingKey} trackingActive={!!session?.timing_active && !paused && !loading && !busy} onBrowse={browsing.record}/>
          </div>
        </div>
        {renderInspector(packet!.step)}
      </div>
    </> : <div className="flex min-h-full flex-col gap-3 p-4 sm:p-6">
      {statusBar}
      <div className="grid flex-1 place-items-center">
        {session.completed ? <section className="review-panel w-full max-w-xl p-8 text-center">
          <CheckCircle2 size={32} className="mx-auto text-[color:var(--good)]" aria-hidden/>
          <h2 className="review-title mt-3">Session finished</h2>
          <p className="mt-2 text-[15px] text-[color:var(--good)]">Review complete. Thank you; your answers have been saved.</p>
          <p className="review-help mt-3">{progress}</p>
        </section> : session.block_break_due ? <section className="review-panel w-full max-w-xl p-8 text-center">
          <p className="review-eyebrow">Scheduled break</p>
          <h2 className="review-title mt-1">Block {session.blocks_completed} complete</h2>
          <p className="review-help mt-2">Take a break. Continue when ready for the next five trajectories.</p>
          <button className="review-btn review-btn--primary mt-5" disabled={busy} onClick={() => void action('continue_block')}>Continue</button>
        </section> : packet && <section className="review-panel w-full max-w-3xl p-6">
          <p className="review-eyebrow">{formal ? `RQ1 · Trajectory ${(session.sessions_completed || 0) + 1}/${session.sessions_total}` : `RQ2–4 · ${session.cost_fold === 'A' ? 'Training' : 'Test'} trajectory ${session.fold_trajectory_number}/${session.fold_trajectory_count}`}</p>
          <h2 className="review-title mt-1">Task details</h2>
          <p className="mt-3 whitespace-pre-wrap break-words text-[15px] leading-7">{packet.instruction}</p>
          <div className="mt-4"><TrajectoryEvidence packet={packet}/></div>
          <p className="review-help mt-4">Read the task before starting. Preview time is not included in inspection time.</p>
          <button className="review-btn review-btn--primary mt-4" onClick={() => setApprovedPreviewKey(previewKey)}>Start review</button>
        </section>}
      </div>
    </div>}
  </main>;
}
