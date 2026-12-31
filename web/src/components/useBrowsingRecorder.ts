import { useCallback, useEffect, useRef } from 'react';
import type { BrowseSample } from './useTrajectoryBrowsing';

const storageKey = 'socrates-pending-browsing';

type Identity = {
    study_id: string;
    participant: string;
    ordinal: number;
    revision?: number;
    episode_id: string;
    step_offset: number;
};

type Batch = Identity & {
    batch_id: string;
    samples: BrowseSample[];
};

// Samples are batched, persisted locally and sent in order. A batch leaves the queue
// only once the server accepts it, and the closing flush uses keepalive so the records
// of a finished interval survive the page being torn down.
export function useBrowsingRecorder(onError: (message: string) => void) {
    const samples = useRef(new Map<string, BrowseSample[]>());
    const batches = useRef<Batch[]>([]);
    const chain = useRef<Promise<void>>(Promise.resolve());
    const record = useCallback((key: string, sample: BrowseSample) => {
        const pending = samples.current.get(key) || [];
        pending.push(sample);
        samples.current.set(key, pending);
    }, []);
    const save = useCallback((keepalive = false) => {
        for (const [key, values] of samples.current) {
            while (values.length)
                batches.current.push({ ...JSON.parse(key),
                    batch_id: crypto.randomUUID(), samples: values.splice(0, 50) });
        }
        samples.current.clear();
        localStorage.setItem(storageKey, JSON.stringify(batches.current));
        const send = async () => {
            while (batches.current.length) {
                const batch = batches.current[0];
                const { study_id, participant, ...body } = batch;
                const result = await fetch(`/api/random-inspection/studies/${study_id}/browsing`, {
                    method: 'POST', keepalive, headers: { 'Content-Type': 'application/json', 'X-SOCRATES-Reviewer': participant },
                    body: JSON.stringify(body),
                });
                if (!result.ok)
                    throw new Error('Browsing records have not been saved. Check the connection and retry.');
                batches.current = batches.current.filter(item => item.batch_id !== batch.batch_id);
                localStorage.setItem(storageKey, JSON.stringify(batches.current));
            }
        };
        chain.current = chain.current.catch(() => { }).then(send);
        return chain.current;
    }, []);
    useEffect(() => {
        batches.current = JSON.parse(localStorage.getItem(storageKey) || '[]');
        const timer = setInterval(() => { void save().catch(e => onError(e.message)); }, 5000);
        return () => { clearInterval(timer); void save(true).catch(e => onError(e.message)); };
    }, [save, onError]);
    return { record, save };
}
