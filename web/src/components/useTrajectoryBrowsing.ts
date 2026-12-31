import { useEffect, useRef, type RefObject } from 'react';
export type BrowseSample = {
    kind: 'wheel' | 'scroll' | 'dwell' | 'flush';
    started_at_ms: number;
    ended_at_ms: number;
    duration_ms: number;
    scroll_active_ms: number;
    scroll_distance_px: number;
    scroll_from_px: number;
    scroll_to_px: number;
    viewport_width_px: number;
    visible_step_indices: number[];
    center_step_index: number | null;
    context_view: boolean;
    wheel_delta_x: number;
    wheel_delta_y: number;
    wheel_delta_mode: number;
};
// Browsing is measured as horizontal travel over the state strip: distance, active
// motion time and the steps in view. Samples are emitted only while the window is
// focused and visible, and only travel the reviewer initiated is counted, so centring
// a newly selected checkpoint is not recorded as inspection.
export function useTrajectoryBrowsing(container: RefObject<HTMLDivElement | null>, focus: number, key: string | undefined, enabled: boolean, onSample?: (key: string, sample: BrowseSample) => void) {
    const callback = useRef(onSample);
    callback.current = onSample;
    const flush = useRef<() => void>(() => { });
    const navigation = useRef({ key, moved: false });
    useEffect(() => {
        const element = container.current;
        if (!element || !key || !enabled)
            return;
        if (navigation.current.key !== key)
            navigation.current = { key, moved: false };
        // A sample names the steps in view and whether the reviewer has moved away from
        // the presented checkpoint, which separates evidence browsing from the check itself.
        const snapshot = () => {
            const bounds = element.getBoundingClientRect();
            const cards = [...element.querySelectorAll<HTMLElement>('[data-step-index]')]
                .map(card => ({ index: Number(card.dataset.stepIndex), rect: card.getBoundingClientRect() }))
                .filter(card => card.rect.right > bounds.left + 1 && card.rect.left < bounds.right - 1);
            const center = [...cards].sort((a, b) => Math.abs((a.rect.left + a.rect.right - bounds.left - bounds.right) / 2)
                - Math.abs((b.rect.left + b.rect.right - bounds.left - bounds.right) / 2))[0]?.index ?? null;
            return { left: element.scrollLeft, width: Math.max(1, element.clientWidth),
                visible: cards.map(card => card.index), center,
                context: navigation.current.moved && center !== null && center !== focus };
        };
        let previous = snapshot();
        let last = performance.now();
        let running = !document.hidden && document.hasFocus();
        let userInput = false;
        let position = element.scrollLeft;
        let distance = 0;
        let motion: [
            number,
            number
        ][] = [];
        let scrollTimer: ReturnType<typeof setTimeout> | undefined;
        const emit = (kind: BrowseSample['kind'], wheel?: WheelEvent) => {
            if (!running)
                return;
            const now = performance.now();
            const next = snapshot();
            const active = motion.reduce((sum, [start, end]) => sum + Math.max(0, Math.min(now, end) - Math.max(last, start)), 0);
            callback.current?.(key, { kind, started_at_ms: performance.timeOrigin + last,
                ended_at_ms: performance.timeOrigin + now, duration_ms: Math.max(0, now - last),
                scroll_active_ms: active, scroll_distance_px: distance,
                scroll_from_px: previous.left, scroll_to_px: next.left, viewport_width_px: previous.width,
                visible_step_indices: previous.visible, center_step_index: previous.center, context_view: previous.context,
                wheel_delta_x: wheel?.deltaX ?? 0, wheel_delta_y: wheel?.deltaY ?? 0, wheel_delta_mode: wheel?.deltaMode ?? 0 });
            motion = motion.filter(([, end]) => end > now);
            previous = next;
            last = now;
            distance = 0;
        };
        flush.current = () => emit('flush');
        const wheel = (event: WheelEvent) => { if (running) {
            userInput = true;
            emit('wheel', event);
        } };
        const intent = () => { if (running)
            userInput = true; };
        const scroll = () => {
            const next = element.scrollLeft;
            if (!running || !userInput) {
                position = next;
                return;
            }
            distance += Math.abs(next - position);
            position = next;
            navigation.current.moved = true;
            const now = performance.now();
            // Consecutive scroll events extend one motion window, so active motion time is
            // the union of the intervals during which the strip was actually moving.
            const tail = motion[motion.length - 1];
            if (tail && tail[1] >= now)
                tail[1] = now + 250;
            else
                motion.push([now, now + 250]);
            if (!scrollTimer)
                scrollTimer = setTimeout(() => { scrollTimer = undefined; emit('scroll'); }, 100);
        };
        const stop = () => { emit('flush'); running = false; };
        const start = () => {
            if (running || document.hidden || !document.hasFocus())
                return;
            previous = snapshot();
            position = element.scrollLeft;
            last = performance.now();
            distance = 0;
            motion = [];
            running = true;
        };
        const visibility = () => { if (document.hidden)
            stop();
        else
            start(); };
        element.addEventListener('wheel', wheel, { passive: true });
        element.addEventListener('pointerdown', intent);
        element.addEventListener('keydown', intent);
        element.addEventListener('trajectory-navigate', intent);
        element.addEventListener('scroll', scroll, { passive: true });
        window.addEventListener('blur', stop);
        window.addEventListener('focus', start);
        document.addEventListener('visibilitychange', visibility);
        const timer = setInterval(() => emit('dwell'), 1000);
        return () => {
            stop();
            flush.current = () => { };
            clearInterval(timer);
            if (scrollTimer)
                clearTimeout(scrollTimer);
            element.removeEventListener('wheel', wheel);
            element.removeEventListener('pointerdown', intent);
            element.removeEventListener('keydown', intent);
            element.removeEventListener('scroll', scroll);
            element.removeEventListener('trajectory-navigate', intent);
            window.removeEventListener('blur', stop);
            window.removeEventListener('focus', start);
            document.removeEventListener('visibilitychange', visibility);
        };
    }, [key, enabled, focus, container]);
    return () => flush.current();
}
