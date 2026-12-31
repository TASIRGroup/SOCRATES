import { forwardRef, useEffect, useImperativeHandle, useLayoutEffect, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import { useTrajectoryBrowsing, type BrowseSample } from './useTrajectoryBrowsing';
type StateStep = {
    index: number;
    pre: string;
    post: string;
    probability?: number;
    tapPosition?: {
        x: number;
        y: number;
    };
};
// The image is fitted to the card's measured height at its own aspect ratio, so the tap
// marker lands on the pixel the reviewer sees.
function Screenshot({ url, tapPosition, alt, priority, fixedHeight }: {
    url: string;
    tapPosition?: {
        x: number;
        y: number;
    };
    alt: string;
    priority: boolean;
    fixedHeight?: number;
}) {
    const box = useRef<HTMLDivElement | null>(null);
    const [height, setHeight] = useState(fixedHeight ?? 0);
    const [aspect, setAspect] = useState<number | null>(null);
    useEffect(() => {
        const element = box.current;
        if (!element || fixedHeight)
            return;
        const observer = new ResizeObserver(() => setHeight(element.clientHeight));
        observer.observe(element);
        setHeight(element.clientHeight);
        return () => observer.disconnect();
    }, [fixedHeight]);
    const point = tapPosition && [tapPosition.x, tapPosition.y].every(v => Number.isFinite(v) && v >= 0 && v <= 1) ? tapPosition : null;
    return <div ref={box} className="step-card-shot" style={fixedHeight ? { height: fixedHeight, flex: 'none' } : undefined}>
    <div className="relative" style={{ width: aspect && height ? `min(100%, ${height * aspect}px)` : '100%', height: height || '100%' }}>
      <img src={url} alt={alt} loading={priority ? "eager" : "lazy"} decoding="async" onLoad={event => setAspect(event.currentTarget.naturalWidth / event.currentTarget.naturalHeight)} className="block h-full w-full object-contain object-top"/>
      {aspect && point && <span aria-label={`Tap location ${Math.round(point.x * 100)}%, ${Math.round(point.y * 100)}%`} className="pointer-events-none absolute z-10 h-6 w-6 -translate-x-1/2 -translate-y-1/2 rounded-full border-[3px] border-red-600 bg-red-500/20 shadow-[0_0_0_1px_white]" style={{ left: `${point.x * 100}%`, top: `${point.y * 100}%` }}/>}
    </div>
  </div>;
}
// One card per recorded action, labelled by its position relative to the checkpoint.
export function buildStateFrames(steps: StateStep[], focus: number) {
    return [...new Map(steps.map(step => [step.index, step])).values()]
        .sort((a, b) => a.index - b.index)
        .map(step => ({ number: step.index + 1, url: step.pre, post: step.post, probability: step.probability, tapPosition: step.tapPosition,
        role: (step.index < focus ? 'before' : step.index === focus ? 'current' : 'after') as 'before' | 'current' | 'after' }));
}
export type TrajectoryStripHandle = {
    flush: () => void;
    searchStep: (number: number) => boolean;
    whenSettled: () => Promise<void>;
};
type Props = {
    steps: StateStep[];
    focus: number;
    showPost?: boolean;
    trajectoryKey?: string;
    trackingKey?: string;
    trackingActive?: boolean;
    onBrowse?: (key: string, sample: BrowseSample) => void;
};
const ROLE_CLASS = { before: '', current: 'step-card--current', after: 'step-card--later' };
const ROLE_LABEL = { before: 'Earlier step', current: 'Current step', after: 'Later step' };
export default forwardRef<TrajectoryStripHandle, Props>(function TrajectoryStateStrip({ steps, focus, trajectoryKey, trackingKey, trackingActive = false, onBrowse, showPost = false }, ref) {
    const frames = buildStateFrames(steps, focus);
    const strip = useRef<HTMLDivElement | null>(null);
    const current = useRef<HTMLElement | null>(null);
    const previousFocus = useRef<{
        trajectoryKey?: string;
        focus: number;
    } | null>(null);
    const settled = useRef<Promise<void>>(Promise.resolve());
    const [centre, setCentre] = useState<number | null>(null);
    useLayoutEffect(() => {
        const container = strip.current;
        const target = current.current;
        if (!container || !target)
            return;
        const changedStep = previousFocus.current !== null && previousFocus.current.trajectoryKey === trajectoryKey
            && previousFocus.current.focus !== focus;
        const smooth = changedStep && !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        previousFocus.current = { trajectoryKey, focus };
        const left = Math.min(Math.max(0, container.scrollWidth - container.clientWidth), Math.max(0, target.offsetLeft - (container.clientWidth - target.clientWidth) / 2));
        settled.current = smooth && Math.abs(container.scrollLeft - left) > 1
            ? new Promise<void>(resolve => {
                const done = () => { window.clearTimeout(timeout); container.removeEventListener('scrollend', done); resolve(); };
                const timeout = window.setTimeout(done, 1200);
                container.addEventListener('scrollend', done, { once: true });
            }) : Promise.resolve();
        container.scrollTo({
            left,
            behavior: smooth ? 'smooth' : 'instant',
        });
    }, [focus, frames.length, trackingKey, trajectoryKey]);
    const flush = useTrajectoryBrowsing(strip, focus, trackingKey, trackingActive, onBrowse);
    const goTo = (number: number) => {
        const container = strip.current;
        if (!container || !Number.isInteger(number))
            return false;
        const target = container.querySelector<HTMLElement>(`[data-step-index="${number - 1}"]`);
        if (!target)
            return false;
        flush();
        container.dispatchEvent(new Event('trajectory-navigate'));
        container.scrollTo({ left: Math.max(0, target.offsetLeft - (container.clientWidth - target.clientWidth) / 2),
            behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' });
        return true;
    };
    useImperativeHandle(ref, () => ({ flush, whenSettled: () => settled.current, searchStep: goTo }));
    useEffect(() => {
        const container = strip.current;
        if (!container)
            return;
        // A vertical wheel over the strip travels horizontally, which is the axis the
        // browsing recorder measures.
        const horizontalWheel = (event: WheelEvent) => {
            if (container.scrollWidth <= container.clientWidth || Math.abs(event.deltaX) >= Math.abs(event.deltaY))
                return;
            const unit = event.deltaMode === WheelEvent.DOM_DELTA_LINE
                ? 36
                : event.deltaMode === WheelEvent.DOM_DELTA_PAGE
                    ? container.clientWidth
                    : 1;
            event.preventDefault();
            container.scrollLeft += event.deltaY * unit;
        };
        const nearest = () => {
            const bounds = container.getBoundingClientRect();
            const middle = (bounds.left + bounds.right) / 2;
            let best: number | null = null;
            let distance = Infinity;
            for (const card of container.querySelectorAll<HTMLElement>('[data-step-index]')) {
                const rect = card.getBoundingClientRect();
                const offset = Math.abs((rect.left + rect.right) / 2 - middle);
                if (offset < distance) { distance = offset; best = Number(card.dataset.stepIndex) + 1; }
            }
            setCentre(best);
        };
        nearest();
        container.addEventListener('wheel', horizontalWheel, { passive: false });
        container.addEventListener('scroll', nearest, { passive: true });
        const observer = new ResizeObserver(nearest);
        observer.observe(container);
        return () => {
            container.removeEventListener('wheel', horizontalWheel);
            container.removeEventListener('scroll', nearest);
            observer.disconnect();
        };
    }, [frames.length]);
    const first = frames[0]?.number ?? 1;
    const last = frames[frames.length - 1]?.number ?? first;
    return <div className="flex min-h-0 min-w-0 flex-1 flex-col">
    <div className="flex flex-shrink-0 items-center gap-2 pb-2">
      <span className="review-eyebrow">Trajectory</span>
      <span className="text-xs text-[color:var(--muted)]">Step {centre ?? focus + 1} of {last} in view · current step {focus + 1}</span>
      <div className="ml-auto flex gap-1">
        <button type="button" aria-label="Previous step" className="review-btn !px-2 !py-1" disabled={(centre ?? focus + 1) <= first} onClick={() => goTo((centre ?? focus + 1) - 1)}><ChevronLeft size={15} aria-hidden/></button>
        <button type="button" aria-label="Next step" className="review-btn !px-2 !py-1" disabled={(centre ?? focus + 1) >= last} onClick={() => goTo((centre ?? focus + 1) + 1)}><ChevronRight size={15} aria-hidden/></button>
      </div>
    </div>
    <div ref={strip} tabIndex={0} aria-label="Full trajectory" className="step-strip min-h-0 flex-1">
      {frames.map(frame => <figure key={frame.number} data-step-index={frame.number - 1} ref={frame.role === 'current' ? current : undefined} className={`step-card ${ROLE_CLASS[frame.role]}`}>
        <figcaption className="step-card-head">
          <span>{ROLE_LABEL[frame.role]} {frame.number}</span>
          {frame.probability !== undefined && <span aria-label={`Root probability for step ${frame.number}`} className="step-card-probability">{(frame.probability * 100).toFixed(1)}%</span>}
        </figcaption>
        {frame.url ? <Screenshot key={frame.url} url={frame.url} alt={`State before step ${frame.number}`} tapPosition={frame.tapPosition} priority={frame.role === 'current'}/> : <div className="step-card-shot items-center text-xs text-[color:var(--subtle)]">State unavailable</div>}
        {showPost && <details className="step-card-post review-disclosure"><summary>State after step {frame.number}</summary>
          {frame.post ? <Screenshot url={frame.post} alt={`State after step ${frame.number}`} priority={frame.role === 'current'} fixedHeight={200}/> : <p className="pt-1 text-xs text-[color:var(--subtle)]">State unavailable</p>}
        </details>}
      </figure>)}
    </div>
  </div>;
});