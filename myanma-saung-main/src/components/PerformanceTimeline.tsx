import { useEffect, useRef } from 'react';
import { formatSeconds } from '@/lib/formatSeconds';
import './analyzer-feedback.css';

export interface TimelineEventPayload {
  source: 'av' | 'vibration';
  event_time: number;
  finger_type: string;
  touched_id: number | null;
  struck_id: number | null;
  label: string;
  peak: number | null;
  candidate_score: number | null;
  confidence: number | null;
  confidence_label: string | null;
  strategy: string | null;
}

type TimelineProps = {
  events: TimelineEventPayload[];
  active: number | null;
  duration: number;
  time: number;
  onSeek: (time: number) => void;
  summary: string;
};

const eventDescription = (event: TimelineEventPayload) => {
  const estimated = event.label === 'estimated_string';
  const missing = event.struck_id == null;
  return {
    color: missing ? 'bg-stone-500' : estimated ? 'bg-amber-600' : 'bg-emerald-700',
    title: missing ? 'Unassigned' : `${estimated ? 'Estimated string' : 'String'} ${event.struck_id}`,
    detail: missing ? 'No string match' : estimated ? event.strategy || 'Estimate'
      : event.source === 'vibration' ? `Vibration score ${event.peak?.toFixed(1) ?? '–'}`
      : event.confidence == null ? 'Assigned' : `${Math.round(event.confidence * 100)}% confidence`,
  };
};

export default function PerformanceTimeline({ events, active, duration, time, onSeek, summary }: TimelineProps) {
  const list = useRef<HTMLDivElement>(null);
  const fraction = (t: number) => duration > 0 ? Math.min(1, Math.max(0, t / duration)) : 0;
  const position = (t: number) => `${fraction(t) * 100}%`;

  useEffect(() => {
    const container = list.current;
    if (!container || active === null) return;
    const row = container.children[active] as HTMLElement | undefined;
    if (!row) return;
    const top = row.offsetTop;
    const bottom = top + row.offsetHeight;
    if (top < container.scrollTop) container.scrollTop = top;
    else if (bottom > container.scrollTop + container.clientHeight) container.scrollTop = bottom - container.clientHeight;
  }, [active]);

  return (
    <section aria-label="Performance timeline" className="glass analyzer-enter flex min-w-0 flex-col gap-3 rounded-2xl p-4 lg:h-0 lg:min-h-full">
      <div>
        <div className="flex items-center justify-between gap-3">
          <h3 className="font-display text-2xl font-medium">Timeline</h3>
          <span className="text-xs font-medium tabular-nums text-muted-foreground">{formatSeconds(time)}</span>
        </div>
        <p className="text-xs text-muted-foreground">{summary}</p>
      </div>
      <div className="shrink-0 rounded-full bg-primary/[.07] px-3 shadow-inner">
        <div className="relative h-9">
          <div className="absolute inset-x-0 top-1/2 h-px bg-primary/25" />
          <div className="absolute inset-x-0 top-1/2 h-0.5 origin-left bg-primary/60"
            style={{ transform: `scaleX(${fraction(time)})` }} />
          <div className="absolute inset-y-1 w-px bg-primary" style={{ left: position(time) }} />
          {events.map((event, index) => {
            const { title, color } = eventDescription(event);
            const text = `${formatSeconds(event.event_time)} · ${title}`;
            return (
              <button
                key={index}
                type="button"
                aria-label={`Jump to ${text}`}
                title={text}
                aria-current={index === active ? 'time' : undefined}
                className={`timeline-point absolute top-1/2 grid size-6 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full focus-visible:z-20 ${index === active ? 'z-10' : ''}`}
                style={{ left: position(event.event_time) }}
                onClick={() => onSeek(event.event_time)}
              >
                <span className={`rounded-full border border-white/80 shadow-sm ${color} ${index === active ? 'size-4 ring-2 ring-primary/50' : events.length > 24 ? 'size-2' : 'size-3.5'}`} />
              </button>
            );
          })}
        </div>
      </div>
      <div ref={list} className="relative max-h-60 min-h-0 space-y-1.5 overflow-y-auto pr-1 motion-safe:scroll-smooth lg:max-h-none lg:flex-1">
        {events.map((event, index) => {
          const { title, detail, color } = eventDescription(event);
          return (
            <button
              key={index}
              type="button"
              aria-current={active === index ? 'true' : undefined}
              onClick={() => onSeek(event.event_time)}
              className="timeline-event flex w-full items-center gap-3 rounded-xl border border-transparent px-3 py-2 text-left text-xs transition-colors hover:bg-white/40 focus-visible:-outline-offset-2 aria-current:border-primary/5"
            >
              <span className={`size-2 shrink-0 rounded-full ${color}`} />
              <span className="flex-1">
                <span className="block text-[13px] font-semibold">{title}</span>
                <span className="text-muted-foreground">{detail}</span>
              </span>
              <span className="tabular-nums text-muted-foreground">{formatSeconds(event.event_time)}</span>
            </button>
          );
        })}
      </div>
    </section>
  );
}
