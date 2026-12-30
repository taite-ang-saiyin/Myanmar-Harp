import { useLayoutEffect, useRef } from 'react';
import './glass-lens.css';

/** The parent uses equal columns. All distances are measured in columns, even during resize. */
export default function GlassLens({ active, count }: { active: number; count: number }) {
  const lens = useRef<HTMLSpanElement>(null);
  const spring = useRef({ position: active, velocity: 0 });

  useLayoutEffect(() => {
    const element = lens.current;
    if (!element) return;
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    const state = spring.current;
    let frame: number;
    let previous = performance.now();

    function paint() {
      if (!element || active < 0) return;
      // Keep the centre moving continuously when a hover reverses mid-flight.
      const stretch = .24 * Math.tanh(Math.abs(state.velocity) / 12);
      element.style.transform = `translate3d(${100 * state.position}%, 0, 0) scale(${1 + stretch}, ${1 - stretch * .46})`;
    }

    function settle() {
      cancelAnimationFrame(frame);
      state.position = active;
      state.velocity = 0;
      paint();
    }

    function follow(now: number) {
      // Small substeps keep the spring stable on slower devices.
      let remaining = Math.min((now - previous) / 1000, .05);
      previous = now;
      while (remaining > 0) {
        const dt = Math.min(remaining, 1 / 240);
        const acceleration = (active - state.position) * 430 - state.velocity * 32;
        state.velocity += acceleration * dt;
        state.position += state.velocity * dt;
        remaining -= dt;
      }
      if (Math.abs(active - state.position) < .0005 && Math.abs(state.velocity) < .01) {
        settle();
        return;
      }
      paint();
      frame = requestAnimationFrame(follow);
    }

    if (motion.matches || active < 0 || state.position === -1 || (state.position === active && !state.velocity)) {
      settle();
    } else {
      frame = requestAnimationFrame(follow);
    }
    motion.addEventListener('change', settle);
    return () => {
      cancelAnimationFrame(frame);
      motion.removeEventListener('change', settle);
    };
  }, [active]);

  return (
    <span aria-hidden="true" className="glass-rail" style={{ opacity: active < 0 ? 0 : 1 }}>
      <span ref={lens} className="glass-lens" style={{ width: `${100 / count}%` }} />
    </span>
  );
}
