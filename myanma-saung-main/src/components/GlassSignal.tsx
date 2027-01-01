import { useEffect, useId, useRef, type ReactNode } from 'react';
import './glass-signal.css';

const strands = Array.from({ length: 17 }, (_, i) => i / 16);

// Decorative ribbons from the Capstone visualizer. Only the SVG changes each
// frame. The upload hit area and the actual progress indicator stay still.
function GlassSignal({ signal, children }: { signal?: string; children?: ReactNode }) {
  const ref = useRef<HTMLSpanElement>(null);
  const pulse = useRef<() => void>();
  const id = useId();

  useEffect(() => {
    const el = ref.current!;
    const curves = el.querySelectorAll('.signal-strings path');
    const [upper, lower] = el.querySelectorAll('.signal-film path');
    const reduced = matchMedia('(prefers-reduced-motion: reduce), (prefers-reduced-transparency: reduce), (prefers-contrast: more), (forced-colors: active)');

    function draw(time: number, swell: number) {
      const left = Math.sin(time * 1.45), right = Math.sin(time * 1.32 + 2);
      const lift = 12 * Math.sin(time * 1.8);
      const amplitude = 1 + .12 * Math.sin(time * 1.16) + .32 * swell;
      curves.forEach((path, i) => {
        const t = strands[i];
        const strand = (2 * t - 1) * amplitude;
        const flow = Math.sin(time * 2.1 - t * 3.1);
        path.setAttribute('d', `M0 90 C68 ${90 + 45*strand + lift} 92 ${90 - 59*strand + 12*flow}
          ${132 + 38*t + 20*left} ${90 + 10*flow} S${221 + 36*t} ${90 + 73*strand - lift} 300 90
          S${365 + 42*t} ${90 - 80*strand - 15*flow} ${425 + 46*t + 17*right} ${90 - 10*flow}
          S543 ${90 - 65*strand + lift} 600 90`);
      });
      upper.setAttribute('d', `M8 86C21 ${15 + 12*left} 109 ${66 + 19*right} 133 35C96-14 15 5 8 86`);
      lower.setAttribute('d', `M13 101C38 ${157 - 18*right} 131 ${93 - 23*left} 155 70C158 164 35 188 13 101`);
    }

    draw(0, 0);
    if (!window.IntersectionObserver) return;
    let visible = false, frame = 0, last = 0, time = 0, age = 2;
    function animate(now: number) {
      frame = requestAnimationFrame(animate);
      if (now - last < 1000 / 60 - .5) return;
      const dt = Math.min((now - last) / 1000, .065);
      last = now;
      age += dt;
      const swell = age < 1 ? Math.sin(age * Math.PI) * (1 - age) * 1.7 : 0;
      time += dt * (1 + 1.8 * swell);
      draw(time, swell);
    }
    function sync() {
      cancelAnimationFrame(frame);
      const playing = visible && !document.hidden && !reduced.matches;
      el.toggleAttribute('data-playing', playing);
      if (playing) {
        last = performance.now();
        frame = requestAnimationFrame(animate);
      } else if (reduced.matches) {
        age = 2;
        el.removeAttribute('data-surge');
        draw(0, 0);
      }
    }
    function surge(event?: PointerEvent) {
      if (reduced.matches || document.hidden || (event && event.button !== 0)) return;
      age = 0;
      // Restart just the brief echoes, preserving the lens's drift.
      if (el.hasAttribute('data-surge')) {
        el.getAnimations?.({ subtree: true }).forEach(animation => {
          if ('animationName' in animation && String(animation.animationName).startsWith('signal-surge')) {
            animation.currentTime = 0;
          }
        });
      }
      el.setAttribute('data-surge', '');
    }
    const surface = el.parentElement!;
    surface.addEventListener('pointerdown', surge);
    pulse.current = surge;
    const observer = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      sync();
    });
    observer.observe(el);
    document.addEventListener('visibilitychange', sync);
    reduced.addEventListener('change', sync);
    return () => {
      pulse.current = undefined;
      observer.disconnect();
      cancelAnimationFrame(frame);
      surface.removeEventListener('pointerdown', surge);
      document.removeEventListener('visibilitychange', sync);
      reduced.removeEventListener('change', sync);
    };
  }, []);

  useEffect(() => {
    if (signal) pulse.current?.();
  }, [signal]);

  return (
    <span className="glass-signal" ref={ref} aria-hidden="true" onAnimationEnd={event => {
      if (event.animationName === 'signal-surge-echo' && event.nativeEvent.pseudoElement === '::after') {
        event.currentTarget.removeAttribute('data-surge');
      }
    }}>
      <svg className="signal-strings" viewBox="0 0 600 180" preserveAspectRatio="none">
        <defs>
          <linearGradient id={id + '-ribbon'}>
            <stop stopColor="currentColor" stopOpacity="0" />
            <stop offset=".24" stopColor="currentColor" />
            <stop offset=".55" stopColor="#c38749" />
            <stop offset=".8" stopColor="currentColor" />
            <stop offset="1" stopColor="currentColor" stopOpacity="0" />
          </linearGradient>
        </defs>
        <g stroke={`url(#${id}-ribbon)`} fill="none" strokeWidth="1.2">
          {strands.map(t => <path key={t} opacity={.25 + .38 * Math.abs(2*t - 1)} />)}
        </g>
      </svg>
      <span className="signal-rim" />
      <span className="signal-lens">
        <span className="signal-core" />
        <svg className="signal-film" viewBox="0 0 160 160" fill={`url(#${id}-film)`}>
          <defs>
            <linearGradient id={id + '-film'} x1="0" y1=".1" x2=".25" y2="1">
              <stop stopColor="white" stopOpacity=".9" /><stop offset=".35" stopColor="white" stopOpacity=".08" />
              <stop offset=".8" stopColor="white" stopOpacity=".34" /><stop offset="1" stopColor="white" stopOpacity=".85" />
            </linearGradient>
          </defs>
          <path opacity=".7" />
          <path opacity=".57" />
          <path d="M23 40Q47 7 82 10M118 140Q143 125 149 99" fill="none" stroke={`url(#${id}-film)`} strokeWidth="3" strokeLinecap="round" />
        </svg>
        {children || <span className="signal-bars">{[12, 24, 39, 55, 28, 36, 12].map((height, i) =>
          <i key={i} style={{ height: height + '%', animationDelay: i * -105 + 'ms' }} />
        )}</span>}
      </span>
    </span>
  );
}

export default GlassSignal;
