import { useEffect } from 'react';

/** Position the highlight on the hovered glass surface without rerendering its content. */
export function useGlassControls() {
  useEffect(() => {
    const available = window.matchMedia('(hover: hover) and (pointer: fine) and (prefers-reduced-motion: no-preference)');
    let frame: number;
    let control: HTMLElement | null = null;

    function reset() {
      cancelAnimationFrame(frame);
      control?.style.removeProperty('--light-shift');
      control = null;
    }

    function follow(event: PointerEvent) {
      if (!available.matches || event.pointerType === 'touch' || !(event.target instanceof Element)) return;
      const next = event.target.closest<HTMLElement>('.button-primary, .button-glass, .saung-play, .step-arrow');
      if (next !== control) reset();
      control = next;
      if (!control) return;
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        if (!control?.isConnected) return;
        const bounds = control.getBoundingClientRect();
        const offset = (event.clientX - bounds.left) / bounds.width - .5;
        control.style.setProperty('--light-shift', `${offset * 88}%`);
      });
    }

    available.addEventListener('change', reset);
    document.addEventListener('pointermove', follow, { passive: true });
    document.addEventListener('pointerleave', reset);
    return () => {
      available.removeEventListener('change', reset);
      document.removeEventListener('pointermove', follow);
      document.removeEventListener('pointerleave', reset);
      reset();
    };
  }, []);
}
