// Both image switchers expose the selected index and the direction of travel.
// The page owns the content and accessibility state, even during a handoff.
(() => {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const id = 'saung-slide';
  const spacing = 1.14;
  // Time, vertical travel and compression sampled from the supplied swipe.
  const motion = [
    [0, 0, 0], [.07, .035, .19], [.14, .155, .55], [.2, .33, .84],
    [.26, .54, 1], [.33, .735, .94], [.4, .875, .8], [.46, .97, .63],
    [.52, 1.026, .45], [.59, 1.055, .27], [.65, 1.045, .17],
    [.74, 1.023, .07], [.85, 1.006, .02], [1, 1, 0],
  ];

  // Move the glass between the selected rows without transforming their
  // contents. The target changes size while the accordion opens, so retarget
  // its final bounds without restarting the animation clock.
  function moveSelection(view, previous, selected) {
    const rows = view.closest('#workflow, .tour')?.querySelectorAll('.workflow-step, .step');
    const next = rows?.[selected];
    if (!next?.offsetWidth || !rows[previous]) return;
    const group = next.parentElement;
    const prior = group.querySelector('.step-lens');
    const start = (prior || rows[previous]).getBoundingClientRect();
    const top = start.top - group.getBoundingClientRect().top;
    const opacity = prior ? getComputedStyle(prior).opacity : .25;
    prior?.getAnimations().forEach(a => a.cancel());
    prior?.remove();

    const lens = document.createElement('span');
    lens.className = 'step-lens';
    lens.setAttribute('aria-hidden', 'true');
    group.prepend(lens);
    const scale = String(start.width / group.offsetWidth) + ' 1';
    const frames = () => [
      { offset: 0, translate: '0 ' + top + 'px', height: start.height + 'px', opacity,
        scale, easing: 'cubic-bezier(.32,.01,.16,1.06)' },
      { offset: .36, scale: '.975 1.34', borderRadius: '29px', opacity: 1, easing: 'ease-in-out' },
      { offset: .72, scale: '1.01 .95', opacity: .48, easing: 'ease-in-out' },
      { offset: 1, translate: '0 ' + next.offsetTop + 'px', height: next.offsetHeight + 'px', scale: '1', opacity: 0 },
    ];
    // Keep the invisible layer's frost rule in place through the 110ms
    // resize debounce in optics.js, after the accordion finishes expanding.
    const glide = lens.animate(frames(), {
      id: 'saung-step-lens', duration: 480, endDelay: 120, fill: 'forwards',
    });
    const bounds = new ResizeObserver(() => glide.effect.setKeyframes(frames()));
    rows.forEach(row => bounds.observe(row));
    glide.onfinish = glide.oncancel = () => { bounds.disconnect(); lens.remove(); };
  }

  function slide(view, previous) {
    const images = view.querySelectorAll(':scope > img');
    const next = images[Number(view.dataset.slide)];
    const direction = Number(view.dataset.direction);
    if (!next || !direction || !images[previous] || next === images[previous]) return;
    moveSelection(view, previous, Number(view.dataset.slide));

    // On interruption, hand off the visible frames at their exact positions.
    // Only a new image needs to start just beyond the viewport.
    const visible = new Map();
    const running = view.getAnimations({ subtree: true }).filter(a => a.id === id);
    if (!running.length) visible.set(images[previous], { y: 0, xScale: 1, yScale: 1 });
    for (const animation of running) {
      const image = animation.effect.target;
      const style = getComputedStyle(image);
      const matrix = new DOMMatrixReadOnly(style.transform === 'none' ? undefined : style.transform);
      const y = matrix.m42 / parseFloat(style.height);
      if (Math.abs(y) < spacing) visible.set(image, { y, xScale: matrix.m11, yScale: matrix.m22 });
    }
    running.forEach(a => a.cancel());
    if (!visible.has(next)) {
      const edge = Math.max(0, ...Array.from(visible.values(), s => direction * s.y));
      visible.set(next, { y: direction * (edge + spacing), xScale: 1, yScale: 1 });
    }

    const distance = visible.get(next).y;
    const amount = Math.min(1, Math.abs(distance) / spacing);
    for (const [image, start] of visible) {
      const frames = motion.map(([offset, travel, compression]) => {
        const y = (start.y - distance * travel) * 100;
        const xScale = 1 + (start.xScale - 1) * (1 - travel) - .1 * compression * amount;
        const yScale = 1 + (start.yScale - 1) * (1 - travel) + .06 * compression * amount;
        return { offset, opacity: 1, borderRadius: 'inherit',
          transform: 'translateY(' + y + '%) scale(' + xScale + ',' + yScale + ')' };
      });
      image.animate(frames, { id, duration: 260 + 300 * amount });
    }
  }

  if (!Element.prototype.animate || !Element.prototype.getAnimations || !window.DOMMatrixReadOnly) return;
  new MutationObserver(changes => {
    if (reduced.matches) return;
    for (const change of changes) {
      if (change.oldValue !== null && change.target.isConnected) slide(change.target, Number(change.oldValue));
    }
  }).observe(document.body, { subtree: true, attributeFilter: ['data-slide'], attributeOldValue: true });
  reduced.addEventListener('change', () => {
    if (reduced.matches) document.getAnimations().filter(a => a.id === id || a.id === 'saung-step-lens').forEach(a => a.cancel());
  });
})();
