// Momentum is retained through reversals. One frame loop runs only while a
// control, the navigation lens or the loupe is in motion.
(() => {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const simple = matchMedia('(prefers-reduced-transparency: reduce), (prefers-contrast: more), (forced-colors: active)');
  const clamp = (x, min, max) => Math.max(min, Math.min(max, x));
  const moving = new Set();
  let last = 0, pending = false;
  function frame(time) {
    // The analytic springs can advance through a missed frame in one step.
    // Only cap long pauses (e.g. a background tab), after motion has settled.
    const dt = clamp((time - last) / 1000, 0, 1);
    last = time;
    for (const render of moving) if (!render(dt)) moving.delete(render);
    pending = moving.size > 0;
    if (pending) requestAnimationFrame(frame);
  }
  function wake(render) {
    if (!pending) {
      pending = true;
      last = performance.now();
      requestAnimationFrame(frame);
    }
    moving.add(render);
  }
  // Closed-form damped oscillator, independent of the display refresh rate.
  function spring(value, rate = 24, frequency = 17) {
    return {
      value, target: value, velocity: 0,
      snap() { this.value = this.target; this.velocity = 0; },
      step(dt) {
        if (reduced.matches) this.snap();
        const offset = this.value - this.target;
        const impulse = (this.velocity + rate * offset) / frequency;
        const decay = Math.exp(-rate * dt);
        const s = Math.sin(frequency * dt), c = Math.cos(frequency * dt);
        const next = decay * (offset * c + impulse * s);
        this.value = this.target + next;
        this.velocity = frequency * decay * (impulse * c - offset * s) - rate * next;
        if (Math.abs(next) < .001 && Math.abs(this.velocity) < .02) this.snap();
      },
      get moving() { return this.value !== this.target || this.velocity !== 0; },
    };
  }

  // Change optical thickness with the same spring driving the shape. The
  // maps stay fixed, and only the small moving surface needs repainting.
  function bend(el, ratio) {
    if (!el.dataset.refraction) return;
    const map = document.getElementById(el.dataset.refraction)?.querySelector('feDisplacementMap');
    if (!map) return;
    const depth = Number(map.dataset.depth);
    const value = Math.abs(ratio - 1) < .001 ? depth : Math.round(depth * ratio * 10) / 10;
    if (Math.abs(map.scale.baseVal - value) > .001) map.scale.baseVal = value;
  }

  // The leading rim accelerates first. The trailing rim catches up after release.
  function navigation(rail) {
    const lens = rail.querySelector('.glass-lens');
    const links = Array.from(rail.querySelectorAll('a'));
    const header = rail.closest('.site-nav');
    const centre = spring(0, 14, 10), trail = spring(0, 11, 9);
    const width = spring(100, 19, 11), lift = spring(0, 22, 16);
    let hovered, focused, drag, suppressClick, shown = false;
    let boxes;
    // Capstone's horizontal selection stretches around its moving centre.
    // Retarget from the current shape when crossing several links quickly.
    const beats = [[.30, 1.35, .89], [.66, .95, 1.04], [.86, 1.025, .97], [1, 1, 1]];
    let pulse, xScale = 1, yScale = 1;
    function render(dt) {
      if (!rail.isConnected) return false;
      // A drag follows the finger directly. During a change of section the
      // lens keeps its existing velocity, even if the user reverses direction.
      if (drag?.moved) centre.snap();
      else centre.step(dt);
      trail.step(dt); width.step(dt); lift.step(dt);
      const velocity = Math.tanh(centre.velocity / 1650);
      if (pulse) {
        pulse.time = reduced.matches ? 1 : Math.min(1, pulse.time + dt / .54);
        const index = beats.findIndex(([time]) => pulse.time <= time);
        const [start, x0, y0] = beats[index - 1] || pulse.from;
        const [end, x1, y1] = beats[index];
        const mix = .5 - .5 * Math.cos(Math.PI * (pulse.time - start) / (end - start));
        xScale = x0 + (x1 - x0) * mix;
        yScale = y0 + (y1 - y0) * mix;
        if (pulse.time === 1) pulse = null;
      }
      // The two rims retain different amounts of momentum. Keep the leading
      // edge under the finger while the slower one stretches and recoils.
      const tail = Math.tanh((centre.value - trail.value) / width.value);
      const stretch = Math.abs(tail);
      const length = width.value * (xScale + .33 * stretch * lift.value + .05 * lift.value);
      const x = centre.value - length / 2 - .13 * tail * width.value;
      lens.style.transform = 'translate3d(' + x + 'px,0,0) scale(' + length / 100 + ',' +
        (yScale - stretch * lift.value * .075 + lift.value * .085) + ')';
      lens.style.setProperty('--shine-x', (46 + velocity * 21 + tail * 12) + '%');
      bend(lens, 1 + .18 * lift.value - .38 * stretch - .6 * (xScale - 1));
      return pulse || centre.moving || trail.moving || width.moving || lift.moving;
    }
    function track(snap = false) {
      if (!boxes) return;
      const current = rail.querySelector('a[aria-current]');
      const target = drag?.link || focused || hovered || current;
      const active = Boolean(target && boxes.get(target)?.width && lens.offsetWidth);
      lens.style.opacity = active ? '1' : '0';
      if (!active) { shown = false; moving.delete(render); return; }
      const destination = drag?.x ?? boxes.get(target).centre;
      const crossing = !drag?.moved && Math.abs(destination - centre.target) > 4;
      width.target = boxes.get(target).width;
      centre.target = trail.target = destination;
      lift.target = drag && !reduced.matches ? 1 : 0;
      if (snap || !shown || reduced.matches) {
        pulse = null;
        xScale = yScale = 1;
        centre.snap(); trail.snap(); width.snap(); lift.snap(); render(0);
      } else {
        if (crossing) pulse = { time: 0, from: [0, xScale, yScale] };
        wake(render);
      }
      shown = true;
    }
    function measure() {
      boxes = new Map(links.map(link => {
        const width = link.offsetWidth;
        return [link, { width, centre: link.offsetLeft + width / 2 }];
      }));
      track(true);
    }
    const resize = new ResizeObserver(measure);
    resize.observe(rail);
    links.forEach(link => resize.observe(link));
    const selected = new MutationObserver(() => track());
    selected.observe(rail, { attributes: true, attributeFilter: ['aria-current'], subtree: true });
    const events = new AbortController();
    if (header) {
      const scroll = () => header.toggleAttribute('data-scrolled', window.scrollY > 32);
      window.addEventListener('scroll', scroll, { signal: events.signal, passive: true });
      scroll();
    }
    const on = (name, fn, options = {}) => rail.addEventListener(name, fn, { ...options, signal: events.signal });
    on('focusin', event => {
      if (!event.target.matches('a:focus-visible')) return;
      hovered = null;
      focused = event.target;
      track();
    });
    on('focusout', () => { focused = null; track(); });
    on('pointerover', event => {
      if (drag || event.pointerType === 'touch') return;
      const link = event.target.closest('a');
      if (!link) return;
      focused = null;
      hovered = link;
      track();
    });
    on('pointerleave', () => { hovered = null; if (!drag) track(); });
    on('dragstart', event => { if (lens.offsetWidth) event.preventDefault(); });
    on('pointerdown', event => {
      suppressClick = false;
      const link = event.target.closest('a');
      if (!boxes || !link || !lens.offsetWidth || !event.isPrimary || event.button !== 0 ||
          event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      drag = { id: event.pointerId, start: event.clientX, link, moved: false };
      focused = null;
      track();
    });
    on('pointermove', event => {
      if (event.pointerId !== drag?.id) return;
      if (!drag.moved && Math.abs(event.clientX - drag.start) < 5) return;
      if (!drag.moved) rail.setPointerCapture(event.pointerId);
      drag.moved = true;
      const bounds = rail.getBoundingClientRect();
      const x = (event.clientX - bounds.left) * rail.offsetWidth / bounds.width;
      drag.link = links.find(link => x < boxes.get(link).centre + boxes.get(link).width / 2) || links[links.length - 1];
      const half = boxes.get(drag.link).width / 2;
      drag.x = clamp(x, half, rail.offsetWidth - half);
      track();
    });
    function release(event) {
      if (event.pointerId !== drag?.id) return;
      const { link, moved } = drag;
      drag = null;
      if (moved) {
        suppressClick = true;
        const r = rail.getBoundingClientRect();
        const commit = event.type === 'pointerup' && event.clientY >= r.top - 24 && event.clientY <= r.bottom + 24 &&
          event.clientX >= r.left - 12 && event.clientX <= r.right + 12;
        hovered = commit && event.pointerType !== 'touch' ? link : null;
        if (commit) link.click();
      }
      track();
    }
    on('pointercancel', release);
    on('lostpointercapture', release);
    // A tap stays a normal link. A scrub activates the release target only.
    on('click', event => {
      if (suppressClick && event.detail) { event.preventDefault(); suppressClick = false; }
    }, { capture: true });
    window.addEventListener('pointerup', release, { signal: events.signal });
    // ResizeObserver makes the first measurement after layout, before paint.
    return () => { resize.disconnect(); selected.disconnect(); events.abort(); moving.delete(render); };
  }

  // Avoid perspective transforms on text. Keep the label at native resolution
  // when resting or hovering, with a small compression only under pressure.
  const controls = new WeakMap();
  function control(el) {
    if (controls.has(el)) return controls.get(el);
    const x = spring(0, 21, 11), y = spring(0, 21, 11);
    const press = spring(0, 28, 24), lift = spring(0, 20, 11);
    function render(dt) {
      if (!el.isConnected) return false;
      x.step(dt); y.step(dt); lift.step(dt); press.step(dt);
      const contact = press.value;
      bend(el, 1 + .13 * lift.value - .53 * contact);
      const depth = contact - lift.value;
      el.style.setProperty('--push', 'translateY(' + depth + 'px) scale(' +
        (1 - .036 * contact) + ',' + (1 - .065 * contact) + ')');
      el.style.setProperty('--shine-x', (50 + 42 * x.value) + '%');
      el.style.setProperty('--shine-y', (35 + 36 * y.value) + '%');
      const busy = x.moving || y.moving || press.moving || lift.moving;
      if (!busy && !lift.value && !contact) {
        for (const prop of ['--push', '--shine-x', '--shine-y']) el.style.removeProperty(prop);
      }
      return busy;
    }
    const update = (event, pressed) => {
      const active = event && !reduced.matches;
      if (active) {
        const r = el.getBoundingClientRect();
        x.target = clamp((event.clientX - r.left) / r.width * 2 - 1, -1, 1);
        y.target = clamp((event.clientY - r.top) / r.height * 2 - 1, -1, 1);
      } else x.target = y.target = 0;
      lift.target = active ? 1 : 0;
      if (pressed && !press.target) press.velocity = 10;
      press.target = active && pressed ? 1 : 0;
      wake(render);
    };
    controls.set(el, update);
    return update;
  }
  // The reflection crosses the surface faster than the floating glass detail.
  // Keep the card, typography and hit targets fixed.
  const reflections = new WeakMap();
  function reflect(el, event) {
    if (!reflections.has(el)) {
      const floating = el.querySelector(':scope > .glass-signal');
      const x = spring(50, 32, 12), y = spring(50, 32, 12);
      const render = dt => {
        if (!el.isConnected) return false;
        x.step(dt); y.step(dt);
        el.style.setProperty('--light-x', x.value.toFixed(2) + '%');
        el.style.setProperty('--light-y', y.value.toFixed(2) + '%');
        if (floating) {
          el.style.setProperty('--float-x', ((x.value - 50) * .15).toFixed(2) + 'px');
          el.style.setProperty('--float-y', ((y.value - 50) * .11).toFixed(2) + 'px');
        }
        return x.moving || y.moving;
      };
      reflections.set(el, e => {
        if (!e) {
          el.removeAttribute('data-lit');
          moving.delete(render);
          if (floating) {
            for (const prop of ['--float-x', '--float-y', '--light-x', '--light-y']) el.style.removeProperty(prop);
          }
          return;
        }
        const r = el.getBoundingClientRect();
        if (!r.width || !r.height) return;
        x.target = clamp(100 * (e.clientX - r.left) / r.width, 0, 100);
        y.target = clamp(100 * (e.clientY - r.top) / r.height, 0, 100);
        if (!el.hasAttribute('data-lit')) {
          x.snap(); y.snap();
          el.setAttribute('data-lit', '');
        }
        wake(render);
      });
    }
    reflections.get(el)(event);
  }
  // Clip the expanding ring inside the control, without clipping its focus
  // indicator or changing how native buttons, links and file pickers behave.
  const rippleTargets = 'button:enabled, [data-optic="control"]:not(.grip, :disabled), [data-liquid-nav] a, .site-menu-link, .text-action';
  function ripple(event) {
    if (reduced.matches || simple.matches || !(event.target instanceof Element)) return;
    const button = event.target.closest(rippleTargets);
    if (!button || button.matches('[aria-disabled="true"], .timeline-point, .screen')) return;
    const surface = button.closest('.step, .workflow-step') || button;
    const box = surface.getBoundingClientRect();
    if (!box.width || !box.height) return;
    const w = surface.clientWidth, h = surface.clientHeight;
    const x = event.type === 'click' ? w / 2 : (event.clientX - box.left) * w / box.width;
    const y = event.type === 'click' ? h / 2 : (event.clientY - box.top) * h / box.height;
    const size = 2 * Math.hypot(Math.max(x, w - x), Math.max(y, h - y));
    const drop = document.createElement('i');
    drop.className = 'glass-ripple';
    drop.setAttribute('aria-hidden', 'true');
    drop.style.setProperty('--drop-x', x + 'px');
    drop.style.setProperty('--drop-y', y + 'px');
    drop.style.setProperty('--drop-size', size + 'px');
    const remove = () => drop.remove();
    drop.addEventListener('animationend', remove, { once: true });
    drop.addEventListener('animationcancel', remove, { once: true });
    surface.append(drop);
  }
  document.addEventListener('pointerdown', event => {
    if (event.button === 0 && event.isPrimary) ripple(event);
  }, { passive: true });
  document.addEventListener('click', event => {
    if (event.detail === 0) ripple(event);
  });
  let current, lit;
  function reset() {
    if (current) control(current)(null, false);
    if (lit) reflect(lit, null);
    lit = null;
    current = null;
  }
  function follow(event) {
    if (reduced.matches || !event.isPrimary || !(event.target instanceof Element)) return;
    const next = event.target.closest('[data-optic="control"]:not(:disabled)');
    if (current && current !== next) control(current)(null, false);
    current = next;
    if (current) control(current)(event, event.buttons === 1);
    const surface = simple.matches ? null :
      event.target.closest('[data-optic="bar"], [data-optic="panel"]:not(.analyzer-icon)');
    if (lit && surface !== lit) reflect(lit, null);
    lit = surface;
    if (lit) reflect(lit, event);
  }
  document.addEventListener('pointermove', follow, { passive: true });
  document.addEventListener('pointerdown', follow, { passive: true });
  document.addEventListener('pointerup', e => e.pointerType === 'touch' ? reset() : follow(e));
  document.addEventListener('pointercancel', reset);
  document.addEventListener('pointerleave', reset);
  document.addEventListener('pointerout', e => {
    if (current && !current.contains(e.relatedTarget)) {
      control(current)(null, false);
      current = null;
    }
    if (lit && !lit.contains(e.relatedTarget)) {
      reflect(lit, null);
      lit = null;
    }
  });
  window.addEventListener('blur', reset);
  function resetEffects() {
    reset();
    document.querySelectorAll('.glass-ripple').forEach(drop => drop.remove());
  }
  reduced.addEventListener('change', resetEffects);
  simple.addEventListener('change', resetEffects);

  // A second view of the same photograph and string paths sits inside the
  // lens. Only the crop moves. The source image and its anchors never shift.
  function loupe(stage) {
    const photo = stage.querySelector('img');
    const lens = document.createElement('div');
    lens.className = 'liquid-loupe';
    lens.setAttribute('aria-hidden', 'true');
    const crop = document.createElement('div');
    crop.style.backgroundImage = 'url("' + photo.src + '")';
    if (stage.dataset.loupe === 'showcase') {
      crop.innerHTML = '<svg viewBox="0 0 1672 941" width="100%" height="100%"><use href="#courses" stroke="#704321" stroke-width="1.95"/><use href="#courses" stroke="url(#thread)" stroke-width="1.38"/></svg>';
    }
    lens.append(crop);
    stage.append(lens);
    const x = spring(0, 42, 20), y = spring(0, 42, 20), size = spring(0, 20, 12);
    let radius, intent, touchOffset = 0;
    function render(dt) {
      if (!stage.isConnected) return false;
      x.step(dt); y.step(dt); size.step(dt);
      const reveal = clamp(size.value, 0, 1);
      const pressure = Math.max(0, size.value - 1);
      const scale = .76 + .24 * reveal + pressure;
      const zoom = 1 + .6 * reveal + pressure * 1.6;
      bend(lens, 1 + 2.5 * pressure - .25 * (1 - reveal));
      lens.style.opacity = reveal * reveal * (3 - 2 * reveal);
      lens.style.transform = 'translate3d(' + (x.value - radius) + 'px,' + (y.value - radius - touchOffset) +
        'px,0) scale(' + scale + ')';
      crop.style.transform = 'translate3d(' + (radius - x.value * zoom) + 'px,' + (radius - y.value * zoom) + 'px,0) scale(' + zoom + ')';
      return size.moving || x.moving || y.moving;
    }
    function hide() {
      clearTimeout(intent);
      intent = null;
      if (!size.target) return;
      size.target = 0;
      wake(render);
    }
    function inspect(event) {
      if (!event.isPrimary || reduced.matches || simple.matches || event.target.closest('button, .point')) return hide();
      const bounds = stage.getBoundingClientRect();
      const px = event.clientX - bounds.left, py = event.clientY - bounds.top;
      const u = px / bounds.width, v = py / bounds.height;
      const overHarp = stage.dataset.loupe === 'showcase'
        ? u > .45 && u < .966 && v < .86 && ((u > .74 && v > .15 && v < .32) || v > Math.min(.65, 1.34 - u * 1.1))
        : u > .53 && u < .9 && v < .86 && ((u > .71 && v > .18 && v < .34) || v > Math.min(.59, 1.03 - u * .72));
      if (!overHarp) return hide();
      x.target = px; y.target = py;
      if (!size.target && !intent) {
        radius = lens.offsetWidth / 2;
        touchOffset = event.pointerType === 'touch' ? radius * 1.3 : 0;
        crop.style.width = bounds.width + 'px';
        crop.style.height = bounds.height + 'px';
      }
      // Ignore quick crossings of the instrument. A press always responds
      // immediately, and only intentional inspection introduces a lens.
      if (!size.target && !event.buttons && size.value < .05) {
        intent ??= setTimeout(() => show(1), 145);
      } else show(event.buttons ? 1.11 : 1);
    }
    function show(magnification) {
      clearTimeout(intent);
      intent = null;
      if (!size.target && size.value < .05) { x.snap(); y.snap(); }
      size.target = magnification;
      wake(render);
    }
    const events = new AbortController();
    const options = { signal: events.signal, passive: true };
    stage.addEventListener('pointermove', inspect, options);
    stage.addEventListener('pointerdown', inspect, options);
    stage.addEventListener('pointerup', e => e.pointerType === 'touch' ? hide() : inspect(e), options);
    for (const name of ['pointerleave', 'pointercancel']) stage.addEventListener(name, hide, options);
    for (const name of ['scroll', 'resize', 'blur']) window.addEventListener(name, hide, options);
    reduced.addEventListener('change', hide, options);
    simple.addEventListener('change', hide, options);
    return () => { clearTimeout(intent); events.abort(); moving.delete(render); lens.remove(); };
  }

  // Scroll reveals wait until a panel comes into view. Workspace entrances
  // also play above the fold. Both run just once, even on scroll reversal.
  const entrances = new IntersectionObserver(entries => {
    for (const { target, isIntersecting } of entries) {
      if (!target.isConnected) continue;
      if (!isIntersecting) {
        target.toggleAttribute('data-awaiting-reveal', true);
        continue;
      }
      entrances.unobserve(target);
      const waiting = target.hasAttribute('data-awaiting-reveal');
      target.removeAttribute('data-awaiting-reveal');
      if (!waiting || reduced.matches || target.matches(':focus-within')) continue;
      target.animate([
        { opacity: 0, transform: 'translateY(28px) scale(.95)', easing: 'cubic-bezier(.2,.78,.28,1)' },
        { offset: .7, opacity: 1, transform: 'translateY(0) scale(1.005)', easing: 'ease-in-out' },
        { opacity: 1, transform: 'none' },
      ], { id: 'saung-pop', duration: 520 });
    }
  }, { rootMargin: '0px 0px -44px' });
  function reveal(node) {
    if (reduced.matches || !node.animate) return;
    if (node.dataset.reveal === 'entry') node.setAttribute('data-awaiting-reveal', '');
    entrances.observe(node);
    return () => {
      entrances.unobserve(node);
      node.removeAttribute('data-awaiting-reveal');
    };
  }
  reduced.addEventListener('change', () => {
    if (reduced.matches) document.getAnimations().filter(a => a.id === 'saung-pop').forEach(a => a.cancel());
  });

  const mounted = new WeakMap();
  const selector = '[data-liquid-nav], [data-loupe], [data-reveal]';
  function visit(node, mount) {
    if (node.nodeType !== 1) return;
    if (node.matches(selector)) {
      if (mount && !mounted.has(node)) {
        const init = node.hasAttribute('data-reveal') ? reveal : node.hasAttribute('data-loupe') ? loupe : navigation;
        mounted.set(node, init(node));
      }
      if (!mount && !node.isConnected) { mounted.get(node)?.(); mounted.delete(node); }
    }
    node.querySelectorAll(selector).forEach(child => visit(child, mount));
  }
  visit(document.body, true);
  new MutationObserver(records => {
    for (const record of records) {
      for (const el of record.removedNodes) visit(el, false);
      for (const el of record.addedNodes) visit(el, true);
    }
  }).observe(document.body, { childList: true, subtree: true });
})();
