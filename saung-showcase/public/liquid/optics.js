// The two sites share this classic script so the exhibition also opens from file://.
(() => {
  const controls = '.primary, .secondary, .listen, .menu, .point button, .screen-controls button, .close, button.zoom, ' +
    '.grip, .button-primary, .button-glass, .saung-play, .saung-expand, .step-arrow, .site-nav button';
  const bars = '.bar, .site-nav, .saung-player';
  const panels = '.glass, .glass-strong, .video-drop, .point p, .step, .workflow-step, .site-menu';
  const surfaces = [controls, bars, panels, '.liquid-loupe, .glass-lens'].join(', ');
  const opaque = matchMedia('(prefers-reduced-transparency: reduce), (prefers-contrast: more), (forced-colors: active)');
  const svgNS = 'http://www.w3.org/2000/svg';
  const supportsURL = CSS.supports('backdrop-filter', 'url("#refraction")');
  const defs = document.createElementNS(svgNS, 'svg');
  defs.setAttribute('aria-hidden', 'true');
  defs.setAttribute('width', '0');
  defs.setAttribute('height', '0');
  defs.style.position = 'absolute';
  document.body.append(defs);

  const materials = new Map();
  const assigned = new WeakMap();
  let serial = 0;
  function add(parent, tag, attributes) {
    const child = document.createElementNS(svgNS, tag);
    for (const [name, value] of Object.entries(attributes)) child.setAttribute(name, value);
    parent.append(child);
    return child;
  }

  // A gently magnifying centre rolls into a short, curved edge. R and G
  // encode displacement. B controls diffusion over the centre of the lens.
  function createMaterial(width, height, radius, band, frost, strength) {
    if (!supportsURL) return { count: 0 };
    const canvas = document.createElement('canvas');
    // Limit work for large cards. The filter scales the map back to CSS pixels.
    const resolution = Math.min(1.25, Math.sqrt(96000 / (width * height)));
    const w = canvas.width = Math.max(1, Math.round(width * resolution));
    const h = canvas.height = Math.max(1, Math.round(height * resolution));
    // Keep the readback off the GPU during the page entrance.
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    const bitmap = ctx.createImageData(w, h);
    const data = bitmap.data;
    const eta = 1 / 1.48;
    const columns = Float32Array.from({ length: w }, (_, x) => ((x + .5) / w - .5) * width);
    const normals = columns.map(dx => Math.sign(dx) * Math.max(0, Math.abs(dx) - width / 2 + radius));
    const magnify = Math.min(.075, 19 / Math.max(width, height)) * 255 / strength;
    for (let y = 0, i = 0; y < h; y++) {
      const dy = ((y + .5) / h - .5) * height;
      const ny = Math.sign(dy) * Math.max(0, Math.abs(dy) - height / 2 + radius);
      for (let x = 0; x < w; x++, i += 4) {
        const nx = normals[x];
        const length = Math.sqrt(nx * nx + ny * ny);
        const depth = radius - length;
        data[i] = 128 - columns[x] * magnify;
        data[i + 1] = 128 - dy * magnify;
        data[i + 2] = 255;
        data[i + 3] = 255;
        if (depth >= band || length === 0) continue;
        const u = nx / length, v = ny / length;
        const z = Math.max(0, depth / band);
        // Snell's law on a rounded, quarter-circle section of glass.
        const sin = 1 - z;
        const cos = Math.sqrt(1 - sin * sin);
        const transmitted = Math.sqrt(1 - eta * eta * sin * sin);
        const tangent = sin * (transmitted - eta * cos) / (transmitted * cos + eta * sin * sin);
        const shift = Math.min(1, tangent * (.82 + .46 * cos)) * 99;
        data[i] -= u * shift;
        data[i + 1] -= v * shift;
        data[i + 2] = 255 * z * z * (3 - 2 * z);
      }
    }
    ctx.putImageData(bitmap, 0, 0);
    const filter = add(document.createDocumentFragment(), 'filter', {
      x: 0, y: 0, width: '100%', height: '100%', 'color-interpolation-filters': 'sRGB',
    });
    add(filter, 'feImage', {
      // Percentages resolve against the zero-sized definitions SVG in Blink.
      href: canvas.toDataURL(), x: 0, y: 0, width, height,
      preserveAspectRatio: 'none', result: 'map',
    });
    add(filter, 'feDisplacementMap', {
      in: 'SourceGraphic', in2: 'map', scale: strength, 'data-depth': strength,
      xChannelSelector: 'R', yChannelSelector: 'G', result: 'edge',
    });
    if (frost) {
      add(filter, 'feGaussianBlur', { in: 'edge', stdDeviation: frost, edgeMode: 'duplicate', result: 'frost' });
      add(filter, 'feColorMatrix', { in: 'map', values: '0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 1 0 0', result: 'core' });
      add(filter, 'feComposite', { in: 'frost', in2: 'core', operator: 'in', result: 'centre' });
      add(filter, 'feComposite', { in: 'centre', in2: 'edge', operator: 'over' });
    }
    return { filter, count: 0 };
  }

  function release(node) {
    const instance = assigned.get(node);
    if (!instance) return;
    const { key, filter } = instance;
    filter?.remove();
    const entry = materials.get(key);
    if (--entry.count === 0) materials.delete(key);
    node.style.removeProperty('--refraction');
    delete node.dataset.lens;
    delete node.dataset.refraction;
    assigned.delete(node);
  }

  function fit(node) {
    const width = node.offsetWidth;
    const height = node.offsetHeight;
    if (opaque.matches || !width || !height || width * height > 1600000) {
      release(node);
      return;
    }
    const corner = getComputedStyle(node).borderTopLeftRadius;
    const radius = Math.min(width / 2, height / 2, corner.endsWith('%') ? height / 2 : parseFloat(corner));
    const kind = node.dataset.optic;
    const band = Math.min(radius, height * .23, kind === 'panel' ? 16 : 13);
    const frost = { bar: 6.5, panel: 9, control: 0, loupe: 0, lens: 0 }[kind];
    const strength = Math.min(band * (kind === 'loupe' ? 1.65 : 2.6), height * .68);
    const key = [kind, width, height, radius].join('-');
    if (assigned.get(node)?.key === key) return;
    release(node);
    if (band < 2) return;
    if (!materials.has(key)) materials.set(key, createMaterial(width, height, radius, band, frost, strength));
    const entry = materials.get(key);
    entry.count++;
    // Identical controls share textures, but pressing one must not change the
    // refraction of its neighbours. Each gets its own displacement parameter.
    const filter = entry.filter?.cloneNode(true);
    assigned.set(node, { key, filter });
    node.dataset.lens = '';
    if (filter) {
      filter.id = 'saung-lens-' + ++serial;
      defs.append(filter);
      node.dataset.refraction = filter.id;
      node.style.setProperty('--refraction', 'url("#' + filter.id + '")');
    }
  }

  // Only build textures near the viewport. Spread the work across short
  // tasks so a page with many cards doesn't hold up the hero entrance.
  const queue = new Set();
  let scheduled = false;
  function prepare() {
    const start = performance.now();
    for (const node of queue) {
      queue.delete(node);
      if (node.isConnected) fit(node);
      if (performance.now() - start > 5) break;
    }
    scheduled = queue.size > 0;
    if (scheduled) setTimeout(prepare, 0);
  }
  function enqueue(node) {
    queue.add(node);
    if (!scheduled) {
      scheduled = true;
      setTimeout(prepare, 0);
    }
  }
  const pending = new WeakMap();
  const sizes = new ResizeObserver(entries => {
    for (const { target } of entries) {
      if (!target.isConnected) continue;
      clearTimeout(pending.get(target));
      if (!assigned.has(target)) enqueue(target);
      else pending.set(target, setTimeout(() => enqueue(target), 110));
    }
  });
  const nearby = new IntersectionObserver(entries => {
    for (const { target, isIntersecting } of entries) {
      if (!isIntersecting || !target.isConnected) continue;
      nearby.unobserve(target);
      sizes.observe(target);
    }
  }, { rootMargin: '240px' });
  function register(node) {
    if (node.hasAttribute('data-optic')) return;
    const type = node.matches(controls) ? 'control' : node.matches(bars) ? 'bar' :
      node.matches('.liquid-loupe') ? 'loupe' : node.matches('.glass-lens') ? 'lens' : 'panel';
    node.dataset.optic = type;
    if (type === 'bar' || type === 'lens' || type === 'loupe') sizes.observe(node);
    else nearby.observe(node);
  }
  function disconnect(node) {
    clearTimeout(pending.get(node));
    queue.delete(node);
    nearby.unobserve(node);
    sizes.unobserve(node);
    release(node);
  }
  function unregister(node) {
    if (node.isConnected) return;
    disconnect(node);
    delete node.dataset.optic;
  }
  function visit(tree, fn) {
    if (tree.nodeType !== 1) return;
    if (tree.matches(surfaces)) fn(tree);
    tree.querySelectorAll(surfaces).forEach(fn);
  }
  visit(document.body, register);
  new MutationObserver(records => {
    for (const record of records) {
      for (const el of record.removedNodes) visit(el, unregister);
      for (const el of record.addedNodes) visit(el, register);
    }
  }).observe(document.body, { childList: true, subtree: true });
  opaque.addEventListener('change', () => {
    document.querySelectorAll('[data-optic]').forEach(node => {
      disconnect(node);
      if (!opaque.matches) nearby.observe(node);
    });
  });
})();
