// Add the partner's information when available. An empty URL keeps the destination inactive.
const partner = {
  website: '',
  faculty: '',
  project: '',
  description: '',
};

const $ = selector => document.querySelector(selector);
const all = selector => Array.from(document.querySelectorAll(selector));
const mainWebsite = $('#main-website');
const viewer = $('#viewer');
const demo = $('#demo');
const audio = $('#sample');
const listen = $('#listen');
const masthead = $('.masthead');
const menu = $('.menu');
const navigation = $('#navigation');
const desktop = matchMedia('(min-width: 1001px)');
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
const links = all('nav a');
const sections = links.map(link => $(link.hash));

for (const link of all('[data-main]')) link.href = mainWebsite.href;

function websiteUrl(value) {
  try {
    const url = new URL(value);
    return ['https:', 'http:'].includes(url.protocol) ? url.href : '';
  } catch {
    return '';
  }
}

if (partner.faculty) $('#partner-faculty').textContent = partner.faculty;
if (partner.project) $('#partner-title').textContent = partner.project;
if (partner.description) $('#partner-summary').textContent = partner.description;
const partnerUrl = websiteUrl(partner.website);
if (partnerUrl) {
  const link = mainWebsite.cloneNode(true);
  link.removeAttribute('id');
  link.href = partnerUrl;
  $('#partner-destination').replaceWith(link);
  if (!partner.description) {
    $('#partner-summary').textContent = 'Explore the partner faculty’s work on the Myanmar harp.';
  }
}

function setMenu(open) {
  menu.setAttribute('aria-expanded', String(open));
  navigation.inert = !desktop.matches && !open;
  masthead.classList.toggle('open', open);
}

setMenu(false);
menu.addEventListener('click', () => {
  const open = !masthead.classList.contains('open');
  setMenu(open);
  if (open) links[0].focus({ preventScroll: true });
});
masthead.addEventListener('focusout', event => {
  if (!masthead.contains(event.relatedTarget)) setMenu(false);
});
desktop.addEventListener('change', () => setMenu(false));

// A single glass lens follows the pointer, keyboard focus or current section.
// Integrate the damped spring analytically so a reversal keeps the current
// position and velocity, independent of the display's refresh rate.
function spring(value) {
  return {
    value, target: value, velocity: 0,
    advance(dt) {
      const rate = 24;
      const decay = Math.exp(-rate * dt);
      const offset = this.value - this.target;
      const impulse = (this.velocity + rate * offset) * dt;
      this.value = this.target + (offset + impulse) * decay;
      this.velocity = (this.velocity - rate * impulse) * decay;
      if (Math.abs(this.value - this.target) < .08 && Math.abs(this.velocity) < 2) {
        this.value = this.target;
        this.velocity = 0;
      }
    },
    get moving() { return this.velocity !== 0 || this.target !== this.value; },
  };
}

const lens = $('.lens');
const center = spring(0);
const width = spring(100);
let lensFrame = 0;
let lastFrame = 0;
let currentSection = 0;
let hovered, focused;

function drawLens() {
  // Let the leading edge pull ahead, then regain the circular ends at rest.
  const stretch = Math.min(.34, Math.abs(center.velocity) * .00013);
  const length = width.value * (1 + stretch);
  const x = center.value - length / 2;
  lens.style.transform = 'translate3d(' + x + 'px,0,0) scale(' + length / 100 + ',' + (1 - stretch * .29) + ')';
}
function moveLens(time) {
  const dt = Math.max(0, (time - lastFrame) / 1000);
  lastFrame = time;
  center.advance(dt);
  width.advance(dt);
  drawLens();
  lensFrame = center.moving || width.moving ? requestAnimationFrame(moveLens) : 0;
}
function positionLens(snap = false) {
  if (!desktop.matches) {
    cancelAnimationFrame(lensFrame);
    lensFrame = 0;
    hovered = focused = null;
    return;
  }
  const target = focused || hovered || links[currentSection];
  width.target = target.offsetWidth;
  center.target = target.offsetLeft + width.target / 2;
  if (snap || reduceMotion.matches) {
    cancelAnimationFrame(lensFrame);
    lensFrame = 0;
    center.value = center.target;
    width.value = width.target;
    center.velocity = width.velocity = 0;
    drawLens();
  } else if (!lensFrame && (center.moving || width.moving)) {
    lastFrame = performance.now();
    lensFrame = requestAnimationFrame(moveLens);
  }
}
for (const link of links) {
  link.addEventListener('pointerenter', event => {
    if (event.pointerType === 'touch') return;
    focused = null;
    hovered = link;
    positionLens();
  });
  link.addEventListener('focus', () => {
    if (link.matches(':focus-visible')) {
      focused = link;
      hovered = null;
      positionLens();
    }
  });
}
navigation.addEventListener('focusout', event => {
  if (!navigation.contains(event.relatedTarget)) {
    focused = null;
    positionLens();
  }
});
navigation.addEventListener('pointerleave', () => {
  hovered = null;
  positionLens();
});
new ResizeObserver(() => positionLens(true)).observe(navigation);
reduceMotion.addEventListener('change', () => positionLens(true));
desktop.addEventListener('change', () => positionLens(true));
positionLens(true);

let scrollFrame = 0;
function updateNav() {
  scrollFrame = 0;
  const atEnd = window.innerHeight + scrollY >= document.documentElement.scrollHeight - 2;
  const active = atEnd ? links.length - 1 :
    sections.reduce((last, section, index) => section.getBoundingClientRect().top <= innerHeight * .34 ? index : last, 0);
  masthead.classList.toggle('raised', scrollY > 32);
  if (active === currentSection) return;
  links[currentSection].removeAttribute('aria-current');
  links[active].setAttribute('aria-current', 'location');
  currentSection = active;
  positionLens();
}
window.addEventListener('scroll', () => {
  if (!scrollFrame) scrollFrame = requestAnimationFrame(updateNav);
}, { passive: true });
window.addEventListener('resize', updateNav);
window.addEventListener('pageshow', updateNav);
updateNav();

function togglePoint(button) {
  for (const point of all('.point button')) {
    const open = point === button && point.getAttribute('aria-expanded') !== 'true';
    point.setAttribute('aria-expanded', String(open));
    point.nextElementSibling.hidden = !open;
  }
}
document.addEventListener('click', event => {
  if (!event.target.closest('.menu')) setMenu(false);
  if (!event.target.closest('.point p')) togglePoint(event.target.closest('.point button'));
});
document.addEventListener('keydown', event => {
  if (event.key !== 'Escape' || viewer.open) return;
  togglePoint(null);
  if (masthead.classList.contains('open')) {
    setMenu(false);
    menu.focus();
  }
});

// The same native range input handles dragging, touch, Home, End and arrow keys.
const slider = $('#split');
const comparison = $('.compare');
function updateComparison() {
  const value = slider.valueAsNumber;
  comparison.style.setProperty('--split', value + '%');
  slider.setAttribute('aria-valuetext', value + '% original, ' + (100 - value) + '% analyzed');
  $('.before').setAttribute('aria-hidden', String(value < 27));
  $('.after').setAttribute('aria-hidden', String(value > 73));
}
slider.addEventListener('input', updateComparison);
updateComparison();

const steps = all('.step button');
const screens = all('.screen img');
const descriptions = all('.description');
let activeStep = 0;
function stepName() {
  return steps[activeStep].lastElementChild.textContent;
}
function showStep(index) {
  activeStep = (index + steps.length) % steps.length;
  steps.forEach((button, i) => {
    const current = i === activeStep;
    button.setAttribute('aria-expanded', String(current));
    button.setAttribute('aria-disabled', String(current));
    descriptions[i].setAttribute('aria-hidden', String(!current));
    screens[i].setAttribute('aria-hidden', String(!current));
  });
  $('#screen-label').textContent = '0' + (activeStep + 1) + ' / 0' + steps.length + '  ·  ' + stepName();
}
steps.forEach((button, i) => button.addEventListener('click', () => showStep(i)));
for (const button of all('[data-move]')) {
  button.addEventListener('click', () => showStep(activeStep + Number(button.dataset.move)));
}
showStep(0);

function updateSound() {
  const playing = !audio.paused && !audio.ended;
  listen.classList.toggle('playing', playing);
  listen.setAttribute('aria-label', playing ? 'Pause the saung' : 'Listen to the saung');
  $('#listen-text').textContent = playing ? 'Pause' : 'Listen';
}
for (const event of ['play', 'pause', 'ended']) audio.addEventListener(event, updateSound);
listen.addEventListener('click', async () => {
  if (!audio.paused) return audio.pause();
  $('#sound-message').textContent = '';
  try {
    await audio.play();
  } catch (error) {
    if (error.name !== 'AbortError') $('#sound-message').textContent = 'Audio unavailable.';
  }
});

const imageView = $('#image-view');
const zoom = $('#zoom-mode');
function setZoom(full) {
  imageView.classList.toggle('full', full);
  zoom.textContent = full ? 'Fit image' : 'Full size';
  imageView.scrollTo(0, 0);
}
zoom.addEventListener('click', () => setZoom(!imageView.classList.contains('full')));

function openPreview(trigger) {
  const kind = trigger.dataset.open;
  const isDemo = kind === 'demo';
  const isScreen = kind === 'screen';
  const caption = $('#viewer-caption');
  const destination = $('#viewer-destination');
  const url = kind === 'detail' ? partnerUrl : mainWebsite.href;
  audio.pause();
  demo.hidden = !isDemo;
  imageView.hidden = zoom.hidden = isDemo;
  setZoom(false);
  destination.hidden = !url;
  if (url) destination.href = url;
  else destination.removeAttribute('href');
  if (isDemo) {
    $('#viewer-title').textContent = $('#analyzer-title').textContent;
    caption.textContent = 'Watch the markers follow the player’s hands. At 8.46 seconds, blue lines show where the analyzer found the strings.';
  } else {
    const picture = isScreen ? screens[activeStep] : $('#partner > img');
    $('#detail').src = picture.src;
    $('#detail').alt = picture.alt;
    $('#detail').width = picture.naturalWidth || Number(picture.getAttribute('width'));
    $('#detail').height = picture.naturalHeight || Number(picture.getAttribute('height'));
    $('#viewer-title').textContent = isScreen ? stepName() : 'Saung-gauk';
    caption.textContent = isScreen ? descriptions[activeStep].textContent : 'The saung-gauk’s gilded soundbox and silk tuning cords.';
  }
  // Expand and retract toward the initiating control, even when scrolled.
  const source = trigger.getBoundingClientRect();
  viewer.style.setProperty('--from-x', (source.left + source.width / 2 - innerWidth / 2) * .58 + 'px');
  viewer.style.setProperty('--from-y', (source.top + source.height / 2 - innerHeight / 2) * .58 + 'px');
  // Only reserve space for a scrollbar that already occupied part of the page.
  const root = document.documentElement;
  root.style.scrollbarGutter = root.clientWidth < innerWidth ? 'stable' : '';
  viewer.showModal();
  if (isDemo) {
    demo.currentTime = 0;
    demo.play().catch(error => {
      if (error.name === 'NotSupportedError') caption.textContent = 'This browser could not play the sample video.';
    });
  }
}
for (const trigger of all('[data-open]')) {
  trigger.addEventListener('click', () => openPreview(trigger));
}
$('.close').addEventListener('click', () => viewer.close());
viewer.addEventListener('close', () => {
  document.documentElement.style.removeProperty('scrollbar-gutter');
  demo.pause();
});
viewer.addEventListener('click', event => {
  if (event.target !== viewer) return;
  const bounds = viewer.getBoundingClientRect();
  if (event.clientX < bounds.left || event.clientX > bounds.right ||
      event.clientY < bounds.top || event.clientY > bounds.bottom) viewer.close();
});
window.addEventListener('pagehide', () => { audio.pause(); demo.pause(); });

// Only move the surface highlight. Repainting a full backdrop-filter on every
// pointer event is expensive, especially when glass controls are nested.
const reflect = matchMedia('(hover: hover) and (pointer: fine) and (prefers-reduced-motion: no-preference)');
for (const pane of all('.glass:not(.bar, dialog, .members), .point button, .screen-controls button, .close')) {
  const light = document.createElement('span');
  light.className = 'reflection';
  light.setAttribute('aria-hidden', 'true');
  pane.append(light);
  let frame = 0, clientX;
  function shift() {
    frame = 0;
    const bounds = pane.getBoundingClientRect();
    const fraction = (clientX - bounds.left) / bounds.width;
    light.style.transform = 'translate3d(' + ((fraction - .5) * 105) + '%,0,0)';
  }
  pane.addEventListener('pointermove', event => {
    if (!reflect.matches || event.pointerType === 'touch') return;
    clientX = event.clientX;
    if (!frame) frame = requestAnimationFrame(shift);
  });
  pane.addEventListener('pointerleave', () => {
    cancelAnimationFrame(frame);
    frame = 0;
    light.style.removeProperty('transform');
  });
}

if (window.IntersectionObserver && !reduceMotion.matches) {
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      entry.target.classList.remove('waiting');
      observer.unobserve(entry.target);
    }
  });
  for (const block of all('.reveal > :not(.zoom)')) {
    if (block.getBoundingClientRect().top < innerHeight) continue;
    block.classList.add('waiting');
    observer.observe(block);
  }
}
