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
  masthead.classList.toggle('open', open);
}

menu.addEventListener('click', () => {
  const open = !masthead.classList.contains('open');
  setMenu(open);
  if (open) links[0].focus({ preventScroll: true });
});
masthead.addEventListener('focusout', event => {
  if (!masthead.contains(event.relatedTarget)) setMenu(false);
});
matchMedia('(min-width: 1001px)').addEventListener('change', () => setMenu(false));

let currentSection = -1;
function updateNav() {
  masthead.classList.toggle('raised', scrollY > 32);
  const atEnd = window.innerHeight + scrollY >= document.documentElement.scrollHeight - 2;
  const active = atEnd ? links.length - 1 :
    sections.reduce((last, section, index) => section.getBoundingClientRect().top <= innerHeight * .34 ? index : last, 0);
  if (active === currentSection) return;
  links[currentSection]?.removeAttribute('aria-current');
  links[active].setAttribute('aria-current', 'location');
  currentSection = active;
}
window.addEventListener('scroll', updateNav, { passive: true });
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
function updateComparison() {
  const value = slider.valueAsNumber;
  $('.compare').style.setProperty('--split', value + '%');
  slider.setAttribute('aria-valuetext', value + '% original, ' + (100 - value) + '% analyzed');
  $('.before').hidden = value < 27;
  $('.after').hidden = value > 73;
}
slider.addEventListener('input', updateComparison);
updateComparison();

const steps = all('.step button');
const screens = all('.screen img');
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
    document.getElementById(button.getAttribute('aria-controls')).hidden = !current;
    screens[i].hidden = !current;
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

function openPreview(kind) {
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
    $('#viewer-title').textContent = isScreen ? stepName() : 'Saung-gauk';
    caption.textContent = isScreen ? $('.step p:not([hidden])').textContent : 'The saung-gauk’s gilded soundbox and silk tuning cords.';
  }
  viewer.showModal();
  if (isDemo) {
    demo.currentTime = 0;
    demo.play().catch(error => {
      if (error.name === 'NotSupportedError') caption.textContent = 'This browser could not play the sample video.';
    });
  }
}
for (const trigger of all('[data-open]')) {
  trigger.addEventListener('click', () => openPreview(trigger.dataset.open));
}
$('.close').addEventListener('click', () => viewer.close());
viewer.addEventListener('close', () => demo.pause());
viewer.addEventListener('click', event => {
  if (event.target !== viewer) return;
  const bounds = viewer.getBoundingClientRect();
  if (event.clientX < bounds.left || event.clientX > bounds.right ||
      event.clientY < bounds.top || event.clientY > bounds.bottom) viewer.close();
});
window.addEventListener('pagehide', () => { audio.pause(); demo.pause(); });

// Move the reflection without shifting the text or the pointer's hit target.
const reflect = matchMedia('(hover: hover) and (pointer: fine) and (prefers-reduced-motion: no-preference)');
for (const pane of all('.glass')) {
  let frame;
  pane.addEventListener('pointermove', event => {
    if (!reflect.matches || event.pointerType === 'touch') return;
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      const rect = pane.getBoundingClientRect();
      const fraction = (event.clientX - rect.left) / rect.width;
      pane.style.setProperty('--light', (12 + fraction * 76) + '%');
    });
  });
  pane.addEventListener('pointerleave', () => {
    cancelAnimationFrame(frame);
    pane.style.removeProperty('--light');
  });
}

if (window.IntersectionObserver && matchMedia('(prefers-reduced-motion: no-preference)').matches) {
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      entry.target.classList.add('arrived');
      observer.unobserve(entry.target);
    }
  });
  all('.reveal').forEach(section => observer.observe(section));
}
