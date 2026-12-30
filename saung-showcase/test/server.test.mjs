import test, { after, before } from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { fileURLToPath } from 'node:url';

let server;
let base;
before(async () => {
  server = spawn(process.execPath, [fileURLToPath(new URL('../server.mjs', import.meta.url))], {
    env: { ...process.env, SHOWCASE_PORT: '0' },
    windowsHide: true,
  });
  const [startup] = await Promise.race([
    once(server.stdout, 'data'),
    once(server, 'exit').then(() => { throw Error('Local site stopped before listening'); }),
  ]);
  base = startup.toString().match(/http:\/\/127\.0\.0\.1:\d+\//)[0];
});
after(() => server?.kill());

test('showcase has two exhibits and points to the main homepage', async () => {
  const page = await fetch(base);
  assert.equal(page.status, 200);
  const html = await page.text();
  assert.match(html, /<title>Saung Showcase<\/title>/);
  assert.equal(html.match(/<article /g)?.length, 2);
  assert.match(html, /Faculty of Computer Science/);
  const target = new URL(html.match(/id="main-website" href="([^"]+)"/)[1]);
  assert.equal(target.pathname, '/');
  assert.notEqual(target.origin, new URL(base).origin);
  assert.doesNotMatch(html, /href="(?:#|)"/);
});

test('tour controls, project navigation and image references stay connected', async () => {
  const html = await (await fetch(base)).text();
  const ids = Array.from(html.matchAll(/\bid="([^"]+)"/g), match => match[1]);
  assert.equal(new Set(ids).size, ids.length, 'duplicate id');
  for (const match of html.matchAll(/(?:href="#|aria-controls="|aria-labelledby="|aria-describedby=")([^"]+)"/g)) {
    assert.ok(ids.includes(match[1]), 'missing target ' + match[1]);
  }
  const screens = [...html.matchAll(/src="\.\/assets\/tour-([a-z]+)\.webp"/g)];
  assert.equal(screens.length, 3);
  assert.match(html, /id="choose-copy"><p>[^<]*choose a file from your device/i);
  assert.doesNotMatch(html, /\bdataset\b/i);
  const controls = [...html.matchAll(/aria-controls="([a-z]+)-copy"/g)];
  assert.deepEqual(controls.map(m => m[1]), screens.map(m => m[1]));
  assert.match(html, /type="range" id="split"/);
  const [before, after] = await Promise.all(['original', 'tracked'].map(async name =>
    Buffer.from(await (await fetch(base + 'assets/' + name + '.webp')).arrayBuffer())));
  assert.notDeepEqual(before, after);
});

test('all media, styles and fonts are local and served', async () => {
  const html = await (await fetch(base)).text();
  const css = await (await fetch(base + 'style.css')).text();
  const refs = new Set([
    ...Array.from(html.matchAll(/(?:src|href|poster)="(\.\/[^"]+)"/g), m => m[1]),
    ...Array.from(css.matchAll(/url\('(\.\/[^']+)'\)/g), m => m[1]),
  ]);
  assert.ok(refs.size >= 10);
  for (const path of refs) {
    const response = await fetch(new URL(path, base), { method: 'HEAD' });
    assert.equal(response.status, 200, path);
    assert.ok(Number(response.headers.get('content-length')) > 0, path);
    assert.ok(response.headers.get('content-type'), path);
  }
});

test('the UIT mark loads and 16 distinct strings connect the soundboard to the neck', async () => {
  const page = await (await fetch(base)).text();
  assert.match(page, /src="\.\/assets\/uit.png" alt="University of Information Technology"/);
  const logo = await fetch(base + 'assets/uit.png');
  assert.equal(logo.headers.get('content-type'), 'image/png');
  const courses = page.match(/<g id="courses">([\s\S]*?)<\/g>/)[1];
  const strings = Array.from(courses.matchAll(/d="M(\d+) (\d+) (\d+) (\d+)"/g), m => m.slice(1).map(Number));
  assert.equal(strings.length, 16);
  for (const [i, [x, y, endX, endY]] of strings.entries()) {
    assert.ok(x < endX && y > endY);
    if (i > 0) {
      assert.ok(x > strings[i - 1][0], 'each string starts at the next soundboard pin');
      assert.ok(endY > strings[i - 1][3], 'each string ends lower on the neck');
    }
  }
});

test('demo supports video seeking and refuses out-of-range requests', async () => {
  const request = range => fetch(base + 'assets/analysis.mp4', { headers: { range } });
  const part = await request('bytes=5-104');
  assert.equal(part.status, 206);
  assert.equal(part.headers.get('content-type'), 'video/mp4');
  assert.match(part.headers.get('content-range'), /^bytes 5-104\/\d+$/);
  assert.equal((await part.arrayBuffer()).byteLength, 100);
  const tail = await request('bytes=-12');
  assert.equal((await tail.arrayBuffer()).byteLength, 12);
  assert.equal((await request('bytes=999999999-')).status, 416);
});

test('preview exposes only the standalone public directory', async () => {
  for (const path of ['server.mjs', 'README.md', 'analyzer', 'demo', 'api/dataset']) {
    assert.equal((await fetch(base + path)).status, 404);
  }
  assert.equal((await fetch(base, { method: 'POST' })).status, 405);
});
