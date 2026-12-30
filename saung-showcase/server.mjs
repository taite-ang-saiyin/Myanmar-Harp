// Local preview only. Any static host can serve public/ directly.
import { createServer } from 'node:http';
import { createReadStream } from 'node:fs';
import { readdir, stat } from 'node:fs/promises';
import { extname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const publicDir = fileURLToPath(new URL('./public/', import.meta.url));
const types = {
  '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8', '.txt': 'text/plain; charset=utf-8',
  '.mp4': 'video/mp4', '.webp': 'image/webp', '.png': 'image/png', '.svg': 'image/svg+xml', '.woff2': 'font/woff2',
};

// Only serve files found inside public/. Skip symbolic links.
const files = new Map();
async function indexDirectory(dir, base) {
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    const route = base + encodeURIComponent(entry.name);
    if (entry.isDirectory()) await indexDirectory(path, route + '/');
    if (entry.isFile() && types[extname(path)]) files.set(route, path);
  }
}
await indexDirectory(publicDir, '/');
files.set('/', files.get('/index.html'));

function byteRange(header, size) {
  const match = /^bytes=(\d*)-(\d*)$/.exec(header);
  if (!match || (!match[1] && !match[2])) return null;
  const start = match[1] ? Number(match[1]) : Math.max(0, size - Number(match[2]));
  const end = match[1] && match[2] ? Math.min(size - 1, Number(match[2])) : size - 1;
  return start <= end ? { start, end } : null;
}

const server = createServer(async (req, res) => {
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    return res.writeHead(405, { Allow: 'GET, HEAD' }).end();
  }
  const path = files.get(req.url.split('?')[0]);
  if (!path) return res.writeHead(404).end();
  try {
    const { size } = await stat(path);
    const range = req.headers.range ? byteRange(req.headers.range, size) : undefined;
    if (range === null) return res.writeHead(416, { 'Content-Range': 'bytes */' + size }).end();
    const { start, end } = range ?? { start: 0, end: size - 1 };
    if (range) res.setHeader('Content-Range', `bytes ${start}-${end}/${size}`);
    res.writeHead(range ? 206 : 200, {
      'Content-Type': types[extname(path)],
      'Content-Length': end - start + 1,
      'Accept-Ranges': 'bytes',
      'Cache-Control': 'no-cache',
      'X-Content-Type-Options': 'nosniff',
    });
    if (req.method === 'HEAD') return res.end();
    const stream = createReadStream(path, { start, end });
    stream.on('error', () => res.destroy());
    res.on('close', () => stream.destroy());
    stream.pipe(res);
  } catch {
    res.writeHead(404).end();
  }
});

server.listen(Number(process.env.SHOWCASE_PORT || 8081), '127.0.0.1', () => {
  console.log(`Saung Showcase at http://127.0.0.1:${server.address().port}/`);
});
