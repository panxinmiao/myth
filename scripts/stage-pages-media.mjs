// Mirror only the native showcase clips listed in the website's release manifest.
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { parseArgs } from 'node:util';

const directory = 'media/0.4.0';
const origin = 'https://myth.panxinmiao.com/' + directory + '/';
const manifest = new URL('./pages-media-0.4.0.json', import.meta.url);

async function download(name) {
  for (let attempt = 1; ; attempt++) {
    try {
      const response = await fetch(origin + name, {
        redirect: 'error', signal: AbortSignal.timeout(60_000),
      });
      if (!response.ok) throw new Error('HTTP ' + response.status);
      return Buffer.from(await response.arrayBuffer());
    } catch (error) {
      if (attempt === 3) throw new Error(name + ': ' + error.message);
      console.warn('Retrying %s (%s)', name, error.message);
      await delay(2000 * attempt);
    }
  }
}

function siteBytes(root) {
  let bytes = 0;
  for (const item of readdirSync(root, { recursive: true, withFileTypes: true })) {
    if (item.isDirectory()) continue;
    if (!item.isFile()) throw new Error('Expected a regular file: ' + item.name);
    bytes += statSync(path.join(item.parentPath, item.name)).size;
  }
  return bytes;
}

async function main() {
  const { values: { out, source } } = parseArgs({
    options: { out: { type: 'string' }, source: { type: 'string' } },
  });
  if (!out || !existsSync(path.join(out, 'index.html'))) {
    throw new Error('Use --out <assembled Pages directory> [--source <local video directory>].');
  }
  const target = path.join(out, directory);
  if (existsSync(target)) throw new Error('Expected a fresh media directory: ' + target);
  const entries = Object.entries(JSON.parse(readFileSync(manifest, 'utf8')));
  if (entries.length !== 13) throw new Error('Expected 13 showcase videos for 0.4.0');

  const clips = new Map();
  let bytes = 0;
  for (const [name, sha256] of entries) {
    if (!/^[a-z0-9-]+\.(mp4|webm)$/.test(name)) throw new Error('Invalid video name: ' + name);
    const data = source ? readFileSync(path.join(source, name)) : await download(name);
    if (createHash('sha256').update(data).digest('hex') !== sha256) {
      throw new Error('SHA-256 mismatch: ' + name);
    }
    clips.set(name, data);
    bytes += data.length;
  }

  const total = siteBytes(out) + bytes;
  console.log('Verified %d clips (%d bytes). Pages payload: %d bytes.', clips.size, bytes, total);
  if (total > 1_000_000_000) throw new Error('Pages payload exceeds the 1 GB limit');
  mkdirSync(target, { recursive: true });
  for (const [name, data] of clips) writeFileSync(path.join(target, name), data, { flag: 'wx' });
}

main().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
