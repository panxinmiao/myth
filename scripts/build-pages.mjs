// Build the static /myth/ compatibility site from the public route snapshot.
// Rows contain the old path, new path and optionally [old ID, new fragment or path] pairs.
import { existsSync, lstatSync, mkdirSync, readFileSync, readdirSync, realpathSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

const usage = 'node scripts/build-pages.mjs --origin https://example.org --out dist [--gallery-redirect | --same-origin]';
const prefix = '/myth/';
const routes = JSON.parse(readFileSync(new URL('./pages-routes.json', import.meta.url), 'utf8'));
// Preserve known asset URLs without publishing site configuration, HTML or untracked extras.
const assets = [
  'favicon.svg',
  'images/aperture-study-cover.webp',
  'images/bistro-night.webp',
  'images/hero.jpg',
  'images/myth-orrery.webp',
  'media/myth-orrery.webm',
  'third-party/ltc-LICENSE.txt',
];

function siteOrigin(value) {
  if (!/^https:\/\/[a-z0-9.-]+(?::\d+)?\/?$/i.test(value)) {
    throw new Error('--origin must be a bare HTTPS origin without a path, credentials, query or fragment.');
  }
  const url = new URL(value);
  if (url.hostname === 'panxinmiao.github.io' ||
      url.hostname.split('.').some(label => !/^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$/.test(label))) {
    throw new Error('Use a valid destination host distinct from the original GitHub Pages host.');
  }
  return url.origin;
}

// The destination and every alias are fixed at build time. The visitor's query
// and fragment never select the destination host or provide a navigation URL.
function redirect(destination, aliases, localPath) {
  const current = new URL(location.href);
  let id = current.hash.slice(1);
  try { id = decodeURIComponent(id); } catch { /* Keep malformed escapes intact. */ }
  const alias = new Map(aliases).get(id);
  const next = new URL(alias ?? '', destination);
  if (next.origin === current.origin) {
    const clean = path => path.replace(/(?:\/index\.html|\.html|\/)$/, '');
    if (!localPath || clean(current.pathname) !== localPath || clean(next.pathname) === localPath) return;
  }
  next.search = current.search;
  if (!alias) next.hash = current.hash;
  location.replace(next.href);
}

function render(url, aliases, zh, localPath) {
  const args = JSON.stringify([url, aliases, localPath]).replace(/[<>&\u2028\u2029]/g,
    c => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0'));
  const title = zh ? '前往 Myth Engine 新站' : 'Continue to Myth Engine';
  return [
    '<!doctype html><html lang="' + (zh ? 'zh-CN' : 'en') + '"><head><meta charset="utf-8">',
    '<meta name="viewport" content="width=device-width,initial-scale=1">',
    '<title>' + title + '</title><link rel="canonical" href="' + url + '">',
    '<noscript><meta http-equiv="refresh" content="0;url=' + url + '"></noscript>',
    '<script>(' + redirect.toString() + ')(...' + args + ');</script></head>',
    '<body><a href="' + url + '">' + title + '</a></body></html>\n',
  ].join('\n');
}

function publicPath(value) {
  return typeof value === 'string' && /^\/(?:[a-z0-9][\w.-]*\/)*(?:[a-z0-9][\w.-]*)?$/i.test(value);
}

function buildFiles(origin, redirectGallery, sameOrigin) {
  const files = new Map();
  const targets = new Set(routes.map(([, target]) => target));
  for (const [source, target, aliases = []] of routes) {
    if (!publicPath(source) || !source.startsWith(prefix) || !publicPath(target)) {
      throw new Error('Invalid public route ' + source);
    }
    const route = source.slice(prefix.length);
    if (!redirectGallery && route.startsWith('gallery/')) continue;
    if (sameOrigin && (route === '' || route === 'zh/')) continue;
    const ids = new Set();
    for (const [id, replacement] of aliases) {
      if (!id || ids.has(id) || !(replacement.startsWith('#') || (publicPath(replacement) && targets.has(replacement)))) {
        throw new Error('Invalid anchor mapping for ' + source + '#' + id);
      }
      ids.add(id);
    }
    const stem = route.replace(/(?:\/|\.html)$/, '');
    const html = render(origin + target, aliases, route.startsWith('zh/'), sameOrigin ? '/' + stem : null);
    // Preserve .html links and clean paths regardless of the server's index policy.
    const names = stem ? [stem + '.html', stem + '/index.html'] : ['index.html'];
    for (const name of names) {
      if (files.has(name)) throw new Error('Duplicate output path ' + name);
      files.set(name, html);
    }
  }
  const root = fileURLToPath(new URL('../demo_apps/legacy-public/', import.meta.url));
  for (const name of assets) {
    const file = path.join(root, name);
    if (files.has(name) || !lstatSync(file).isFile() || path.relative(file, realpathSync(file))) {
      throw new Error('Expected a regular legacy asset at ' + name);
    }
    files.set(name, readFileSync(file));
  }
  return files;
}

function main() {
  const { values } = parseArgs({ options: {
    origin: { type: 'string' }, out: { type: 'string' },
    'gallery-redirect': { type: 'boolean', default: false },
    'same-origin': { type: 'boolean', default: false }, help: { type: 'boolean' },
  } });
  if (values.help) return console.log(usage);
  if (!values.origin || !values.out?.trim()) throw new Error(usage);
  const origin = siteOrigin(values.origin);
  const out = path.resolve(values.out);
  const redirectGallery = values['gallery-redirect'];
  const sameOrigin = values['same-origin'];
  if (sameOrigin && redirectGallery) throw new Error('--same-origin and --gallery-redirect are mutually exclusive.');
  if (existsSync(out)) {
    const stat = lstatSync(out);
    if (!stat.isDirectory() || readdirSync(out, { withFileTypes: true })
      .some(item => sameOrigin || redirectGallery || item.name !== 'gallery' || !item.isDirectory())) {
      throw new Error('Use a fresh staging directory. Only the default mode permits a separate gallery/ directory.');
    }
  }
  const files = buildFiles(origin, redirectGallery, sameOrigin);
  for (const [name, content] of files) {
    const file = path.join(out, name);
    mkdirSync(path.dirname(file), { recursive: true });
    writeFileSync(file, content, { flag: 'wx' });
  }
  console.log('Wrote %d redirect pages and %d assets to %s. Gallery %s.', files.size - assets.length, assets.length, out,
    redirectGallery ? 'redirects to ' + origin + '/gallery/' : 'remains independent');
}

try { main(); } catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
