#!/usr/bin/env node

// A normal check also accepts "build-gallery --only" output. For a release,
// --full compares the built catalog and shared assets with this checkout.
import { execFileSync } from 'node:child_process';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

const project = fileURLToPath(new URL('../', import.meta.url));
const { values, positionals } = parseArgs({
  options: { full: { type: 'boolean' } }, allowPositionals: true,
});
if (positionals.length > 1) throw new Error('Usage: check-gallery.mjs [gallery-dir] [--full]');
const root = path.resolve(positionals[0] ?? path.join(project, 'dist/gallery'));
const files = new Set();
const ids = new Set();
const categories = new Set();
const bundles = new Map();
const errors = new Set();
const text = value => typeof value === 'string' && value.trim().length > 0;
const read = file => readFileSync(path.join(root, file), 'utf8');

function requireFile(file) {
  if (!files.has(file)) {
    errors.add('Missing Gallery file: ' + file);
    return false;
  }
  return true;
}

function checkBundle(dir, name) {
  if (bundles.has(dir)) {
    if (bundles.get(dir) !== name) errors.add('Conflicting Gallery bundles in ' + dir);
    return;
  }
  bundles.set(dir, name);
  requireFile(dir + '/LTC-LICENSE.txt');
  const js = dir + '/' + name + '.js';
  const wasm = dir + '/' + name + '_bg.wasm';
  if (requireFile(wasm) && !WebAssembly.validate(readFileSync(path.join(root, wasm)))) {
    errors.add('Invalid WebAssembly module: ' + wasm);
  }
  if (requireFile(js)) {
    for (const [, snippet] of read(js).matchAll(/['"]\.\/(snippets\/[^'"]+)['"]/g)) {
      requireFile(dir + '/' + snippet);
    }
  }
}

function checkItem(item) {
  for (const field of ['id', 'name', 'description', 'source_path']) {
    if (!text(item?.[field])) throw new Error('Missing ' + field + ' in ' + JSON.stringify(item));
  }
  const { id, type, web_supported: web, url, source_url: source } = item;
  if (!/^[a-zA-Z0-9][\w.-]*$/.test(id)) throw new Error('Invalid Gallery ID: ' + id);
  if (ids.has(id)) errors.add('Duplicate Gallery ID: ' + id);
  ids.add(id);
  if (!['iframe', 'standalone'].includes(type) || typeof web !== 'boolean') {
    throw new Error('Invalid type or web_supported flag for ' + id);
  }
  if (source?.startsWith('./')) requireFile(source.slice(2));
  if (item.preview !== undefined) {
    if (item.preview !== 'previews/' + id + '.webp') errors.add('Unexpected preview for ' + id);
    else requireFile(item.preview);
  }
  if (!web) return;

  if (type === 'iframe') {
    requireFile('viewer.html');
    // A Pages deployment may reuse an earlier, already-built Gallery.
    if (item.bundle === undefined && !values.full) {
      checkBundle('wasm/' + id, id);
    } else {
      if (!text(item.bundle) || !/^[\w-]+$/.test(item.bundle)) {
        throw new Error('Invalid player bundle for ' + id);
      }
      checkBundle('wasm/' + item.bundle, 'player');
    }
    return;
  }
  // Several scene and model URLs can share a single app and binding package.
  const route = text(url) && /^\.\/([a-zA-Z0-9][\w.-]*)\/([\w.-]+\.html)(?:[?#].*)?$/.exec(url);
  if (!route) throw new Error('Invalid local app URL for ' + id + ': ' + url);
  const [, app, page] = route;
  requireFile(app + '/' + page);
  const dir = app + '/pkg';
  if (bundles.has(dir)) return;
  const wasm = [...files].filter(file => path.posix.dirname(file) === dir && file.endsWith('_bg.wasm'));
  if (wasm.length !== 1) throw new Error('Expected one WebAssembly module in ' + dir);
  checkBundle(dir, path.posix.basename(wasm[0], '_bg.wasm'));
}

function checkFullBuild() {
  const run = (program, args) => execFileSync(program, args, { cwd: project, encoding: 'utf8' });
  const { packages } = JSON.parse(run('cargo', ['metadata', '--no-deps', '--locked', '--format-version', '1']));
  const tracked = run('git', ['ls-files', '-z', '--', 'examples/assets/', 'demo_apps/']).split('\0');
  const expected = new Set();
  for (const pkg of packages) {
    if (pkg.name === 'myth-engine') {
      for (const target of pkg.targets) {
        if (target.kind.includes('example') && /^\/\/!\s*\[gallery\]\s*$/m.test(readFileSync(target.src_path, 'utf8'))) {
          expected.add(target.name);
        }
      }
    }
    const gallery = pkg.metadata?.gallery;
    if (!gallery) continue;
    const base = path.relative(project, path.dirname(pkg.manifest_path)).split(path.sep).join('/');
    for (const app of gallery.apps ?? [gallery]) {
      const id = app.id ?? pkg.name;
      if (app.web !== false) {
        // The launcher, styles and shared runtime live outside the bindgen package.
        for (const dir of [gallery.shared_web_dir, app.web_dir ?? 'web'].filter(Boolean)) {
          const prefix = base + '/' + dir + '/';
          for (const file of tracked) {
            if (file.startsWith(prefix)) requireFile(id + '/' + file.slice(prefix.length));
          }
        }
        if (app.preview) requireFile(id + '/preview.jpg');
      }
      if (app.entries?.length) {
        for (const entry of app.entries) expected.add(entry.id);
      } else if (app.showcase?.length) {
        for (const entry of app.showcase) expected.add(pkg.name + '-' + entry.id);
      } else {
        expected.add(id);
      }
    }
  }
  for (const id of expected) if (!ids.has(id)) errors.add('Missing Gallery entry: ' + id);
  for (const id of ids) if (!expected.has(id)) errors.add('Unexpected Gallery entry: ' + id);

  // A full release must contain exactly the shared assets tracked by Git.
  const assets = new Set(tracked.filter(file => file.startsWith('examples/assets/'))
    .map(file => file.slice('examples/'.length)));
  for (const file of assets) requireFile(file);
  for (const file of files) {
    if (file.startsWith('assets/') && !assets.has(file)) errors.add('Untracked shared asset: ' + file);
  }
}

function check() {
  for (const entry of readdirSync(root, { recursive: true, withFileTypes: true })) {
    if (entry.isDirectory()) continue;
    const file = path.relative(root, path.join(entry.parentPath, entry.name)).split(path.sep).join('/');
    if (!entry.isFile()) throw new Error('Expected a regular file: ' + file);
    if (statSync(path.join(root, file)).size === 0) errors.add('Empty Gallery file: ' + file);
    files.add(file);
  }
  for (const file of ['index.html', 'style.css', 'main.js']) requireFile(file);
  // Pages can also reuse a previous release built with the old viewer.
  if (read('index.html').includes('./gallery.js')) {
    for (const file of ['gallery.js', 'collection.js', 'mark.svg', 'credits.html']) requireFile(file);
    for (const scene of ['lantern', 'umbra', 'meridian', 'filament']) requireFile('art/' + scene + '.webp');
  }
  const manifest = JSON.parse(read('examples.json'));
  if (!Array.isArray(manifest) || !manifest.length) throw new Error('Expected a non-empty Gallery manifest');
  for (const group of manifest) {
    if (!text(group?.category) || !Array.isArray(group.items) || !group.items.length) {
      throw new Error('Expected a named category with at least one item');
    }
    if (categories.has(group.category)) errors.add('Duplicate category: ' + group.category);
    categories.add(group.category);
    for (const item of group.items) checkItem(item);
  }
  for (const file of files) {
    if (!file.startsWith('wasm/') || !file.endsWith('.wasm')) continue;
    const name = bundles.get(path.posix.dirname(file));
    if (!name || path.posix.basename(file) !== name + '_bg.wasm') {
      errors.add('Unreferenced Gallery WebAssembly module: ' + file);
    }
  }
  if (values.full) checkFullBuild();
}

try { check(); } catch (error) { errors.add(error.message); }
if (errors.size) {
  for (const error of errors) console.error(error);
  process.exitCode = 1;
} else {
  console.log('Gallery verified (%d entries, %d WebAssembly bundles, %d files).', ids.size, bundles.size, files.size);
}
