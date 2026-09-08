import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

// Load the browser ES module without adding a Node package to the demo app.
const source = await readFile(new URL('../web/showcase-runtime.js', import.meta.url), 'utf8');
const { startShowcase, isolateUI, wireDialog } = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);

class Target {
    listeners = new Map();
    addEventListener(type, callback) {
        if (!this.listeners.has(type)) this.listeners.set(type, new Set());
        this.listeners.get(type).add(callback);
    }
    removeEventListener(type, callback) { this.listeners.get(type)?.delete(callback); }
    fire(type, fields = {}) {
        const event = {
            target: this, defaultPrevented: false, propagationStopped: false,
            stopPropagation() { this.propagationStopped = true; },
            preventDefault() { this.defaultPrevented = true; },
            ...fields,
        };
        for (const callback of [...(this.listeners.get(type) ?? [])]) callback(event);
        return event;
    }
}

class Element extends Target {
    observers = new Set();
    classes = new Set();
    classList = {
        contains: name => this.classes.has(name),
        add: name => this.classList.toggle(name, true),
        remove: name => this.classList.toggle(name, false),
        toggle: (name, force = !this.classes.has(name)) => {
            if (this.classes.has(name) === force) return force;
            if (force) this.classes.add(name); else this.classes.delete(name);
            for (const observer of this.observers) queueMicrotask(() => {
                if (this.observers.has(observer)) observer.callback();
            });
            return force;
        },
    };
    tagName = 'DIV';
    open = false;
    showModal() { this.open = true; }
    close() { this.open = false; }
    getBoundingClientRect() { return { left: 10, right: 90, top: 10, bottom: 90 }; }
}

function install({ gpu = true, reduced = false, embedded = false } = {}) {
    const body = new Element(), overlay = new Element(), panel = new Element();
    const browser = new Target(), motion = new Target(), timers = new Map();
    motion.matches = reduced;
    browser.self = browser;
    browser.top = embedded ? {} : browser;
    browser.matchMedia = () => motion;
    browser.setTimeout = callback => { const token = {}; timers.set(token, callback); return token; };
    browser.clearTimeout = token => timers.delete(token);
    globalThis.window = browser;
    Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { gpu: gpu ? {} : undefined } });
    globalThis.document = {
        body,
        getElementById: id => { assert.equal(id, 'loading-overlay'); return overlay; },
        querySelectorAll: () => [panel],
    };
    globalThis.MutationObserver = class {
        constructor(callback) { this.callback = callback; }
        observe(element) { this.element = element; element.observers.add(this); }
        disconnect() { this.element?.observers.delete(this); }
    };
    const errors = [], states = [], preferences = [];
    const engine = { default: async () => {} };
    const options = {
        name: 'Test scene', load: async () => engine,
        showError: message => errors.push(message),
        stateEvent: 'scene-state', onState: state => states.push(state),
        assetErrorEvent: 'scene-error', messages: { assets: 'Friendly asset failure.' },
        onReducedMotion: (exports, matches) => { assert.equal(exports, engine); preferences.push(matches); },
    };
    return { body, overlay, panel, browser, motion, timers, errors, states, preferences, engine, options };
}

const flush = async () => { await Promise.resolve(); await Promise.resolve(); };
const deferred = () => {
    let resolve;
    const promise = new Promise(done => { resolve = done; });
    return { promise, resolve };
};

test('readiness during init waits for controls and reduced motion before revealing once', async () => {
    const env = install({ reduced: true, embedded: true });
    let controlsBound = false, reveals = 0;
    env.engine.default = async () => {
        env.browser.fire('scene-state', { detail: { preset: 2 } });
        env.overlay.classList.add('fade-out');
        await flush();
        assert.equal(env.body.classList.contains('ready'), false);
    };
    await startShowcase({
        ...env.options,
        onInitialized: () => { controlsBound = true; },
        onReady: () => {
            assert.equal(controlsBound, true);
            assert.deepEqual(env.preferences, [true]);
            reveals++;
        },
    });
    await flush();
    assert.equal(reveals, 1);
    assert.equal(env.body.classList.contains('ready'), true);
    assert.equal(env.body.classList.contains('embedded'), true);
    assert.deepEqual(env.states, [{ preset: 2 }]);
    assert.equal(env.timers.size, 0);
    env.browser.fire('error');
    assert.deepEqual(env.errors, []);
});

test('motion preferences reach exports while asynchronous assets are still pending', async () => {
    const env = install();
    await startShowcase(env.options);
    assert.equal(env.body.classList.contains('ready'), false);
    assert.equal(env.timers.size, 1);
    assert.deepEqual(env.preferences, [false]);
    env.motion.matches = true;
    env.motion.fire('change');
    assert.deepEqual(env.preferences, [false, true]);
    env.overlay.classList.add('fade-out');
    await flush();
    assert.equal(env.body.classList.contains('ready'), true);
    assert.equal(env.timers.size, 0);
});

test('asset failure is sanitized and remains visible after late init and ready signals', async () => {
    const env = install();
    const init = deferred();
    let configured = false;
    env.engine.default = () => init.promise;
    const run = startShowcase({ ...env.options, onInitialized: () => { configured = true; } });
    await flush();
    env.browser.fire('scene-error', { detail: { message: '<script>private/path.glb</script>' } });
    env.overlay.classList.add('fade-out');
    init.resolve();
    await run;
    await flush();
    assert.deepEqual(env.errors, ['Friendly asset failure.']);
    assert.equal(configured, false);
    assert.equal(env.body.classList.contains('ready'), false);
    assert.equal(env.overlay.classList.contains('fade-out'), false);
    assert.equal(env.timers.size, 0);
    assert.deepEqual(env.preferences, []);
});

test('watchdog covers stalled module loading and blocks late completion', async () => {
    const env = install();
    const imported = deferred();
    let initCalls = 0;
    env.engine.default = async () => { initCalls++; };
    const run = startShowcase({ ...env.options, load: () => imported.promise });
    [...env.timers.values()][0]();
    imported.resolve(env.engine);
    await run;
    env.overlay.classList.add('fade-out');
    await flush();
    assert.match(env.errors[0], /longer than expected/);
    assert.equal(initCalls, 0);
    assert.equal(env.overlay.classList.contains('fade-out'), false);
});

test('WebGPU preflight avoids loading WASM and shows a recoverable explanation', async () => {
    const env = install({ gpu: false });
    let imports = 0;
    await startShowcase({ ...env.options, load: () => { imports++; } });
    assert.equal(imports, 0);
    assert.equal(env.errors.length, 1);
    assert.match(env.errors[0], /WebGPU/);
    assert.equal(env.timers.size, 0);
});

test('startup rejection cleans up and shows failure without exposing diagnostic details', async () => {
    const env = install();
    const oldError = console.error;
    const diagnostics = [];
    console.error = (...args) => diagnostics.push(args);
    try {
        await startShowcase({ ...env.options, load: async () => { throw new Error('private/path.wasm'); } });
    } finally {
        console.error = oldError;
    }
    assert.equal(diagnostics.length, 1);
    assert.equal(env.errors.length, 1);
    assert.match(env.errors[0], /could not start/);
    assert.doesNotMatch(env.errors[0], /private/);
    assert.equal(env.timers.size, 0);
});

test('an existing ready class is recognized even without another mutation', async () => {
    const env = install();
    env.overlay.classList.add('fade-out');
    await startShowcase(env.options);
    assert.equal(env.body.classList.contains('ready'), true);
});

test('failure after readiness reattaches the late-ready guard and stops preference commands', async () => {
    const env = install();
    await startShowcase(env.options);
    env.overlay.classList.add('fade-out');
    await flush();
    env.browser.fire('scene-error');
    env.overlay.classList.add('fade-out');
    env.motion.matches = true;
    env.motion.fire('change');
    await flush();
    assert.deepEqual(env.errors, ['Friendly asset failure.']);
    assert.deepEqual(env.preferences, [false]);
    assert.equal(env.body.classList.contains('ready'), false);
    assert.equal(env.overlay.classList.contains('fade-out'), false);
});

test('HTML controls isolate engine shortcuts without canceling native activation or scrolling', () => {
    const panel = new Element();
    isolateUI([panel]);
    for (const type of ['keydown', 'keyup', 'wheel']) {
        const event = panel.fire(type, { key: ' ' });
        assert.equal(event.propagationStopped, true);
        assert.equal(event.defaultPrevented, false);
    }
});

test('native dialog closes only on its backdrop and retains native Escape behavior', () => {
    const dialog = new Element(), openButton = new Element(), closeButton = new Element();
    dialog.tagName = 'DIALOG';
    wireDialog({ dialog, openButton, closeButton });
    openButton.fire('click');
    assert.equal(dialog.open, true);
    dialog.fire('click', { clientX: 50, clientY: 50 });
    assert.equal(dialog.open, true);
    dialog.fire('click', { target: closeButton, clientX: 0, clientY: 0 });
    assert.equal(dialog.open, true);
    assert.equal(dialog.fire('keydown', { key: 'Escape' }).defaultPrevented, false);
    dialog.fire('click', { clientX: 0, clientY: 0 });
    assert.equal(dialog.open, false);
    openButton.fire('click');
    closeButton.fire('click');
    assert.equal(dialog.open, false);
});

test('portrait credits retain their existing active-class modal behavior', () => {
    const dialog = new Element(), openButton = new Element(), closeButton = new Element();
    wireDialog({ dialog, openButton, closeButton });
    openButton.fire('click');
    assert.equal(dialog.classList.contains('active'), true);
    dialog.fire('click', { target: closeButton });
    assert.equal(dialog.classList.contains('active'), true);
    dialog.fire('click');
    assert.equal(dialog.classList.contains('active'), false);
});
