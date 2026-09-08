// Shared browser lifecycle; scene modules own their controls and visual design.
export function isolateUI(elements) {
    for (const element of elements) {
        // Keep native button activation and panel scrolling while stopping the
        // engine's window-level keyboard and wheel shortcuts.
        for (const type of ['keydown', 'keyup', 'wheel']) {
            element.addEventListener(type, event => event.stopPropagation(), { passive: true });
        }
    }
}

export function wireDialog({ dialog, openButton, closeButton }) {
    const native = dialog.tagName === 'DIALOG';
    const close = () => native ? dialog.close() : dialog.classList.remove('active');
    openButton.addEventListener('click', () => native ? dialog.showModal() : dialog.classList.add('active'));
    closeButton.addEventListener('click', close);
    dialog.addEventListener('click', event => {
        if (event.target !== dialog) return;
        if (!native) {
            close();
            return;
        }
        const bounds = dialog.getBoundingClientRect();
        if (event.clientX < bounds.left || event.clientX > bounds.right ||
            event.clientY < bounds.top || event.clientY > bounds.bottom) close();
    });
    isolateUI([dialog]);
}

/**
 * Installs startup listeners before importing WASM. onInitialized wires scene
 * controls; onReducedMotion runs immediately afterwards, even if assets are
 * still loading. Rust adds `fade-out` only when the scene is ready to reveal.
 * The returned promise resolves after WASM initialization, not asset loading.
 */
export async function startShowcase({
    name,
    load,
    onInitialized,
    onReducedMotion,
    onReady,
    stateEvent,
    onState,
    assetErrorEvent,
    showError,
    messages = {},
    uiSelector = '.scene-ui',
}) {
    const overlay = document.getElementById('loading-overlay');
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    const message = {
        gpu: 'This scene needs WebGPU. Open it in a browser with WebGPU enabled to explore.',
        startup: 'The scene could not start. Please refresh, or try another browser with WebGPU enabled.',
        timeout: 'The scene is taking longer than expected to load. Please refresh to try again.',
        assets: 'Some scene assets could not be loaded. Check your connection and try again.',
        ...messages,
    };
    let engine;
    let initialized = false;
    let ready = false;
    let failed = false;
    let watchdog;

    document.body.classList.toggle('embedded', window.self !== window.top);
    isolateUI(document.querySelectorAll(uiSelector));

    const syncState = event => onState?.(event.detail ?? {});
    const applyReducedMotion = () => onReducedMotion?.(engine, reducedMotion.matches);
    const startupFailure = () => fail(message.startup);
    const assetFailure = () => fail(message.assets);
    const clearStartupChecks = () => {
        window.clearTimeout(watchdog);
        window.removeEventListener('error', startupFailure);
        window.removeEventListener('unhandledrejection', startupFailure);
    };
    const observe = () => observer.observe(overlay, { attributes: true, attributeFilter: ['class'] });
    function fail(detail) {
        if (failed) return;
        failed = true;
        clearStartupChecks();
        if (stateEvent) window.removeEventListener(stateEvent, syncState);
        reducedMotion.removeEventListener('change', applyReducedMotion);
        document.body.classList.remove('ready');
        // Keep observing after failure: a late renderer callback must never
        // dismiss the retry message, including after a watchdog timeout.
        observe();
        overlay.classList.remove('fade-out');
        showError(detail);
    }
    function reveal() {
        if (!overlay.classList.contains('fade-out')) return;
        if (failed) {
            overlay.classList.remove('fade-out');
            return;
        }
        if (!initialized || ready) return;
        ready = true;
        clearStartupChecks();
        document.body.classList.add('ready');
        observer.disconnect();
        onReady?.();
    }
    const observer = new MutationObserver(reveal);
    observe();
    window.addEventListener('error', startupFailure);
    window.addEventListener('unhandledrejection', startupFailure);
    if (stateEvent) window.addEventListener(stateEvent, syncState);
    // Raw loader errors remain in the engine console, never in visible copy.
    if (assetErrorEvent) window.addEventListener(assetErrorEvent, assetFailure);
    watchdog = window.setTimeout(() => { if (!ready) fail(message.timeout); }, 90_000);

    try {
        if (!navigator.gpu) {
            fail(message.gpu);
            return;
        }
        engine = await load();
        if (failed) return;
        await engine.default();
        if (failed) return;
        await onInitialized?.(engine);
        if (failed) return;
        reducedMotion.addEventListener('change', applyReducedMotion);
        applyReducedMotion();
        initialized = true;
        // Loading may have finished during init, before the observer callback.
        reveal();
        return engine;
    } catch (error) {
        console.error(`[${name}] Unable to initialize scene:`, error);
        fail(message.startup);
    }
}
