const query = new URLSearchParams(location.search);
const zh = query.get('lang') === 'zh';
const scenes = zh ? {
  lantern: ['千灯', '夜色', 72],
  umbra: ['蚀海', '日食进程', 95],
  meridian: ['日晷', '太阳高度', 68],
  filament: ['丝核', '线束', 50],
} : {
  lantern: ['Lantern Drift', 'Nightfall', 72],
  umbra: ['Umbra', 'Eclipse', 95],
  meridian: ['Meridian', 'Sun height', 68],
  filament: ['Filament', 'Weave', 50],
};
const key = query.get('scene');
const id = Object.hasOwn(scenes, key) ? key : 'lantern';
const [title, label, initial] = scenes[id];
const canvas = document.querySelector('canvas');
const message = document.querySelector('p');
const deck = document.querySelector('section');
const control = document.querySelector('#control');
const zoom = document.querySelector('#zoom');
const pause = document.querySelector('#pause');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

document.title = title + ' · Myth Engine';
canvas.setAttribute('aria-label', title);
document.querySelector('h1').textContent = title;
document.querySelector('#parameter').textContent = label;
document.body.classList.toggle('embedded', window.parent !== window);
if (zh) {
  document.documentElement.lang = 'zh-CN';
  document.querySelector('#zoom-label').textContent = '缩放';
  document.querySelector('#reset').textContent = '复位';
  deck.setAttribute('aria-label', '场景控制');
  document.querySelector('nav').setAttribute('aria-label', '交互作品');
  message.textContent = '正在启动 Myth…';
}
for (const a of document.links) {
  if (a.search === '?scene=' + id) a.setAttribute('aria-current', 'page');
  if (zh) {
    a.textContent = scenes[new URL(a.href).searchParams.get('scene')][0];
    a.search += '&lang=zh';
  }
}

let failed = false;
function fail() {
  failed = true;
  deck.hidden = true;
  message.hidden = false;
  message.textContent = zh ? '无法启动场景。请使用支持 WebGPU 的浏览器，通过 HTTPS 或 localhost 访问。'
    : 'Could not start this scene. Use a WebGPU browser on HTTPS or localhost.';
}

async function start() {
  if (!await navigator.gpu?.requestAdapter()) return fail();
  const { default: init, set_view, ready, reset_time } = await import('./pkg/studies.js');
  await init();

  let x = 0, y = 0, paused;
  function sync() {
    set_view(control.valueAsNumber / 100, x, y, zoom.valueAsNumber / 100, paused);
    pause.textContent = zh ? (paused ? '继续' : '暂停') : (paused ? 'Resume' : 'Pause');
  }
  function reset() {
    paused = reducedMotion.matches;
    x = y = 0;
    control.value = initial;
    zoom.value = 100;
    reset_time();
    sync();
  }

  pause.onclick = () => { paused = !paused; sync(); };
  document.querySelector('#reset').onclick = reset;
  control.oninput = zoom.oninput = sync;
  let drag;
  canvas.onpointerdown = (e) => {
    if (!e.isPrimary || e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    drag = [e.clientX, e.clientY, x, y];
  };
  canvas.onpointermove = (e) => {
    if (!e.isPrimary || !canvas.hasPointerCapture(e.pointerId) || !drag) return;
    const clamp = (v, limit) => Math.max(-limit, Math.min(v, limit));
    x = clamp(drag[2] - (e.clientX - drag[0]) * 1.6 / canvas.clientHeight, 0.65);
    y = clamp(drag[3] + (e.clientY - drag[1]) * 2.2 / canvas.clientHeight, 0.82);
    sync();
  };
  window.addEventListener('keydown', (e) => {
    if (e.target.closest('input,button,a') || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.code === 'Space') { e.preventDefault(); if (!e.repeat) pause.click(); }
    if (e.code === 'KeyR') reset();
  });
  reset();
  const deadline = performance.now() + 45000;
  function waitForFrame() {
    if (failed) return;
    if (ready()) {
      message.hidden = true;
      deck.hidden = false;
    } else if (performance.now() > deadline) fail();
    else requestAnimationFrame(waitForFrame);
  }
  requestAnimationFrame(waitForFrame);
}
window.addEventListener('error', fail);
window.addEventListener('unhandledrejection', fail);
start().catch((e) => { console.error(e); fail(); });
