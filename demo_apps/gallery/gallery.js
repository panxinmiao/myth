import {
    GALLERY_CHANNEL, WEBGPU_BROWSER_SUPPORT_URL, checkWebGpuSupport,
    escapeHtml as html, fetchManifest, webGpuReasonText,
} from "./main.js";
import { features, highlights, topics, titles, hints } from "./collection.js";

const $ = (selector) => document.querySelector(selector);
const host = $("#gallery");
const dialog = $("#details");
const url = new URL(location.href);
const params = url.searchParams;
const zh = params.has("lang") ? params.get("lang") === "zh" : /^zh/i.test(navigator.language);
const t = (chinese, english) => zh ? chinese : english;
const home = (location.hostname === "panxinmiao.github.io" ? "https://myth3d.com" : "") + t("/zh/", "/");
const repository = "https://github.com/panxinmiao/myth";
document.documentElement.lang = t("zh-CN", "en");

const paths = {
    play: "M7 4l12 8-12 8z",
    prev: "M20 12H4m7 7-7-7 7-7",
    next: "M4 12h16m-7-7 7 7-7 7",
    open: "M5 19 19 5M6 5h13v13",
    code: "m7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16",
    check: "m4 12 5 5L20 6",
    copy: "M9 9h12v12H9zM15 5V3H3v12h2",
    search: "M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0zm-2 5 6 6",
    grid: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
    list: "M3 5h18M3 12h18M3 19h18",
    expand: "M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6",
    restore: "M3 9h6V3m6 0v6h6m0 6h-6v6m-6 0v-6H3",
    close: "M5 5l14 14M19 5 5 19",
    down: "m6 9 6 6 6-6",
    link: "M10 14l4-4m-7 1-2 2a4.25 4.25 0 0 0 6 6l2-2m-2-10 2-2a4.25 4.25 0 0 1 6 6l-2 2",
    controls: "M2 5h20v14H2zM6 9h.5m3.5 0h.5m3.5 0h.5m3.5 0h.5M6 12h.5m3.5 0h.5m3.5 0h.5m3.5 0h.5M8 15h8",
};
const icon = key => `<svg width="18" height="18" viewBox="0 0 24 24" fill="${key === "play" ? "currentColor" : "none"}" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[key]}"/></svg>`;
const label = text => `aria-label="${html(text)}" title="${html(text)}"`;
const source = t("源码与本地运行", "Source & local run");
const close = `<button class="icon close" data-close ${label(t("关闭", "Close"))}>${icon("close")}</button>`;
const browse = t("返回示例库", "Back to gallery");
const topicID = name => (topics[name]?.[1] || name).toLowerCase().replaceAll(" ", "-");
const normalize = str => str.toLowerCase().replace(/[_-]/g, " ");
const find = (entries, query) => {
    const words = normalize(query.trim()).split(/\s+/);
    return entries.filter(entry => words.every(word => entry.key.includes(word)));
};

function route(changes) {
    const next = new URL(url);
    next.hash = "";
    for (const [key, value] of Object.entries(changes)) {
        if (value) next.searchParams.set(key, value);
        else next.searchParams.delete(key);
    }
    return next.search;
}

function href(changes) {
    return html(route(changes));
}

// An abstract line study for entries without a redistributable screenshot.
function lineStudy(id) {
    const motifs = {
        morph_target: [185, 4, 30], procedural_sky: [32, 0, 73], hdr_env: [205, 3, 62],
        gaussian_splatting: [185, 8, 19], gaussian_splatting_mixed: [265, 5, 40],
        gaussian_cinematic_reveal: [34, 12, 25], gaussian_lego_lighting: [330, 18, 11],
        sponza: [35, 0, 55], custom_material_triplanar: [189, 6, 46],
        custom_material_detail_surface: [340, 4, 68], helmet_gltf: [218, 7, 17],
        showcase: [43, 14, 35], "gltf_shower-damaged-helmet": [210, 10, 22],
    };
    const [hue, bend, radius] = motifs[id] || [200, 8, 30];
    const dotted = id.startsWith("gaussian_");
    const lines = Array.from({length: 23}, (_, n) =>
        `<ellipse cx="${(n-11)*3}" rx="${radius}" ry="66" transform="rotate(${(n-11)*bend})"/>`);
    return `<span class="no-image" aria-hidden="true" style="--hue:${hue}">
        <svg viewBox="-160 -100 320 200" stroke="currentColor" fill="none"
            ${dotted ? 'stroke-width="2.2" stroke-dasharray="0.1 6" stroke-linecap="round"' : 'stroke-width="0.85"'}>
            <g transform="rotate(-28)">${lines.join("")}</g>
        </svg></span>`;
}

function picture(entry) {
    const file = entry.preview || (features[entry.id] && `art/${entry.id}.webp`);
    if (file) return `<img src="./${html(file)}" width="640" height="400" loading="lazy" decoding="async" alt="">`;
    return lineStudy(entry.id);
}

function search(id) {
    const text = t("搜索示例、技术或文件名", "Search examples, topics or files");
    return `<label class="search">${icon("search")}
        <input type="search" id="${id}" placeholder="${text}" aria-label="${text}" autocomplete="off" spellcheck="false">
        <kbd>/</kbd></label>`;
}

function modal(title, content) {
    dialog.innerHTML = `${close}<h2 id="panel-title">${html(title)}</h2>${content}`;
    dialog.setAttribute("aria-labelledby", "panel-title");
    dialog.showModal();
    dialog.scrollTop = 0;
}

async function copy(button, text) {
    const before = button.innerHTML;
    try {
        await navigator.clipboard.writeText(text);
        button.innerHTML = icon("check") + `<span class="sr">${t("已复制", "Copied")}</span>`;
        button.disabled = true;
        setTimeout(() => { button.disabled = false; button.innerHTML = before; }, 1800);
    } catch {
        window.prompt(t("请手动复制", "Copy manually"), text);
    }
}

function showSource(entry) {
    const model = entry.id.startsWith("gltf_shower-");
    const studyFile = features[entry.id] && entry.id + (entry.id === "filament" ? ".rs" : ".wgsl");
    const lab = entry.category === "Materials" ? "light-and-material" :
        entry.category === "Gaussian Splatting" ? "gaussian-anatomy" : "";
    modal(entry.title, `
        <p class="meta">${html(entry.topic)} &nbsp; / &nbsp; ${entry.web_supported ? "WebGPU" : "Native"}${entry.native_command && entry.web_supported ? " + Native" : ""}</p>
        ${!zh ? `<p>${html(entry.description)}</p>` : ""}
        <h3>${t("Rust 源码", "Rust source")}</h3>
        <a class="path" href="${html(entry.source_url || repository)}" target="_blank" rel="noreferrer">${html(entry.source_path)} ${icon("open")}</a>
        ${studyFile ? `<a class="path" href="${repository}/blob/main/demo_apps/studies/src/${studyFile}" target="_blank" rel="noreferrer">${studyFile} ${icon("open")}</a>` : ""}
        ${entry.native_command ? `<h3>${t("在本地运行", "Run locally")}</h3>
        <p>${t("在", "From the root of")} <a href="${repository}" target="_blank" rel="noreferrer">panxinmiao/myth</a> ${t("仓库根目录执行", "")}</p>
        <div class="command"><code>${html(entry.native_command)}</code><button id="copy" class="icon" aria-live="polite" ${label(t("复制命令", "Copy command"))}>${icon("copy")}</button></div>` : ""}
        ${model ? `<p>${t("模型从 Khronos 远程加载，需要联网。", "The Khronos model loads over the network.")} <a href="./credits.html#${entry.id}" target="_blank" rel="noreferrer">${t("模型署名", "Credits")} ↗</a></p>` : ""}
        ${entry.upload ? `<p>${t("打开后选择自己的文件", "Open your own file")} · ${entry.upload}</p>` : ""}
        ${entry.upload || entry.id === "gaussian_splatting_viewer" ? `<p>${t("预览使用 paul 的 Apartment Pool，示例不含该模型。", "Preview rendered with Apartment Pool by paul. Model not included.")} <a href="./credits.html#pool" target="_blank" rel="noreferrer">${t("素材署名","Credits")} ↗</a></p>` : ""}
        ${lab ? `<a class="related" href="${home}labs/#${lab}">${t("进入图形实验室", "Explore in Labs")} →</a>` : ""}`);
    $("#copy")?.addEventListener("click", event => copy(event.currentTarget, entry.native_command));
}

function featureStrip(entries) {
    const slides = Object.keys(features).map(id => entries.find(e => e.id === id)).filter(Boolean);
    const stage = $("#stage");
    if (!slides.length) return;
    let pos = 0;
    const count = n => String(n).padStart(2, "0");
    stage.innerHTML = `<div id="slide" aria-live="polite"></div>
        <div class="pager" ${slides.length === 1 ? "hidden" : ""}>
            <span><b></b> &nbsp;/&nbsp; ${count(slides.length)}</span>
            <button class="circle" id="prev" ${label(t("上一幅", "Previous work"))}>${icon("prev")}</button>
            <button class="circle" id="next" ${label(t("下一幅", "Next work"))}>${icon("next")}</button>
        </div>`;
    function show(step) {
        pos = (pos + slides.length + step) % slides.length;
        const entry = slides[pos];
        $(".pager b").textContent = count(pos + 1);
        $("#slide").innerHTML = `
            <img class="art" src="./art/${entry.id}.webp" fetchpriority="high" alt="">
            <div class="caption">
                <p class="kicker">Lightborne <i></i> ${t(...features[entry.id])}</p>
                <h2>${html(entry.title)}</h2>
                <div class="actions">
                    <a class="launch" href="${href({ example: entry.id })}">${icon("play")} ${t("进入场景", "Open scene")}</a>
                    <button class="text" data-source="${entry.id}" ${label(source)}>${icon("code")} ${t("源码", "Source")}</button>
                </div>
            </div>`;
    }
    $("#prev").onclick = () => show(-1);
    $("#next").onclick = () => show(1);
    show(0);
}

function catalog(entries, groups) {
    let topic = groups.find(name => topicID(name) === params.get("topic"));
    const list = params.get("view") === "list";
    host.innerHTML = `
        <header class="mast">
            <a href="${home}" class="brand"><img src="./mark.svg" width="38" height="38" alt="">Myth</a>
            <h1>Gallery</h1>
            <nav>
                <a href="${home}labs/">Labs</a>
                <a href="${home}docs/">${t("文档", "Docs")}</a>
                <a href="${repository}" target="_blank" rel="noreferrer">GitHub ${icon("open")}</a>
                <a hreflang="${t("en","zh")}" href="${href({ lang: t("en","zh") })}" id="lang">${t("EN", "中文")}</a>
            </nav>
        </header>
        <section id="stage" aria-label="${t("精选作品", "Featured scenes")}"></section>
        <section class="library">
            <div class="tools">
                <h2>${t("示例库", "Examples")} <span id="count" role="status"></span></h2>
                ${search("query")}
                <div class="modes">
                    <button class="icon" id="grid" ${label(t("网格", "Grid view"))}>${icon("grid")}</button>
                    <button class="icon" id="list" ${label(t("列表", "List view"))}>${icon("list")}</button>
                </div>
            </div>
            <nav class="filters" aria-label="${t("按技术筛选", "Filter by topic")}">
                ${[null, ...groups].map(name => `<button>${name ? html(topics[name] ? t(...topics[name]) : name) : t("全部", "All")}</button>`).join("")}
            </nav>
            <div class="cards" id="results"></div>
            <div class="empty" hidden><p>${t("没有找到符合条件的示例", "No matching examples")}</p>
                <button class="text" id="reset">${t("清除筛选", "Clear filters")} ${icon("close")}</button></div>
        </section>
        <footer><a href="${home}">Myth Engine ↗</a><a href="./credits.html">${t("素材与署名", "Asset credits")} ↗</a></footer>`;
    const input = $("#query");
    const anchor = url.hash;
    url.hash = "";
    input.value = params.get("q") || "";
    const filters = [...document.querySelectorAll(".filters button")];
    const results = $("#results");
    function mode(compact) {
        results.classList.toggle("list", compact);
        $("#list").setAttribute("aria-pressed", compact);
        $("#grid").setAttribute("aria-pressed", !compact);
        render();
    }
    function render() {
        const compact = results.classList.contains("list");
        url.search = route({topic: topic && topicID(topic), q: input.value, view: compact && "list", example: null});
        history.replaceState(null, "", url);
        $("#lang").href = route({lang: t("en","zh")});
        const items = find(entries.filter(entry => !topic || entry.category === topic), input.value);
        filters.forEach((b, i) => b.setAttribute("aria-pressed", (groups[i-1] || undefined) === topic));
        const stage = $("#stage");
        stage.hidden = !!topic || !!input.value || compact;
        if (!stage.hidden && !stage.firstChild) featureStrip(entries);
        $("#count").textContent = items.length;
        $(".empty").hidden = !!items.length;
        results.innerHTML = items.map(entry => `
            <article id="item-${entry.id}">
                <a class="card" href="${href({example:entry.id})}">
                    <div class="thumb">${picture(entry)}<span class="play">${icon("play")}</span></div>
                    <div class="info">
                        <h3>${html(entry.title)}</h3>
                        <span>${html(entry.topic)}${entry.upload ? t(" · 导入文件", " · Import file") : ""}${!entry.web_supported ? " · Native" : ""}</span>
                    </div>
                    <code>${html(entry.source_path)}</code>
                </a>
                <button class="icon" data-source="${entry.id}" ${label(source+" · "+entry.title)}>${icon("code")}</button>
            </article>`).join("");
    }
    filters.forEach((button, i) => button.onclick = () => {
        topic = groups[i-1];
        render();
        button.scrollIntoView({block:"nearest", inline:"nearest"});
    });
    $("#grid").onclick = () => mode(false);
    $("#list").onclick = () => mode(true);
    $("#reset").onclick = () => { topic = undefined; input.value = ""; render(); input.focus(); };
    input.oninput = render;
    document.addEventListener("keydown", event => {
        if (dialog.open || event.ctrlKey || event.metaKey || event.altKey) return;
        if (event.key === "/" && event.target !== input) {
            event.preventDefault();
            input.focus();
            input.select();
        }
    });
    mode(list);
    const active = $(".filters [aria-pressed=true]");
    if (topic) $(".filters").scrollLeft = active.offsetLeft - $(".filters").offsetLeft;
    if (anchor.startsWith("#item-")) {
        const target = document.getElementById(anchor.slice(1));
        target?.scrollIntoView({block:"center"});
        target?.querySelector("a")?.focus({preventScroll:true});
    }
}

function choose(entries, current) {
    modal(t("切换示例", "Switch example"), `${search("jump")}<nav id="nav-menu"></nav>`);
    const input = $("#jump");
    const menu = $("#nav-menu");
    input.oninput = () => {
        const matches = find(entries, input.value);
        menu.innerHTML = matches.map(entry => `
            <a data-id="${entry.id}" href="${href({ example: entry.id })}" ${current === entry ? 'aria-current="page"' : ""}>
                ${picture(entry)}<span>${html(entry.title)}<small>${html(entry.topic)}</small></span>
            </a>`).join("") || `<p>${t("没有找到示例", "No matching examples")}</p>`;
        menu.scrollTop = 0;
    };
    input.oninput();
    input.focus();
    input.onkeydown = event => {
        if (event.key === "Enter" && !event.isComposing) menu.querySelector("a")?.click();
    };
}

async function player(entry, entries) {
    document.title = entry.title + " · Myth Gallery";
    const controls = (zh && hints[entry.id]) || entry.instructions;
    const target = entry.type === "standalone" ? entry.url + (zh && features[entry.id] ? "&lang=zh" : "") : `./viewer.html?example=${encodeURIComponent(entry.id)}`;
    const back = href({example:null}) || "./";
    const toggle = t("沉浸模式", "Hide toolbar");
    const restore = t("显示工具栏", "Show toolbar");
    const standalone = t("独立窗口打开", "Open standalone");
    host.className = "player";
    host.innerHTML = `
        <header class="bar">
            <a class="back" href="${back}#item-${entry.id}" ${label(browse)}>${icon("prev")}<span>Gallery</span></a>
            <button id="choose" ${label(t("切换示例", "Switch example"))}><span>${html(entry.title)}</span>${icon("down")}</button>
            <div class="bar-tools">
                ${controls ? `<button id="controls" class="icon" ${label(t("操作说明","Controls"))}>${icon("controls")}</button>` : ""}
                <button class="icon" id="share" aria-live="polite" ${label(t("复制场景链接","Copy scene link"))}>${icon("link")}</button>
                <a id="btn-standalone" hidden target="_blank" rel="noreferrer" href="${html(target)}" class="icon" ${label(standalone)}>${icon("open")}</a>
                <button class="text" data-source="${entry.id}" ${label(source)}>${icon("code")} <span>${t("源码与运行", "Source & run")}</span></button>
                <button class="icon" id="expand" hidden ${label(toggle)}>${icon("expand")}</button>
            </div>
        </header>
        <div id="runtime-status-bar" role="status">${t("正在检查 WebGPU…", "Checking WebGPU…")}</div>
        <button class="circle" id="restore" hidden ${label(restore)}>${icon("restore")}</button>`;
    $("#choose").onclick = () => choose(entries, entry);
    $("#share").onclick = event => {
        const share = new URL(location.pathname, location.href);
        share.searchParams.set("example", entry.id);
        share.searchParams.set("lang", t("zh","en"));
        copy(event.currentTarget, share.href);
    };
    if (controls) $("#controls").onclick = () => modal(t("操作说明", "Controls"), `<p class="controls">${html(controls)}</p>`);
    const status = $("#runtime-status-bar");
    const support = entry.web_supported && await checkWebGpuSupport();
    status.textContent = "";
    if (!support?.ok) {
        const explanation = support ? t("浏览器未能启动 WebGPU。请检查硬件加速设置，并通过 HTTPS 或 localhost 访问。", webGpuReasonText(support.reason) + " Check hardware acceleration and use HTTPS or localhost.") :
            entry.note || t("此示例仅支持本地运行。", "This example runs on desktop only.");
        host.insertAdjacentHTML("beforeend", `
            <section class="blocked">
                ${picture(entry)}
                <div><small>${support ? t("需要 WebGPU", "WebGPU required") : t("仅限本地", "Native only")}</small>
                    <h1>${html(entry.title)}</h1><p>${html(explanation)}</p>
                    <button class="launch" data-source="${entry.id}">${icon("code")} ${source}</button>
                    ${support ? `<a target="_blank" rel="noreferrer" href="${WEBGPU_BROWSER_SUPPORT_URL}">${t("浏览器支持", "Browser support")} ↗</a>` : ""}
                </div>
            </section>`);
        return;
    }

    const frame = document.createElement("iframe");
    frame.id = "viewer-frame";
    frame.title = entry.title;
    frame.allowFullscreen = true;
    const bar = $(".bar");
    const exit = $("#restore");
    // Only hide the opt-in HTML controls. Canvas UI and loading/error states
    // remain owned by the example.
    let sceneStyle;
    function immerse(active) {
        if (sceneStyle) sceneStyle.disabled = !active;
        bar.hidden = active;
        exit.hidden = !active;
        if (active) frame.focus();
        else $("#expand").focus();
    }
    $("#expand").hidden = $("#btn-standalone").hidden = false;
    $("#expand").onclick = () => immerse(true);
    exit.onclick = () => immerse(false);
    function onKey(event) {
        if (event.key === "Escape" && bar.hidden) immerse(false);
    }
    window.addEventListener("keydown", onKey);
    frame.onload = () => {
        // Listen inside the same-origin canvas without reserving a scene shortcut.
        const doc = frame.contentDocument;
        if (!doc) return;
        doc.addEventListener("keydown", onKey, true);
        if (doc.querySelector(".scene-ui")) {
            sceneStyle = doc.createElement("style");
            sceneStyle.textContent = ".scene-ui { display: none !important; }";
            doc.head.append(sceneStyle);
            sceneStyle.disabled = !bar.hidden;
        }
    };
    window.addEventListener("message", ({ source, origin, data }) => {
        if (source !== frame.contentWindow || origin !== location.origin || data?.channel !== GALLERY_CHANNEL) return;
        if (data.state === "status_update") status.textContent = data.text || "";
        if (data.state === "mounted" || data.state === "error") status.textContent = "";
    });
    frame.src = target;
    host.append(frame);
}

async function init() {
    const manifest = await fetchManifest("./examples.json");
    const groups = manifest.map(g => g.category);
    const order = new Set([...Object.keys(topics), ...groups]);
    const sorted = [...order].filter(name => groups.includes(name));
    const items = manifest.flatMap(({category, items}) => items.map(item => {
        const names = topics[category] || [category, category];
        const topic = t(...names);
        const title = zh && titles[item.id] || item.name;
        const key = normalize([item.id, item.name, titles[item.id], item.description, item.source_path,
            ...names, category, ...(features[item.id] || []),
            category === "Gaussian Splatting" ? "高斯泼溅 高斯溅射" : "",
            item.id.startsWith("custom_material") ? "自定义材质 WGSL" : "",
        ].join(" "));
        const priority = highlights.indexOf(item.id);
        const upload = item.id === "gaussian_reveal_gallery" ? "PLY / NPZ / SPZ / SOG / MGS" :
            item.id === "gaussian_lod_streaming" ? "MGS" : "";
        return {...item, upload, topic, category, key, title, rank: priority < 0 ? highlights.length + sorted.indexOf(category) : priority};
    })).sort((a,b) => a.rank - b.rank);
    const entry = items.find(item => item.id === params.get("example"));
    document.addEventListener("click", event => {
        const btn = event.target.closest("[data-source]");
        if (btn) showSource(items.find(item => item.id === btn.dataset.source));
        if (event.target === dialog || event.target.closest("[data-close]")) dialog.close();
    });
    if (entry) await player(entry, items);
    else catalog(items, sorted);
    host.removeAttribute("aria-busy");
}

init().catch(error => {
    console.error(error);
    host.innerHTML = `<div class="empty"><p>${t("示例库加载失败", "Could not load the gallery")}</p>
        <a href="">${t("重试", "Try again")}</a> · <a href="${repository}">GitHub ↗</a></div>`;
});
