import { Sha256 } from "./sha256.js";

const MUTATION_HEADERS = { "X-Myth-MGS-Host": "1" };

const managementView = document.getElementById("management-view");
const publicView = document.getElementById("public-view");
const runtimeState = document.getElementById("runtime-state");
const previewDialog = document.getElementById("preview-dialog");
const previewFrame = document.getElementById("preview-frame");
const previewTitle = document.getElementById("preview-title");

const publicSlug = /^\/s\/([a-z0-9-]+)$/u.exec(window.location.pathname)?.[1];

if (publicSlug) {
    initPublicScene(publicSlug).catch(showFatalError);
} else {
    initManagement().catch(showFatalError);
}

async function initManagement() {
    managementView.classList.remove("hidden");
    const form = document.getElementById("upload-form");
    const refreshButton = document.getElementById("refresh-button");
    const closeButton = document.getElementById("preview-close");

    form.addEventListener("submit", handleUpload);
    refreshButton.addEventListener("click", () => refreshScenes().catch(showFatalError));
    closeButton.addEventListener("click", closePreview);
    previewDialog.addEventListener("close", () => {
        previewFrame.src = "about:blank";
    });

    await Promise.all([checkHealth(), refreshScenes()]);
}

async function initPublicScene(slug) {
    publicView.classList.remove("hidden");
    await checkHealth();
    try {
        const { scene } = await api(`/api/public/scenes/${encodeURIComponent(slug)}`);
        document.title = `${scene.title} · Myth`;
        document.getElementById("public-title").textContent = scene.title;
        document.getElementById("public-frame").src = viewerUrl(scene.revision.contentPath);
    } catch (error) {
        document.getElementById("public-title").textContent = "Scene unavailable";
        const panel = document.getElementById("public-error");
        panel.textContent = error.message;
        panel.classList.remove("hidden");
    }
}

async function checkHealth() {
    try {
        const status = await api("/healthz");
        runtimeState.textContent = status.viewerReady
            ? "Viewer bundle ready"
            : "Viewer bundle missing · run npm run host:build";
        runtimeState.classList.toggle("warning", !status.viewerReady);
    } catch {
        runtimeState.textContent = "Control plane unavailable";
        runtimeState.classList.add("warning");
    }
}

async function handleUpload(event) {
    event.preventDefault();
    const titleInput = document.getElementById("scene-title");
    const fileInput = document.getElementById("mgs-file");
    const button = document.getElementById("upload-button");
    const status = document.getElementById("upload-status");
    const file = fileInput.files?.[0];
    if (!file) return;

    button.disabled = true;
    try {
        status.textContent = "Creating draft scene…";
        const { scene } = await api("/api/scenes", {
            method: "POST",
            headers: { ...MUTATION_HEADERS, "Content-Type": "application/json" },
            body: JSON.stringify({ title: titleInput.value }),
        });

        status.textContent = `Hashing ${formatBytes(file.size)} locally…`;
        const sha256 = await sha256File(file, (complete, total) => {
            status.textContent = `Hashing locally… ${formatPercent(complete, total)}`;
        });

        status.textContent = "Uploading exact bytes, then running full-decode validation…";
        const result = await api(
            `/api/scenes/${encodeURIComponent(scene.id)}/revisions?name=${encodeURIComponent(file.name)}`,
            {
                method: "POST",
                headers: {
                    ...MUTATION_HEADERS,
                    "Content-Type": "application/octet-stream",
                    "X-Content-SHA256": sha256,
                },
                body: file,
            },
        );
        status.textContent = `Revision staged · ${shortHash(result.revision.object.sha256)} · ${formatBytes(result.revision.object.byteLength)}`;
        form.reset();
        await refreshScenes();
    } catch (error) {
        status.textContent = `${error.code || "UPLOAD_FAILED"}: ${error.message}`;
        status.classList.add("error");
    } finally {
        button.disabled = false;
    }
}

async function refreshScenes() {
    const { scenes } = await api("/api/scenes");
    const list = document.getElementById("scene-list");
    const empty = document.getElementById("empty-state");
    const template = document.getElementById("scene-template");
    list.replaceChildren();
    empty.classList.toggle("hidden", scenes.length !== 0);

    for (const scene of scenes) {
        const card = template.content.firstElementChild.cloneNode(true);
        card.querySelector(".scene-state").textContent = scene.state;
        card.querySelector(".scene-state").dataset.state = scene.state;
        card.querySelector(".scene-title").textContent = scene.title;
        card.querySelector(".scene-slug").textContent = scene.slug;

        const actions = card.querySelector(".scene-actions");
        if (scene.currentRevisionId) {
            actions.append(
                actionButton("Open", () => window.open(scene.scenePath, "_blank", "noopener")),
                actionButton("Copy link", () => copyUrl(scene.scenePath), "secondary"),
            );
        }

        const revisions = [...scene.revisions].reverse();
        const revisionList = card.querySelector(".revision-list");
        if (revisions.length === 0) {
            const emptyRevision = document.createElement("p");
            emptyRevision.className = "muted";
            emptyRevision.textContent = "Draft has no revisions.";
            revisionList.append(emptyRevision);
        }
        for (const revision of revisions) {
            revisionList.append(renderRevision(scene, revision));
        }
        list.append(card);
    }
}

function renderRevision(scene, revision) {
    const row = document.createElement("div");
    row.className = "revision-row";
    const detail = document.createElement("div");
    const state = document.createElement("span");
    state.className = "revision-state";
    state.dataset.state = revision.state;
    state.textContent = revision.state;
    detail.append(state);

    const identity = document.createElement("span");
    identity.className = "revision-identity";
    identity.textContent = revision.object
        ? `${shortHash(revision.object.sha256)} · ${formatBytes(revision.object.byteLength)}`
        : revision.failure?.code || revision.originalName;
    detail.append(identity);
    if (revision.failure?.message) {
        const failure = document.createElement("small");
        failure.className = "failure";
        failure.textContent = revision.failure.message;
        detail.append(failure);
    }
    row.append(detail);

    const actions = document.createElement("div");
    actions.className = "revision-actions";
    if (revision.contentPath) {
        actions.append(actionButton("Preview", () => openPreview(scene.title, revision.contentPath), "secondary"));
    }
    if (revision.state === "staged" || revision.state === "published") {
        const isCurrent = scene.currentRevisionId === revision.id;
        const publish = actionButton(isCurrent ? "Current" : "Publish", async () => {
            publish.disabled = true;
            try {
                await api(`/api/scenes/${encodeURIComponent(scene.id)}/publish`, {
                    method: "POST",
                    headers: { ...MUTATION_HEADERS, "Content-Type": "application/json" },
                    body: JSON.stringify({ revisionId: revision.id }),
                });
                await refreshScenes();
            } catch (error) {
                window.alert(error.message);
                publish.disabled = false;
            }
        });
        publish.disabled = isCurrent;
        actions.append(publish);
    }
    row.append(actions);
    return row;
}

function actionButton(label, action, className = "") {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    if (className) button.className = className;
    button.addEventListener("click", action);
    return button;
}

function openPreview(title, contentPath) {
    previewTitle.textContent = title;
    previewFrame.src = viewerUrl(contentPath);
    previewDialog.showModal();
}

function closePreview() {
    previewDialog.close();
}

function viewerUrl(contentPath) {
    const contentUrl = new URL(contentPath, window.location.origin).href;
    return `/viewer/viewer.html?example=gaussian_splatting_viewer#content=${encodeURIComponent(contentUrl)}`;
}

async function copyUrl(path) {
    const url = new URL(path, window.location.origin).href;
    await navigator.clipboard.writeText(url);
}

async function api(url, options) {
    const response = await fetch(url, options);
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
        const error = new Error(payload.error?.message || `Request failed with HTTP ${response.status}`);
        error.code = payload.error?.code;
        throw error;
    }
    return payload;
}

async function sha256File(file, onProgress) {
    const sha = new Sha256();
    const reader = file.stream().getReader();
    let complete = 0;
    for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        sha.update(value);
        complete += value.byteLength;
        onProgress?.(complete, file.size);
        await new Promise((resolve) => window.setTimeout(resolve, 0));
    }
    return sha.hex();
}

function shortHash(value) {
    return `sha256:${value.slice(0, 12)}`;
}

function formatBytes(value) {
    const units = ["B", "KiB", "MiB", "GiB"];
    let amount = value;
    let unit = 0;
    while (amount >= 1024 && unit < units.length - 1) {
        amount /= 1024;
        unit += 1;
    }
    return `${amount.toFixed(unit === 0 ? 0 : 2)} ${units[unit]}`;
}

function formatPercent(value, total) {
    return total > 0 ? `${Math.floor((value / total) * 100)}%` : "0%";
}

function showFatalError(error) {
    runtimeState.textContent = error.message;
    runtimeState.classList.add("warning");
    console.error(error);
}
