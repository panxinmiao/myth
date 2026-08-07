#!/usr/bin/env node

import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { mkdtemp, rm, stat } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { createMgsHost } from "../src/app.mjs";

const MUTATION_HEADERS = { "X-Myth-MGS-Host": "1" };

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const engineRoot = path.resolve(scriptDir, "..", "..", "..");
const fixturePath = path.resolve(
    process.argv[2] ||
        path.join(
            path.dirname(engineRoot),
            "myth-gaussian-toolchain",
            "tests",
            "fixtures",
            "mgs-1.0-fc",
            "scene.mgs",
        ),
);
const temporaryRoot = await mkdtemp(path.join(os.tmpdir(), "myth-mgs-host-production-smoke-"));
let host;

try {
    const metadata = await stat(fixturePath);
    const digest = await hashFile(fixturePath);
    host = await createMgsHost({
        engineRoot,
        dataRoot: path.join(temporaryRoot, "data"),
        viewerRoot: path.join(engineRoot, "dist", "gallery"),
        maxUploadBytes: metadata.size + 1,
    });
    const address = await host.listen({ port: 0 });
    const baseUrl = `http://127.0.0.1:${address.port}`;

    const healthPayload = await requireJson(await fetch(`${baseUrl}/healthz`));
    if (!healthPayload.viewerReady) {
        throw new Error("Viewer bundle is missing; run npm run host:build first");
    }
    const viewerResponse = await fetch(
        `${baseUrl}/viewer/viewer.html?example=gaussian_splatting_viewer`,
    );
    if (!viewerResponse.ok || !(await viewerResponse.text()).includes("myth-canvas")) {
        throw new Error("Built Viewer shell was not served through /viewer/");
    }

    const sceneResponse = await fetch(`${baseUrl}/api/scenes`, {
        method: "POST",
        headers: { ...MUTATION_HEADERS, "Content-Type": "application/json" },
        body: JSON.stringify({ title: "Production adapter smoke" }),
    });
    const scenePayload = await requireJson(sceneResponse);

    const uploadResponse = await fetch(
        `${baseUrl}/api/scenes/${scenePayload.scene.id}/revisions?name=${encodeURIComponent(path.basename(fixturePath))}`,
        {
            method: "POST",
            headers: {
                ...MUTATION_HEADERS,
                "Content-Type": "application/octet-stream",
                "Content-Length": String(metadata.size),
                "X-Content-SHA256": digest,
            },
            body: createReadStream(fixturePath),
            duplex: "half",
        },
    );
    const uploadPayload = await requireJson(uploadResponse);

    const publishResponse = await fetch(`${baseUrl}/api/scenes/${scenePayload.scene.id}/publish`, {
        method: "POST",
        headers: { ...MUTATION_HEADERS, "Content-Type": "application/json" },
        body: JSON.stringify({ revisionId: uploadPayload.revision.id }),
    });
    await requireJson(publishResponse);

    const rangeResponse = await fetch(`${baseUrl}${uploadPayload.revision.contentPath}`, {
        headers: { Range: "bytes=0-63" },
    });
    if (rangeResponse.status !== 206 || (await rangeResponse.arrayBuffer()).byteLength !== 64) {
        throw new Error("Published object did not return the expected 64-byte Range");
    }

    process.stdout.write(
        `Production smoke passed: ${metadata.size} bytes, sha256:${digest}, ` +
            `${uploadPayload.revision.validation.adapter} ${uploadPayload.revision.validation.mode}\n`,
    );
} finally {
    if (host) await host.close().catch(() => undefined);
    await rm(temporaryRoot, { recursive: true, force: true });
}

async function hashFile(filePath) {
    const digest = createHash("sha256");
    for await (const chunk of createReadStream(filePath)) digest.update(chunk);
    return digest.digest("hex");
}

async function requireJson(response) {
    const text = await response.text();
    const body = text ? JSON.parse(text) : {};
    if (!response.ok) {
        throw new Error(`${body.error?.code || response.status}: ${body.error?.message || text}`);
    }
    return body;
}
