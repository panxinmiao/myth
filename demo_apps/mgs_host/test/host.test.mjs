import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, readdir, rm, stat, writeFile } from "node:fs/promises";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { PassThrough } from "node:stream";
import test from "node:test";

import { createMgsHost } from "../src/app.mjs";
import { parseSingleRange, resolveStaticPath, serveImmutableObject } from "../src/http-utils.mjs";
import { isLoopbackAddress, requireLoopbackPeer } from "../src/network-security.mjs";
import { createProductionValidator, validatorInternals } from "../src/validator.mjs";
import { Sha256 } from "../web/sha256.js";

const MUTATION_HEADERS = { "X-Myth-MGS-Host": "1" };

test("incremental browser SHA-256 matches standard vectors and arbitrary chunks", () => {
    const vectors = [
        Buffer.alloc(0),
        Buffer.from("abc"),
        Buffer.from("The quick brown fox jumps over the lazy dog"),
        Buffer.alloc(65_537, 0xa5),
    ];
    for (const vector of vectors) {
        const digest = new Sha256();
        for (let offset = 0; offset < vector.byteLength; offset += 37) {
            digest.update(vector.subarray(offset, Math.min(vector.byteLength, offset + 37)));
        }
        assert.equal(digest.hex(), sha256(vector));
    }
});

test("single byte Range parsing accepts bounded forms and rejects ambiguity", () => {
    assert.deepEqual(parseSingleRange("bytes=2-5", 10), { start: 2, end: 5, length: 4 });
    assert.deepEqual(parseSingleRange("bytes=7-", 10), { start: 7, end: 9, length: 3 });
    assert.deepEqual(parseSingleRange("bytes=-3", 10), { start: 7, end: 9, length: 3 });
    assert.deepEqual(parseSingleRange("bytes=8-99", 10), { start: 8, end: 9, length: 2 });
    assert.equal(parseSingleRange("bytes=10-", 10), null);
    assert.equal(parseSingleRange("bytes=1-2,4-5", 10), null);
    assert.equal(parseSingleRange("items=1-2", 10), null);
});

test("static path resolution stays inside its configured root", async () => {
    const root = path.resolve("viewer-root");
    assert.equal(resolveStaticPath(root, "wasm/app.js"), path.join(root, "wasm", "app.js"));
    assert.throws(() => resolveStaticPath(root, "../secret"), /outside/u);
    assert.throws(() => resolveStaticPath(root, "..%2Fsecret"), /outside/u);
    assert.throws(() => resolveStaticPath(root, "%2e%2e%5csecret"), /outside/u);
});

test("loopback checks cover the full IPv4 range and IPv4-mapped peers", () => {
    assert.equal(isLoopbackAddress("127.0.0.1"), true);
    assert.equal(isLoopbackAddress("127.42.7.9"), true);
    assert.equal(isLoopbackAddress("::1"), true);
    assert.equal(isLoopbackAddress("::ffff:127.0.0.1"), true);
    assert.equal(isLoopbackAddress("0.0.0.0"), false);
    assert.equal(isLoopbackAddress("192.0.2.1"), false);
    assert.throws(() => requireLoopbackPeer("192.0.2.1"), (error) => {
        assert.equal(error.code, "LOOPBACK_PEER_REQUIRED");
        return true;
    });
});

test("immutable delivery awaits and reports source stream failures", async () => {
    const response = new PassThrough();
    response.writeHead = () => response;
    response.resume();
    await assert.rejects(
        serveImmutableObject(
            { method: "GET", headers: {} },
            response,
            { path: path.resolve("missing-object.mgs"), byteLength: 12 },
            "a".repeat(64),
        ),
        (error) => error?.code === "ENOENT",
    );
});

test("missing production validator reports an executable recovery command", async () => {
    const validate = createProductionValidator({
        engineRoot: path.resolve("engine"),
        executable: path.resolve("definitely-missing", "myth-3dgs"),
    });
    await assert.rejects(validate(path.resolve("fixture.mgs")), (error) => {
        assert.equal(error.code, "VALIDATOR_UNAVAILABLE");
        assert.match(error.message, /cargo build --release -p myth-3dgs/u);
        assert.match(error.message, /MYTH_3DGS_BIN/u);
        return true;
    });
});

test("validator timeout and cancellation resolve only after the child has closed", async (t) => {
    const root = await mkdtemp(path.join(os.tmpdir(), "myth-mgs-validator-timeout-"));
    t.after(() => rm(root, { recursive: true, force: true }));
    const scriptPath = path.join(root, "validator-stub.mjs");
    const pidPath = path.join(root, "validator.pid");
    await writeFile(
        scriptPath,
        [
            'import { writeFileSync } from "node:fs";',
            "writeFileSync(process.argv[2], String(process.pid));",
            "setInterval(() => undefined, 1_000);",
        ].join("\n"),
    );

    await assert.rejects(
        validatorInternals.runValidator(
            process.execPath,
            path.join(root, "fixture.mgs"),
            500,
            root,
            { prefixArguments: [scriptPath, pidPath] },
        ),
        (error) => error?.code === "VALIDATION_TIMEOUT",
    );
    const pid = Number(await readFile(pidPath, "utf8"));
    assert.equal(processIsAlive(pid), false);

    const cancelledPidPath = path.join(root, "cancelled-validator.pid");
    const controller = new AbortController();
    const cancelled = validatorInternals.runValidator(
        process.execPath,
        path.join(root, "cancelled-fixture.mgs"),
        10_000,
        root,
        {
            signal: controller.signal,
            prefixArguments: [scriptPath, cancelledPidPath],
        },
    );
    const cancelledPid = Number(await waitForFile(cancelledPidPath));
    controller.abort();
    await assert.rejects(cancelled, (error) => error?.code === "VALIDATION_ABORTED");
    assert.equal(processIsAlive(cancelledPid), false);
});

test("local host closes upload, immutable object, staging, publication, and restart", async (t) => {
    const fixture = await createFixture(t);
    const validationCalls = [];
    const validate = async (filePath) => {
        const bytes = await readFile(filePath);
        validationCalls.push(bytes);
        return {
            adapter: "test-validator",
            mode: "full-decode",
            command: "mgs validate <upload> --decode",
            summary: "fixture accepted",
            validatedAt: new Date().toISOString(),
        };
    };
    let host = await createMgsHost({
        engineRoot: fixture.engineRoot,
        dataRoot: fixture.dataRoot,
        viewerRoot: fixture.viewerRoot,
        maxUploadBytes: 1024 * 1024,
        validate,
        logger: silentLogger,
    });
    let address = await host.listen({ port: 0 });
    let baseUrl = `http://127.0.0.1:${address.port}`;
    t.after(async () => {
        if (host) await host.close().catch(() => undefined);
    });

    const health = await jsonFetch(`${baseUrl}/healthz`);
    assert.equal(health.status, 200);
    assert.equal(health.body.viewerReady, true);

    const created = await jsonFetch(`${baseUrl}/api/scenes`, {
        method: "POST",
        headers: { ...MUTATION_HEADERS, "Content-Type": "application/json" },
        body: JSON.stringify({ title: "Hotel Old Mill" }),
    });
    assert.equal(created.status, 201);
    assert.equal(created.body.scene.state, "draft");
    assert.equal(created.body.scene.slug, "hotel-old-mill");
    const sceneId = created.body.scene.id;

    const bytes = Buffer.from("packed-mgs-test-payload:0123456789", "utf8");
    const digest = sha256(bytes);
    const uploaded = await jsonFetch(
        `${baseUrl}/api/scenes/${sceneId}/revisions?name=hotel.mgs`,
        {
            method: "POST",
            headers: {
                ...MUTATION_HEADERS,
                "Content-Type": "application/octet-stream",
                "X-Content-SHA256": digest,
            },
            body: bytes,
        },
    );
    assert.equal(uploaded.status, 201);
    assert.equal(uploaded.body.revision.state, "staged");
    assert.equal(uploaded.body.revision.object.sha256, digest);
    assert.deepEqual(validationCalls, [bytes]);
    const revisionId = uploaded.body.revision.id;
    const objectUrl = `${baseUrl}${uploaded.body.revision.contentPath}`;

    const head = await fetch(objectUrl, { method: "HEAD" });
    assert.equal(head.status, 200);
    assert.equal(Number(head.headers.get("content-length")), bytes.byteLength);
    assert.equal(head.headers.get("accept-ranges"), "bytes");
    assert.equal(head.headers.get("cache-control"), "public, max-age=31536000, immutable");
    assert.equal(head.headers.get("etag"), `"sha256-${digest}"`);

    const partial = await fetch(objectUrl, { headers: { Range: "bytes=7-13" } });
    assert.equal(partial.status, 206);
    assert.equal(partial.headers.get("content-range"), `bytes 7-13/${bytes.byteLength}`);
    assert.deepEqual(Buffer.from(await partial.arrayBuffer()), bytes.subarray(7, 14));

    const suffix = await fetch(objectUrl, { headers: { Range: "bytes=-5" } });
    assert.equal(suffix.status, 206);
    assert.deepEqual(Buffer.from(await suffix.arrayBuffer()), bytes.subarray(-5));

    const unsatisfied = await fetch(objectUrl, { headers: { Range: "bytes=999-" } });
    assert.equal(unsatisfied.status, 416);
    assert.equal(unsatisfied.headers.get("content-range"), `bytes */${bytes.byteLength}`);

    const multipart = await fetch(objectUrl, { headers: { Range: "bytes=0-1,4-5" } });
    assert.equal(multipart.status, 200);
    assert.deepEqual(Buffer.from(await multipart.arrayBuffer()), bytes);

    const unsupportedUnit = await fetch(objectUrl, { headers: { Range: "items=0-1" } });
    assert.equal(unsupportedUnit.status, 200);

    const wrongIfRange = await fetch(objectUrl, {
        headers: { Range: "bytes=0-1", "If-Range": '"different"' },
    });
    assert.equal(wrongIfRange.status, 200);
    assert.deepEqual(Buffer.from(await wrongIfRange.arrayBuffer()), bytes);

    const notModified = await fetch(objectUrl, {
        headers: { "If-None-Match": `"unused", W/"sha256-${digest}"` },
    });
    assert.equal(notModified.status, 304);

    const published = await jsonFetch(`${baseUrl}/api/scenes/${sceneId}/publish`, {
        method: "POST",
        headers: { ...MUTATION_HEADERS, "Content-Type": "application/json" },
        body: JSON.stringify({ revisionId }),
    });
    assert.equal(published.status, 200);
    assert.equal(published.body.scene.currentRevisionId, revisionId);
    assert.equal(published.body.scene.state, "published");

    const publicScene = await jsonFetch(`${baseUrl}/api/public/scenes/hotel-old-mill`);
    assert.equal(publicScene.status, 200);
    assert.equal(publicScene.body.scene.revision.contentPath, `/objects/sha256/${digest}.mgs`);
    assert.equal(publicScene.body.scene.revision.originalName, undefined);
    assert.equal(publicScene.body.scene.revision.validation, undefined);
    const publicPage = await fetch(`${baseUrl}/s/hotel-old-mill`);
    assert.equal(publicPage.status, 200);
    assert.match(await publicPage.text(), /id="public-view"/u);

    const objectDescriptor = await host.objectStore.describe(digest);
    const beforeDedup = await stat(objectDescriptor.path, { bigint: true });
    const secondScene = await jsonFetch(`${baseUrl}/api/scenes`, {
        method: "POST",
        headers: { ...MUTATION_HEADERS, "Content-Type": "application/json" },
        body: JSON.stringify({ title: "Duplicate bytes" }),
    });
    const secondUpload = await jsonFetch(
        `${baseUrl}/api/scenes/${secondScene.body.scene.id}/revisions?name=duplicate.mgs`,
        {
            method: "POST",
            headers: { ...MUTATION_HEADERS, "X-Content-SHA256": digest },
            body: bytes,
        },
    );
    assert.equal(secondUpload.status, 201);
    const afterDedup = await stat(objectDescriptor.path, { bigint: true });
    assert.equal(afterDedup.ino, beforeDedup.ino);
    assert.equal(afterDedup.birthtimeNs, beforeDedup.birthtimeNs);

    await host.close();
    host = null;
    const restarted = await createMgsHost({
        engineRoot: fixture.engineRoot,
        dataRoot: fixture.dataRoot,
        viewerRoot: fixture.viewerRoot,
        validate,
        logger: silentLogger,
    });
    host = restarted;
    address = await host.listen({ port: 0 });
    baseUrl = `http://127.0.0.1:${address.port}`;
    const persisted = await jsonFetch(`${baseUrl}/api/public/scenes/hotel-old-mill`);
    assert.equal(persisted.status, 200);
    assert.equal(persisted.body.scene.revision.object.sha256, digest);
});

test("upload boundary rejects missing hashes, wrong hashes, and oversized bodies", async (t) => {
    const fixture = await createFixture(t);
    const host = await createMgsHost({
        engineRoot: fixture.engineRoot,
        dataRoot: fixture.dataRoot,
        viewerRoot: fixture.viewerRoot,
        maxUploadBytes: 8,
        validate: async () => assert.fail("invalid uploads must not reach validation"),
        logger: silentLogger,
    });
    const address = await host.listen({ port: 0 });
    t.after(() => host.close());
    const baseUrl = `http://127.0.0.1:${address.port}`;
    const scene = await jsonFetch(`${baseUrl}/api/scenes`, {
        method: "POST",
        headers: { ...MUTATION_HEADERS, "Content-Type": "application/json" },
        body: JSON.stringify({ title: "Rejected uploads" }),
    });
    const uploadUrl = `${baseUrl}/api/scenes/${scene.body.scene.id}/revisions?name=scene.mgs`;

    const missingHash = await jsonFetch(uploadUrl, {
        method: "POST",
        headers: MUTATION_HEADERS,
        body: Buffer.from("small"),
    });
    assert.equal(missingHash.status, 400);
    assert.equal(missingHash.body.error.code, "CONTENT_SHA256_REQUIRED");

    const oversized = Buffer.from("ninebytes", "utf8");
    const tooLarge = await jsonFetch(uploadUrl, {
        method: "POST",
        headers: { ...MUTATION_HEADERS, "X-Content-SHA256": sha256(oversized) },
        body: oversized,
    });
    assert.equal(tooLarge.status, 413);
    assert.equal(tooLarge.body.error.code, "UPLOAD_TOO_LARGE");

    const validSize = Buffer.from("12345678", "utf8");
    const wrongHash = await jsonFetch(uploadUrl, {
        method: "POST",
        headers: { ...MUTATION_HEADERS, "X-Content-SHA256": "0".repeat(64) },
        body: validSize,
    });
    assert.equal(wrongHash.status, 422);
    assert.equal(wrongHash.body.error.code, "UPLOAD_HASH_MISMATCH");

    const catalog = await jsonFetch(`${baseUrl}/api/scenes/${scene.body.scene.id}`);
    assert.equal(catalog.body.scene.revisions.length, 1);
    assert.equal(catalog.body.scene.revisions[0].state, "rejected");
    assert.equal(catalog.body.scene.revisions[0].failure.code, "UPLOAD_HASH_MISMATCH");
});

test("one active upload and validation bounds quarantine and rejects concurrent work", async (t) => {
    const fixture = await createFixture(t);
    let releaseValidation;
    const validationRelease = new Promise((resolve) => {
        releaseValidation = resolve;
    });
    let announceValidation;
    const validationStarted = new Promise((resolve) => {
        announceValidation = resolve;
    });
    const host = await createMgsHost({
        engineRoot: fixture.engineRoot,
        dataRoot: fixture.dataRoot,
        viewerRoot: fixture.viewerRoot,
        validate: async () => {
            announceValidation();
            await validationRelease;
            return { adapter: "test", mode: "full-decode" };
        },
        logger: silentLogger,
    });
    const address = await host.listen({ port: 0 });
    t.after(() => host.close());
    const baseUrl = `http://127.0.0.1:${address.port}`;
    const firstScene = await createScene(baseUrl, "First concurrent scene");
    const secondScene = await createScene(baseUrl, "Second concurrent scene");
    const bytes = Buffer.from("one-active-upload", "utf8");
    const uploadOptions = {
        method: "POST",
        headers: { ...MUTATION_HEADERS, "X-Content-SHA256": sha256(bytes) },
        body: bytes,
    };

    const firstUpload = jsonFetch(
        `${baseUrl}/api/scenes/${firstScene.id}/revisions?name=first.mgs`,
        uploadOptions,
    );
    await validationStarted;
    assert.equal((await readdir(path.join(fixture.dataRoot, "quarantine"))).length, 1);

    const busy = await jsonFetch(
        `${baseUrl}/api/scenes/${secondScene.id}/revisions?name=second.mgs`,
        uploadOptions,
    );
    assert.equal(busy.status, 429);
    assert.equal(busy.body.error.code, "UPLOAD_BUSY");
    const untouched = await jsonFetch(`${baseUrl}/api/scenes/${secondScene.id}`);
    assert.equal(untouched.body.scene.revisions.length, 0);

    releaseValidation();
    assert.equal((await firstUpload).status, 201);
    assert.deepEqual(await readdir(path.join(fixture.dataRoot, "quarantine")), []);
});

test("data root has one writer and startup reconciles interrupted revisions", async (t) => {
    const fixture = await createFixture(t);
    let host = await createMgsHost({
        engineRoot: fixture.engineRoot,
        dataRoot: fixture.dataRoot,
        viewerRoot: fixture.viewerRoot,
        validate: async () => ({}),
        logger: silentLogger,
    });
    await host.listen({ port: 0 });
    t.after(async () => {
        if (host) await host.close().catch(() => undefined);
    });

    await assert.rejects(
        createMgsHost({
            engineRoot: fixture.engineRoot,
            dataRoot: fixture.dataRoot,
            viewerRoot: fixture.viewerRoot,
            validate: async () => ({}),
            logger: silentLogger,
        }),
        (error) => error?.code === "DATA_ROOT_IN_USE",
    );

    const scene = await host.catalog.createScene({ title: "Interrupted scene" });
    await host.catalog.beginRevision(scene.id, {
        originalName: "interrupted.mgs",
        expectedBytes: 4,
        expectedSha256: "a".repeat(64),
    });
    await writeFile(path.join(fixture.dataRoot, "quarantine", "interrupted.upload"), "test");
    await host.close();
    host = null;

    const stalePid = findUnusedPid();
    await writeFile(
        path.join(fixture.dataRoot, ".mgs-host-writer.lock"),
        `${JSON.stringify({ pid: stalePid, token: "stale-test-owner" })}\n`,
    );

    const restarted = await createMgsHost({
        engineRoot: fixture.engineRoot,
        dataRoot: fixture.dataRoot,
        viewerRoot: fixture.viewerRoot,
        validate: async () => ({}),
        logger: silentLogger,
    });
    host = restarted;
    await host.listen({ port: 0 });
    const recovered = await host.catalog.getScene(scene.id);
    assert.equal(recovered.revisions[0].state, "rejected");
    assert.equal(recovered.revisions[0].failure.code, "PROCESS_INTERRUPTED");
    assert.deepEqual(await readdir(path.join(fixture.dataRoot, "quarantine")), []);
});

test("loopback mode rejects foreign Host headers and traversal probes", async (t) => {
    const fixture = await createFixture(t);
    const host = await createMgsHost({
        engineRoot: fixture.engineRoot,
        dataRoot: fixture.dataRoot,
        viewerRoot: fixture.viewerRoot,
        validate: async () => ({}),
        logger: silentLogger,
    });
    await assert.rejects(host.listen({ host: "0.0.0.0", port: 0 }), /non-loopback address/u);
    const address = await host.listen({ port: 0 });
    t.after(() => host.close());

    const foreign = await rawRequest(address.port, "/healthz", {
        headers: { Host: "evil.example" },
    });
    assert.equal(foreign.status, 403);
    assert.equal(JSON.parse(foreign.body).error.code, "LOOPBACK_HOST_REQUIRED");

    const traversal = await rawRequest(address.port, "/viewer/..%2Fsecret.txt", {
        headers: { Host: `127.0.0.1:${address.port}` },
    });
    assert.equal(traversal.status, 400);
    assert.equal(JSON.parse(traversal.body).error.code, "INVALID_PATH");

    const mutationPath = "/api/scenes";
    const mutationBody = JSON.stringify({ title: "Cross-site draft" });
    const missingGuard = await rawRequest(address.port, mutationPath, {
        method: "POST",
        headers: {
            Host: `127.0.0.1:${address.port}`,
            "Content-Type": "text/plain",
            "Content-Length": Buffer.byteLength(mutationBody),
        },
        body: mutationBody,
    });
    assert.equal(missingGuard.status, 403);
    assert.equal(JSON.parse(missingGuard.body).error.code, "MUTATION_HEADER_REQUIRED");

    const crossOrigin = await rawRequest(address.port, mutationPath, {
        method: "POST",
        headers: {
            Host: `127.0.0.1:${address.port}`,
            Origin: "https://evil.example",
            "X-Myth-MGS-Host": "1",
            "Content-Type": "application/json",
            "Content-Length": Buffer.byteLength(mutationBody),
        },
        body: mutationBody,
    });
    assert.equal(crossOrigin.status, 403);
    assert.equal(JSON.parse(crossOrigin.body).error.code, "CROSS_ORIGIN_MUTATION");

    const wrongMediaType = await rawRequest(address.port, mutationPath, {
        method: "POST",
        headers: {
            Host: `127.0.0.1:${address.port}`,
            "X-Myth-MGS-Host": "1",
            "Content-Type": "text/plain",
            "Content-Length": Buffer.byteLength(mutationBody),
        },
        body: mutationBody,
    });
    assert.equal(wrongMediaType.status, 415);
    assert.equal(JSON.parse(wrongMediaType.body).error.code, "JSON_CONTENT_TYPE_REQUIRED");

    const sameOrigin = await rawRequest(address.port, mutationPath, {
        method: "POST",
        headers: {
            Host: `127.0.0.1:${address.port}`,
            Origin: `http://127.0.0.1:${address.port}`,
            "X-Myth-MGS-Host": "1",
            "Content-Type": "application/json; charset=utf-8",
            "Content-Length": Buffer.byteLength(mutationBody),
        },
        body: mutationBody,
    });
    assert.equal(sameOrigin.status, 201);
});

async function createFixture(t) {
    const root = await mkdtemp(path.join(os.tmpdir(), "myth-mgs-host-test-"));
    const engineRoot = path.join(root, "engine");
    const dataRoot = path.join(root, "data");
    const viewerRoot = path.join(root, "viewer");
    await mkdir(path.join(engineRoot, "demo_apps", "mgs_host", "web"), { recursive: true });
    await mkdir(viewerRoot, { recursive: true });
    const realWeb = path.resolve(import.meta.dirname, "..", "web");
    for (const name of ["index.html", "app.js", "sha256.js", "style.css"]) {
        await writeFile(
            path.join(engineRoot, "demo_apps", "mgs_host", "web", name),
            await readFile(path.join(realWeb, name)),
        );
    }
    await writeFile(path.join(viewerRoot, "viewer.html"), "<!doctype html><title>viewer</title>");
    t.after(() => rm(root, { recursive: true, force: true }));
    return { root, engineRoot, dataRoot, viewerRoot };
}

async function jsonFetch(url, options) {
    const response = await fetch(url, options);
    return { status: response.status, body: await response.json() };
}

async function createScene(baseUrl, title) {
    const response = await jsonFetch(`${baseUrl}/api/scenes`, {
        method: "POST",
        headers: { ...MUTATION_HEADERS, "Content-Type": "application/json" },
        body: JSON.stringify({ title }),
    });
    assert.equal(response.status, 201);
    return response.body.scene;
}

function rawRequest(port, requestPath, { method = "GET", headers = {}, body } = {}) {
    return new Promise((resolve, reject) => {
        const request = http.request(
            { host: "127.0.0.1", port, path: requestPath, method, headers },
            (response) => {
                const chunks = [];
                response.on("data", (chunk) => chunks.push(chunk));
                response.on("end", () => {
                    resolve({
                        status: response.statusCode,
                        headers: response.headers,
                        body: Buffer.concat(chunks).toString("utf8"),
                    });
                });
            },
        );
        request.once("error", reject);
        request.end(body);
    });
}

function sha256(bytes) {
    return createHash("sha256").update(bytes).digest("hex");
}

function processIsAlive(pid) {
    try {
        process.kill(pid, 0);
        return true;
    } catch (error) {
        return error?.code === "EPERM";
    }
}

function findUnusedPid() {
    for (let candidate = Math.max(process.pid + 10_000, 1_000_000); candidate < 2_000_000; candidate += 1) {
        if (!processIsAlive(candidate)) return candidate;
    }
    throw new Error("Could not find an unused process identifier for the lease test");
}

async function waitForFile(filePath) {
    const deadline = Date.now() + 5_000;
    for (;;) {
        try {
            return await readFile(filePath, "utf8");
        } catch (error) {
            if (error?.code !== "ENOENT" || Date.now() >= deadline) throw error;
            await new Promise((resolve) => setTimeout(resolve, 10));
        }
    }
}

const silentLogger = { error() {} };
