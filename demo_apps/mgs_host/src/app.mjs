import http from "node:http";
import path from "node:path";
import { stat } from "node:fs/promises";

import { CatalogError, JsonCatalog, catalogInternals } from "./catalog.mjs";
import { SingleActiveAdmission } from "./admission.mjs";
import { acquireDataRootLease } from "./data-root-lease.mjs";
import { FileObjectStore, UploadError } from "./object-store.mjs";
import { isLoopbackAddress, requireLoopbackPeer } from "./network-security.mjs";
import { ValidatorError, createProductionValidator } from "./validator.mjs";
import {
    HttpError,
    parseRequiredUploadHeaders,
    readJson,
    resolveStaticPath,
    sendJson,
    serveImmutableObject,
    serveStaticFile,
} from "./http-utils.mjs";

const CONTROL_PLANE_CSP = [
    "default-src 'self'",
    "script-src 'self'",
    "style-src 'self'",
    "img-src 'self' data:",
    "connect-src 'self'",
    "frame-src 'self'",
    "object-src 'none'",
    "base-uri 'none'",
    "form-action 'self'",
    "frame-ancestors 'self'",
].join("; ");

const VIEWER_CSP = [
    "default-src 'self'",
    "script-src 'self' 'wasm-unsafe-eval'",
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
    "font-src 'self' https://fonts.gstatic.com",
    "img-src 'self' data: blob:",
    "connect-src 'self'",
    "worker-src 'self' blob:",
    "object-src 'none'",
    "base-uri 'none'",
    "frame-ancestors 'self'",
].join("; ");

const MUTATION_HEADER_NAME = "x-myth-mgs-host";
const MUTATION_HEADER_VALUE = "1";

export async function createMgsHost({
    engineRoot,
    dataRoot,
    viewerRoot,
    maxUploadBytes = 8 * 1024 * 1024 * 1024,
    validatorExecutable,
    validationTimeoutMs = 30 * 60 * 1000,
    validate,
    allowRemote = false,
    logger = console,
} = {}) {
    if (!engineRoot || !dataRoot || !viewerRoot) {
        throw new TypeError("engineRoot, dataRoot, and viewerRoot are required");
    }
    if (!Number.isSafeInteger(maxUploadBytes) || maxUploadBytes <= 0) {
        throw new TypeError("maxUploadBytes must be a positive safe integer");
    }

    const dataRootLease = await acquireDataRootLease(dataRoot);
    let catalog;
    let objectStore;
    let validateMgs;
    try {
        catalog = await JsonCatalog.open(dataRoot);
        objectStore = new FileObjectStore(dataRoot);
        await objectStore.initialize();
        await objectStore.sweepQuarantine();
        await catalog.rejectInterruptedRevisions();
        validateMgs =
            validate ??
            createProductionValidator({
                engineRoot,
                executable: validatorExecutable,
                timeoutMs: validationTimeoutMs,
            });
    } catch (error) {
        await dataRootLease.release();
        throw error;
    }
    const uploadAdmission = new SingleActiveAdmission();
    const webRoot = path.resolve(engineRoot, "demo_apps", "mgs_host", "web");

    const server = http.createServer(async (request, response) => {
        setBaseHeaders(response);
        try {
            if (!allowRemote) {
                requireLoopbackPeer(request.socket.remoteAddress);
                requireLoopbackHost(request.headers.host);
            }
            await routeRequest(request, response, {
                catalog,
                objectStore,
                validateMgs,
                uploadAdmission,
                maxUploadBytes,
                viewerRoot,
                webRoot,
            });
        } catch (error) {
            if (response.headersSent) {
                response.destroy(error instanceof Error ? error : undefined);
                return;
            }
            const resolved = toHttpError(error);
            if (resolved.status >= 500) logger.error?.(error);
            sendJson(response, resolved.status, {
                error: { code: resolved.code, message: resolved.message },
            });
        }
    });
    server.requestTimeout = validationTimeoutMs + 60_000;
    server.headersTimeout = 30_000;

    let closePromise;
    let closed = false;

    return {
        server,
        catalog,
        objectStore,
        listen({ host = "127.0.0.1", port = 4174 } = {}) {
            if (closed) return Promise.reject(new Error("Myth MGS Host is closed"));
            if (!allowRemote && !isLoopbackAddress(host)) {
                return Promise.reject(
                    new Error(`Refusing to bind the loopback-only host to non-loopback address ${host}`),
                );
            }
            return new Promise((resolve, reject) => {
                server.once("error", reject);
                server.listen(port, host, () => {
                    server.off("error", reject);
                    resolve(server.address());
                });
            });
        },
        close() {
            closePromise ??= (async () => {
                closed = true;
                try {
                    if (server.listening) {
                        await new Promise((resolve, reject) => {
                            server.close((error) => (error ? reject(error) : resolve()));
                        });
                    }
                } finally {
                    await dataRootLease.release();
                }
            })();
            return closePromise;
        },
    };
}

async function routeRequest(request, response, context) {
    const url = new URL(request.url || "/", "http://localhost");
    const { pathname } = url;

    if (request.method === "POST" && pathname.startsWith("/api/")) {
        requireMutationRequest(request);
    }

    if (pathname === "/healthz" && request.method === "GET") {
        const viewerReady = await stat(path.join(context.viewerRoot, "viewer.html"))
            .then((metadata) => metadata.isFile())
            .catch(() => false);
        sendJson(response, 200, {
            status: "ok",
            viewerReady,
            maxUploadBytes: context.maxUploadBytes,
        });
        return;
    }

    if (pathname === "/api/scenes" && request.method === "GET") {
        const scenes = (await context.catalog.listScenes()).map(presentScene);
        sendJson(response, 200, { scenes });
        return;
    }

    if (pathname === "/api/scenes" && request.method === "POST") {
        const input = await readJsonObject(request);
        const scene = await context.catalog.createScene({
            title: input.title,
            requestedSlug: input.slug,
        });
        sendJson(response, 201, { scene: presentScene(scene) });
        return;
    }

    const sceneMatch = /^\/api\/scenes\/([0-9a-f-]+)$/iu.exec(pathname);
    if (sceneMatch && request.method === "GET") {
        const scene = await context.catalog.getScene(sceneMatch[1]);
        if (!scene) throw new HttpError(404, "SCENE_NOT_FOUND", "Scene was not found");
        sendJson(response, 200, { scene: presentScene(scene) });
        return;
    }

    const revisionMatch = /^\/api\/scenes\/([0-9a-f-]+)\/revisions$/iu.exec(pathname);
    if (revisionMatch && request.method === "POST") {
        await uploadRevision(request, response, url, revisionMatch[1], context);
        return;
    }

    const publishMatch = /^\/api\/scenes\/([0-9a-f-]+)\/publish$/iu.exec(pathname);
    if (publishMatch && request.method === "POST") {
        const input = await readJsonObject(request);
        if (!catalogInternals.ID_PATTERN.test(String(input.revisionId || ""))) {
            throw new HttpError(400, "REVISION_ID_REQUIRED", "revisionId is required");
        }
        const scene = await context.catalog.publish(publishMatch[1], input.revisionId);
        sendJson(response, 200, { scene: presentScene(scene) });
        return;
    }

    const publicSceneMatch = /^\/api\/public\/scenes\/([a-z0-9-]+)$/u.exec(pathname);
    if (publicSceneMatch && request.method === "GET") {
        const scene = await context.catalog.getPublishedSceneBySlug(publicSceneMatch[1]);
        if (!scene) throw new HttpError(404, "SCENE_NOT_FOUND", "Published scene was not found");
        const revision = scene.revisions.find((item) => item.id === scene.currentRevisionId);
        sendJson(response, 200, {
            scene: {
                id: scene.id,
                slug: scene.slug,
                title: scene.title,
                revision: presentPublicRevision(revision),
            },
        });
        return;
    }

    const objectMatch = /^\/objects\/sha256\/([0-9a-f]{64})\.mgs$/u.exec(pathname);
    if (objectMatch && (request.method === "GET" || request.method === "HEAD")) {
        const descriptor = await context.objectStore.describe(objectMatch[1]);
        await serveImmutableObject(request, response, descriptor, objectMatch[1]);
        return;
    }
    if (objectMatch && request.method === "OPTIONS") {
        response.writeHead(204, {
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
            "Access-Control-Allow-Headers": "Range, If-Range, If-None-Match",
            "Access-Control-Max-Age": "86400",
        });
        response.end();
        return;
    }

    if (pathname === "/viewer") {
        response.writeHead(308, { Location: "/viewer/" });
        response.end();
        return;
    }
    if (pathname.startsWith("/viewer/") && (request.method === "GET" || request.method === "HEAD")) {
        const relative = pathname.slice("/viewer/".length);
        const filePath = resolveStaticPath(context.viewerRoot, relative);
        await serveStaticFile(request, response, filePath, {
            headers: { "Content-Security-Policy": VIEWER_CSP },
        });
        return;
    }

    if (
        (pathname === "/" || /^\/s\/[a-z0-9-]+$/u.test(pathname)) &&
        (request.method === "GET" || request.method === "HEAD")
    ) {
        await serveStaticFile(request, response, path.join(context.webRoot, "index.html"), {
            headers: { "Content-Security-Policy": CONTROL_PLANE_CSP },
        });
        return;
    }
    const webAsset = new Map([
        ["/app.js", "app.js"],
        ["/sha256.js", "sha256.js"],
        ["/style.css", "style.css"],
    ]).get(pathname);
    if (webAsset && (request.method === "GET" || request.method === "HEAD")) {
        await serveStaticFile(request, response, path.join(context.webRoot, webAsset), {
            headers: { "Content-Security-Policy": CONTROL_PLANE_CSP },
        });
        return;
    }

    throw new HttpError(404, "NOT_FOUND", "Route was not found");
}

async function uploadRevision(request, response, url, sceneId, context) {
    const { expectedBytes, expectedSha256 } = parseRequiredUploadHeaders(
        request,
        context.maxUploadBytes,
    );
    const releaseAdmission = context.uploadAdmission.tryAcquire();
    if (!releaseAdmission) {
        throw new HttpError(
            429,
            "UPLOAD_BUSY",
            "Another upload or full-decode validation is already active",
        );
    }
    const originalName = url.searchParams.get("name") || "scene.mgs";
    let revision;
    let staged;
    const validationAbort = new AbortController();
    const abortValidation = () => validationAbort.abort();
    request.once("aborted", abortValidation);
    response.once("close", abortValidation);
    try {
        revision = await context.catalog.beginRevision(sceneId, {
            originalName,
            expectedBytes,
            expectedSha256,
        });
        staged = await context.objectStore.receive(request, { expectedBytes, expectedSha256 });
        await context.catalog.markRevisionValidating(sceneId, revision.id);
        const validation = await context.validateMgs(staged.temporaryPath, {
            signal: validationAbort.signal,
        });
        const object = await context.objectStore.adopt(staged);
        staged = null;
        const completed = await context.catalog.stageRevision(sceneId, revision.id, {
            object,
            validation,
        });
        sendJson(response, 201, { revision: presentRevision(completed) });
    } catch (error) {
        await context.objectStore.discard(staged);
        if (revision) {
            await context.catalog
                .rejectRevision(sceneId, revision.id, {
                    code: error?.code,
                    message: error?.publicMessage || error?.message,
                })
                .catch(() => undefined);
        }
        throw error;
    } finally {
        request.off("aborted", abortValidation);
        response.off("close", abortValidation);
        releaseAdmission();
    }
}

async function readJsonObject(request) {
    const mediaType = String(request.headers["content-type"] || "")
        .split(";", 1)[0]
        .trim()
        .toLowerCase();
    if (mediaType !== "application/json") {
        throw new HttpError(415, "JSON_CONTENT_TYPE_REQUIRED", "JSON requests require application/json");
    }
    const input = await readJson(request);
    if (!input || typeof input !== "object" || Array.isArray(input)) {
        throw new HttpError(400, "JSON_OBJECT_REQUIRED", "Request body must be a JSON object");
    }
    return input;
}

function requireMutationRequest(request) {
    if (request.headers[MUTATION_HEADER_NAME] !== MUTATION_HEADER_VALUE) {
        throw new HttpError(
            403,
            "MUTATION_HEADER_REQUIRED",
            "Mutation requests require the Myth MGS Host same-origin header",
        );
    }
    const origin = request.headers.origin;
    if (origin === undefined) return;
    let parsed;
    try {
        parsed = new URL(origin);
    } catch {
        throw new HttpError(403, "CROSS_ORIGIN_MUTATION", "Mutation Origin is not valid");
    }
    const host = String(request.headers.host || "").toLowerCase();
    if (
        !["http:", "https:"].includes(parsed.protocol) ||
        parsed.host.toLowerCase() !== host ||
        request.headers["sec-fetch-site"] === "cross-site"
    ) {
        throw new HttpError(403, "CROSS_ORIGIN_MUTATION", "Cross-origin mutations are not allowed");
    }
}

function presentScene(scene) {
    return {
        ...scene,
        scenePath: `/s/${scene.slug}`,
        revisions: scene.revisions.map(presentRevision),
    };
}

function presentRevision(revision) {
    if (!revision) return null;
    return {
        ...revision,
        contentPath: revision.object
            ? `/objects/sha256/${revision.object.sha256}.mgs`
            : null,
    };
}

function presentPublicRevision(revision) {
    if (!revision?.object) return null;
    return {
        id: revision.id,
        state: revision.state,
        object: structuredClone(revision.object),
        contentPath: `/objects/sha256/${revision.object.sha256}.mgs`,
        publishedAt: revision.publishedAt,
    };
}

function setBaseHeaders(response) {
    response.setHeader("Referrer-Policy", "no-referrer");
    response.setHeader("X-Content-Type-Options", "nosniff");
    response.setHeader("X-Frame-Options", "SAMEORIGIN");
}

function requireLoopbackHost(hostHeader) {
    const hostname = String(hostHeader || "")
        .replace(/^\[([^\]]+)\](?::\d+)?$/u, "$1")
        .replace(/:\d+$/u, "")
        .toLowerCase();
    if (!isLoopbackAddress(hostname)) {
        throw new HttpError(
            403,
            "LOOPBACK_HOST_REQUIRED",
            "This single-user prototype accepts only localhost Host headers",
        );
    }
}

function toHttpError(error) {
    if (error instanceof HttpError) return error;
    if (error instanceof CatalogError) {
        const status = error.code.endsWith("NOT_FOUND") ? 404 : error.code.endsWith("CONFLICT") ? 409 : 400;
        return new HttpError(status, error.code, error.message);
    }
    if (error instanceof UploadError) {
        const status = error.code === "OBJECT_NOT_FOUND" ? 404 : 422;
        return new HttpError(status, error.code, error.message);
    }
    if (error instanceof ValidatorError) {
        const status = error.code === "VALIDATOR_UNAVAILABLE" ? 503 : 422;
        return new HttpError(status, error.code, error.publicMessage);
    }
    if (error?.code === "LOOPBACK_PEER_REQUIRED") {
        return new HttpError(403, error.code, error.message);
    }
    if (error?.code === "ENOENT") return new HttpError(404, "NOT_FOUND", "File was not found");
    return new HttpError(500, "INTERNAL_ERROR", "The local host encountered an unexpected error");
}

export const appInternals = {
    MUTATION_HEADER_NAME,
    MUTATION_HEADER_VALUE,
    requireLoopbackHost,
    requireMutationRequest,
    presentScene,
    presentRevision,
    presentPublicRevision,
};
