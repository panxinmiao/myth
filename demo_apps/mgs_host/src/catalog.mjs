import { mkdir, open, readFile, rename } from "node:fs/promises";
import path from "node:path";
import { randomUUID } from "node:crypto";

const SCHEMA_VERSION = 1;
const ID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const SLUG_PATTERN = /^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$/;

export class CatalogError extends Error {
    constructor(code, message) {
        super(message);
        this.name = "CatalogError";
        this.code = code;
    }
}

export class JsonCatalog {
    #data;
    #filePath;
    #mutationTail = Promise.resolve();

    static async open(root) {
        await mkdir(root, { recursive: true });
        const filePath = path.join(root, "catalog.json");
        let data;
        try {
            data = JSON.parse(await readFile(filePath, "utf8"));
            validateCatalog(data);
        } catch (error) {
            if (error?.code !== "ENOENT") throw error;
            data = emptyCatalog();
            await persistCatalog(filePath, data);
        }
        return new JsonCatalog(filePath, data);
    }

    constructor(filePath, data) {
        this.#filePath = filePath;
        this.#data = data;
    }

    async listScenes() {
        await this.#mutationTail;
        return structuredClone(
            Object.values(this.#data.scenes).sort((left, right) =>
                right.updatedAt.localeCompare(left.updatedAt),
            ),
        );
    }

    async getScene(id) {
        await this.#mutationTail;
        const scene = this.#data.scenes[id];
        return scene ? structuredClone(scene) : null;
    }

    async getPublishedSceneBySlug(slug) {
        await this.#mutationTail;
        const scene = Object.values(this.#data.scenes).find(
            (candidate) => candidate.slug === slug && candidate.currentRevisionId,
        );
        return scene ? structuredClone(scene) : null;
    }

    async createScene({ title, requestedSlug }) {
        return this.#mutate((data) => {
            const normalizedTitle = normalizeTitle(title);
            const slug = uniqueSlug(data, requestedSlug || normalizedTitle);
            const now = new Date().toISOString();
            const scene = {
                id: randomUUID(),
                slug,
                title: normalizedTitle,
                state: "draft",
                currentRevisionId: null,
                createdAt: now,
                updatedAt: now,
                revisions: [],
            };
            data.scenes[scene.id] = scene;
            return scene;
        });
    }

    async beginRevision(sceneId, { originalName, expectedBytes, expectedSha256 }) {
        return this.#mutate((data) => {
            const scene = requireScene(data, sceneId);
            const now = new Date().toISOString();
            const revision = {
                id: randomUUID(),
                state: "uploading",
                originalName: normalizeOriginalName(originalName),
                expectedBytes,
                expectedSha256,
                object: null,
                validation: null,
                failure: null,
                createdAt: now,
                stagedAt: null,
                publishedAt: null,
            };
            scene.revisions.push(revision);
            scene.updatedAt = now;
            return revision;
        });
    }

    async markRevisionValidating(sceneId, revisionId) {
        return this.#mutate((data) => {
            const { scene, revision } = requireRevision(data, sceneId, revisionId);
            requireState(revision, "uploading");
            revision.state = "validating";
            scene.updatedAt = new Date().toISOString();
            return revision;
        });
    }

    async stageRevision(sceneId, revisionId, { object, validation }) {
        return this.#mutate((data) => {
            const { scene, revision } = requireRevision(data, sceneId, revisionId);
            requireState(revision, "validating");
            const existingObject = data.objects[object.sha256];
            if (existingObject && existingObject.byteLength !== object.byteLength) {
                throw new CatalogError(
                    "OBJECT_IDENTITY_CONFLICT",
                    `Object ${object.sha256} already has a different length`,
                );
            }
            data.objects[object.sha256] = existingObject ?? object;
            revision.state = "staged";
            revision.object = {
                sha256: object.sha256,
                byteLength: object.byteLength,
                mediaType: object.mediaType,
            };
            revision.validation = validation;
            revision.stagedAt = new Date().toISOString();
            scene.updatedAt = revision.stagedAt;
            return revision;
        });
    }

    async rejectRevision(sceneId, revisionId, failure) {
        return this.#mutate((data) => {
            const { scene, revision } = requireRevision(data, sceneId, revisionId);
            if (!["uploading", "validating"].includes(revision.state)) {
                return revision;
            }
            revision.state = "rejected";
            revision.failure = {
                code: String(failure.code || "UPLOAD_REJECTED"),
                message: String(failure.message || "The upload was rejected"),
            };
            scene.updatedAt = new Date().toISOString();
            return revision;
        });
    }

    async publish(sceneId, revisionId) {
        return this.#mutate((data) => {
            const { scene, revision } = requireRevision(data, sceneId, revisionId);
            if (revision.state !== "staged" && revision.state !== "published") {
                throw new CatalogError(
                    "REVISION_NOT_STAGED",
                    `Revision ${revisionId} is not ready to publish`,
                );
            }
            const now = new Date().toISOString();
            revision.state = "published";
            revision.publishedAt ??= now;
            scene.currentRevisionId = revision.id;
            scene.state = "published";
            scene.updatedAt = now;
            return scene;
        });
    }

    async rejectInterruptedRevisions() {
        return this.#mutate((data) => {
            const now = new Date().toISOString();
            let rejected = 0;
            for (const scene of Object.values(data.scenes)) {
                for (const revision of scene.revisions) {
                    if (!["uploading", "validating"].includes(revision.state)) continue;
                    revision.state = "rejected";
                    revision.failure = {
                        code: "PROCESS_INTERRUPTED",
                        message: "The host stopped before this revision could be staged",
                    };
                    scene.updatedAt = now;
                    rejected += 1;
                }
            }
            return rejected;
        });
    }

    #mutate(operation) {
        const result = this.#mutationTail.then(async () => {
            const next = structuredClone(this.#data);
            const value = operation(next);
            await persistCatalog(this.#filePath, next);
            this.#data = next;
            return structuredClone(value);
        });
        this.#mutationTail = result.catch(() => undefined);
        return result;
    }
}

function emptyCatalog() {
    return {
        schemaVersion: SCHEMA_VERSION,
        scenes: {},
        objects: {},
    };
}

function validateCatalog(data) {
    if (
        !data ||
        data.schemaVersion !== SCHEMA_VERSION ||
        !isPlainObject(data.scenes) ||
        !isPlainObject(data.objects)
    ) {
        throw new CatalogError(
            "CATALOG_SCHEMA_UNSUPPORTED",
            `Catalog is not schema version ${SCHEMA_VERSION}`,
        );
    }
}

function isPlainObject(value) {
    return value !== null && typeof value === "object" && !Array.isArray(value);
}

function requireScene(data, id) {
    if (!ID_PATTERN.test(id)) {
        throw new CatalogError("SCENE_NOT_FOUND", "Scene was not found");
    }
    const scene = data.scenes[id];
    if (!scene) throw new CatalogError("SCENE_NOT_FOUND", "Scene was not found");
    return scene;
}

function requireRevision(data, sceneId, revisionId) {
    const scene = requireScene(data, sceneId);
    if (!ID_PATTERN.test(revisionId)) {
        throw new CatalogError("REVISION_NOT_FOUND", "Revision was not found");
    }
    const revision = scene.revisions.find((candidate) => candidate.id === revisionId);
    if (!revision) {
        throw new CatalogError("REVISION_NOT_FOUND", "Revision was not found");
    }
    return { scene, revision };
}

function requireState(revision, expected) {
    if (revision.state !== expected) {
        throw new CatalogError(
            "REVISION_STATE_CONFLICT",
            `Revision ${revision.id} is ${revision.state}; expected ${expected}`,
        );
    }
}

function normalizeTitle(value) {
    const title = String(value ?? "").trim();
    if (!title || title.length > 120 || /[\u0000-\u001f\u007f]/u.test(title)) {
        throw new CatalogError(
            "INVALID_TITLE",
            "Title must contain 1 to 120 printable characters",
        );
    }
    return title;
}

function normalizeOriginalName(value) {
    const name = String(value || "scene.mgs").trim();
    if (
        !name.toLowerCase().endsWith(".mgs") ||
        name.length > 180 ||
        name.includes("/") ||
        name.includes("\\") ||
        /[\u0000-\u001f\u007f]/u.test(name)
    ) {
        throw new CatalogError("INVALID_FILE_NAME", "Upload name must be a plain .mgs filename");
    }
    return name;
}

function uniqueSlug(data, source) {
    const requested = slugify(source);
    const used = new Set(Object.values(data.scenes).map((scene) => scene.slug));
    if (!used.has(requested)) return requested;
    for (let suffix = 2; suffix < 10_000; suffix += 1) {
        const candidate = `${requested.slice(0, 58)}-${suffix}`;
        if (!used.has(candidate)) return candidate;
    }
    throw new CatalogError("SLUG_EXHAUSTED", "Could not allocate a unique scene slug");
}

function slugify(value) {
    const explicit = String(value ?? "").trim().toLowerCase();
    const slug = explicit
        .normalize("NFKD")
        .replace(/[\u0300-\u036f]/gu, "")
        .replace(/[^a-z0-9]+/gu, "-")
        .replace(/^-+|-+$/gu, "")
        .slice(0, 64)
        .replace(/-+$/u, "");
    const resolved = slug || `scene-${randomUUID().slice(0, 8)}`;
    if (!SLUG_PATTERN.test(resolved)) {
        throw new CatalogError("INVALID_SLUG", "Slug must use lowercase letters, digits, and hyphens");
    }
    return resolved;
}

async function persistCatalog(filePath, data) {
    const temporaryPath = `${filePath}.${randomUUID()}.tmp`;
    const handle = await open(temporaryPath, "wx", 0o600);
    try {
        await handle.writeFile(`${JSON.stringify(data, null, 2)}\n`, "utf8");
        await handle.sync();
    } finally {
        await handle.close();
    }
    await rename(temporaryPath, filePath);
}

export const catalogInternals = {
    slugify,
    ID_PATTERN,
};
