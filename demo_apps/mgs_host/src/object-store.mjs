import { createHash, randomUUID } from "node:crypto";
import { link, mkdir, open, readdir, stat, unlink } from "node:fs/promises";
import path from "node:path";

export const SHA256_PATTERN = /^[0-9a-f]{64}$/;
export const MGS_MEDIA_TYPE = "application/octet-stream";

export class UploadError extends Error {
    constructor(code, message) {
        super(message);
        this.name = "UploadError";
        this.code = code;
    }
}

export class FileObjectStore {
    constructor(root) {
        this.root = root;
        this.quarantineRoot = path.join(root, "quarantine");
        this.objectRoot = path.join(root, "objects", "sha256");
    }

    async initialize() {
        await Promise.all([
            mkdir(this.quarantineRoot, { recursive: true }),
            mkdir(this.objectRoot, { recursive: true }),
        ]);
    }

    async sweepQuarantine() {
        let removed = 0;
        const entries = await readdir(this.quarantineRoot, { withFileTypes: true });
        for (const entry of entries) {
            if ((!entry.isFile() && !entry.isSymbolicLink()) || !entry.name.endsWith(".upload")) {
                continue;
            }
            await unlink(path.join(this.quarantineRoot, entry.name));
            removed += 1;
        }
        return removed;
    }

    async receive(request, { expectedBytes, expectedSha256 }) {
        const temporaryPath = path.join(this.quarantineRoot, `${randomUUID()}.upload`);
        const handle = await open(temporaryPath, "wx", 0o600);
        const digest = createHash("sha256");
        let receivedBytes = 0;

        try {
            for await (const chunk of request) {
                receivedBytes += chunk.byteLength;
                if (receivedBytes > expectedBytes) {
                    throw new UploadError(
                        "UPLOAD_LENGTH_MISMATCH",
                        `Upload exceeded declared Content-Length ${expectedBytes}`,
                    );
                }
                digest.update(chunk);
                await writeAll(handle, chunk);
            }
            await handle.sync();
        } catch (error) {
            await handle.close().catch(() => undefined);
            await unlink(temporaryPath).catch(() => undefined);
            throw error;
        }
        await handle.close();

        if (receivedBytes !== expectedBytes) {
            await unlink(temporaryPath).catch(() => undefined);
            throw new UploadError(
                "UPLOAD_LENGTH_MISMATCH",
                `Received ${receivedBytes} bytes; Content-Length declared ${expectedBytes}`,
            );
        }

        const actualSha256 = digest.digest("hex");
        if (actualSha256 !== expectedSha256) {
            await unlink(temporaryPath).catch(() => undefined);
            throw new UploadError(
                "UPLOAD_HASH_MISMATCH",
                `SHA-256 mismatch: expected ${expectedSha256}, received ${actualSha256}`,
            );
        }

        return {
            temporaryPath,
            sha256: actualSha256,
            byteLength: receivedBytes,
        };
    }

    async adopt(staged) {
        const objectPath = this.pathFor(staged.sha256);
        await mkdir(path.dirname(objectPath), { recursive: true });
        try {
            // A hard link is an atomic create-if-absent operation. Unlike rename on
            // Windows, it can never replace an already-published immutable object.
            await link(staged.temporaryPath, objectPath);
        } catch (error) {
            if (error?.code !== "EEXIST") throw error;
            const existing = await stat(objectPath).catch(() => null);
            if (!existing || existing.size !== staged.byteLength) throw error;
        }
        await unlink(staged.temporaryPath).catch(() => undefined);
        return {
            sha256: staged.sha256,
            byteLength: staged.byteLength,
            mediaType: MGS_MEDIA_TYPE,
            createdAt: new Date().toISOString(),
        };
    }

    async discard(staged) {
        if (staged?.temporaryPath) {
            await unlink(staged.temporaryPath).catch(() => undefined);
        }
    }

    pathFor(sha256) {
        if (!SHA256_PATTERN.test(sha256)) {
            throw new UploadError("INVALID_OBJECT_ID", "Invalid SHA-256 object identifier");
        }
        return path.join(this.objectRoot, sha256.slice(0, 2), `${sha256}.mgs`);
    }

    async describe(sha256) {
        const objectPath = this.pathFor(sha256);
        const metadata = await stat(objectPath);
        if (!metadata.isFile()) throw new UploadError("OBJECT_NOT_FOUND", "Object was not found");
        return { path: objectPath, byteLength: metadata.size };
    }
}

async function writeAll(handle, chunk) {
    let offset = 0;
    while (offset < chunk.byteLength) {
        const { bytesWritten } = await handle.write(chunk, offset, chunk.byteLength - offset);
        if (bytesWritten <= 0) {
            throw new UploadError("UPLOAD_WRITE_FAILED", "Could not persist the upload");
        }
        offset += bytesWritten;
    }
}
