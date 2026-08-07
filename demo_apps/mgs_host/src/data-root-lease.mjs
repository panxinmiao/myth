import { randomUUID } from "node:crypto";
import { mkdir, open, readFile, rename, stat, unlink } from "node:fs/promises";
import path from "node:path";

const INCOMPLETE_LEASE_GRACE_MS = 30_000;

export class DataRootLeaseError extends Error {
    constructor(code, message) {
        super(message);
        this.name = "DataRootLeaseError";
        this.code = code;
    }
}

export async function acquireDataRootLease(root) {
    await mkdir(root, { recursive: true });
    const leasePath = path.join(root, ".mgs-host-writer.lock");

    for (let attempt = 0; attempt < 4; attempt += 1) {
        let handle;
        try {
            handle = await open(leasePath, "wx", 0o600);
        } catch (error) {
            if (error?.code !== "EEXIST") throw error;
            await retireStaleLease(leasePath);
            continue;
        }

        const token = randomUUID();
        try {
            await handle.writeFile(
                `${JSON.stringify({ pid: process.pid, token, acquiredAt: new Date().toISOString() })}\n`,
                "utf8",
            );
            await handle.sync();
        } catch (error) {
            await handle.close().catch(() => undefined);
            await unlink(leasePath).catch(() => undefined);
            throw error;
        }

        let released = false;
        return {
            path: leasePath,
            async release() {
                if (released) return;
                released = true;
                await handle.close().catch(() => undefined);
                const owner = await readLeaseOwner(leasePath);
                if (owner?.token === token) await unlink(leasePath).catch(() => undefined);
            },
        };
    }

    throw new DataRootLeaseError(
        "DATA_ROOT_LEASE_FAILED",
        `Could not acquire the single-writer lease for ${root}`,
    );
}

async function retireStaleLease(leasePath) {
    const owner = await readLeaseOwner(leasePath);
    if (owner && isProcessAlive(owner.pid)) {
        throw new DataRootLeaseError(
            "DATA_ROOT_IN_USE",
            `Another Myth MGS Host process (PID ${owner.pid}) is using this data directory`,
        );
    }

    if (!owner) {
        const metadata = await stat(leasePath).catch(() => null);
        if (metadata && Date.now() - metadata.mtimeMs < INCOMPLETE_LEASE_GRACE_MS) {
            throw new DataRootLeaseError(
                "DATA_ROOT_IN_USE",
                "Another Myth MGS Host process is acquiring this data directory",
            );
        }
    }

    const retiredPath = `${leasePath}.${randomUUID()}.stale`;
    try {
        await rename(leasePath, retiredPath);
    } catch (error) {
        if (error?.code === "ENOENT") return;
        throw error;
    }
    await unlink(retiredPath).catch(() => undefined);
}

async function readLeaseOwner(leasePath) {
    try {
        const owner = JSON.parse(await readFile(leasePath, "utf8"));
        if (
            Number.isSafeInteger(owner?.pid) &&
            owner.pid > 0 &&
            typeof owner?.token === "string" &&
            owner.token.length > 0
        ) {
            return owner;
        }
    } catch (error) {
        if (error?.code === "ENOENT") return null;
    }
    return null;
}

function isProcessAlive(pid) {
    try {
        process.kill(pid, 0);
        return true;
    } catch (error) {
        return error?.code === "EPERM";
    }
}

export const leaseInternals = { isProcessAlive, readLeaseOwner };
