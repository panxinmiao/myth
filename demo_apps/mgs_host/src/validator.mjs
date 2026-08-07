import { constants as fsConstants } from "node:fs";
import { access } from "node:fs/promises";
import path from "node:path";
import { spawn } from "node:child_process";

const OUTPUT_LIMIT_BYTES = 128 * 1024;

export class ValidatorError extends Error {
    constructor(code, message, options = {}) {
        super(message, options);
        this.name = "ValidatorError";
        this.code = code;
        this.publicMessage = options.publicMessage ?? message;
    }
}

export function createProductionValidator({
    engineRoot,
    executable = process.env.MYTH_3DGS_BIN,
    timeoutMs = 30 * 60 * 1000,
} = {}) {
    if (!engineRoot) throw new TypeError("engineRoot is required");

    if (!Number.isSafeInteger(timeoutMs) || timeoutMs <= 0) {
        throw new TypeError("timeoutMs must be a positive safe integer");
    }

    return async function validateMgs(filePath, { signal } = {}) {
        const resolved = await resolveExecutable({ engineRoot, executable });
        const result = await runValidator(resolved, filePath, timeoutMs, engineRoot, { signal });
        return {
            adapter: "myth-3dgs",
            mode: "full-decode",
            command: "mgs validate <upload> --decode",
            summary: sanitizeOutput(result.stdout || result.stderr, filePath),
            validatedAt: new Date().toISOString(),
        };
    };
}

async function resolveExecutable({ engineRoot, executable }) {
    if (executable) {
        if (hasPathSeparator(executable) || path.isAbsolute(executable)) {
            if (!(await isExecutableFile(executable))) {
                throw unavailableError(engineRoot, `Configured MYTH_3DGS_BIN does not exist: ${executable}`);
            }
        }
        return executable;
    }

    const executableName = process.platform === "win32" ? "myth-3dgs.exe" : "myth-3dgs";
    const siblingRoot = path.join(path.dirname(engineRoot), "myth-gaussian-toolchain");
    const candidates = [
        path.join(siblingRoot, "target", "release", executableName),
        path.join(siblingRoot, "target", "debug", executableName),
    ];
    for (const candidate of candidates) {
        if (await isExecutableFile(candidate)) return candidate;
    }
    return "myth-3dgs";
}

async function runValidator(
    executable,
    filePath,
    timeoutMs,
    engineRoot,
    { signal, prefixArguments = [] } = {},
) {
    if (signal?.aborted) {
        throw new ValidatorError("VALIDATION_ABORTED", "MGS validation was cancelled");
    }
    return new Promise((resolve, reject) => {
        const child = spawn(
            executable,
            [...prefixArguments, "mgs", "validate", filePath, "--decode"],
            {
                windowsHide: true,
                stdio: ["ignore", "pipe", "pipe"],
            },
        );
        let stdout = Buffer.alloc(0);
        let stderr = Buffer.alloc(0);
        let terminalError = null;
        let startError = null;

        const timer = setTimeout(() => {
            requestTermination(
                new ValidatorError(
                    "VALIDATION_TIMEOUT",
                    `myth-3dgs validation exceeded ${timeoutMs} ms`,
                ),
            );
        }, timeoutMs);
        timer.unref?.();

        const abort = () => {
            requestTermination(new ValidatorError("VALIDATION_ABORTED", "MGS validation was cancelled"));
        };
        signal?.addEventListener("abort", abort, { once: true });
        if (signal?.aborted) abort();

        child.stdout.on("data", (chunk) => {
            stdout = appendBounded(stdout, chunk);
        });
        child.stderr.on("data", (chunk) => {
            stderr = appendBounded(stderr, chunk);
        });
        child.once("error", (error) => {
            if (error.code === "ENOENT") {
                startError = unavailableError(engineRoot);
            } else {
                startError = new ValidatorError(
                    "VALIDATOR_START_FAILED",
                    `Could not start myth-3dgs: ${error.message}`,
                );
            }
        });
        child.once("close", (code, terminationSignal) => {
            finish();
            if (terminalError) {
                reject(terminalError);
                return;
            }
            if (startError) {
                reject(startError);
                return;
            }
            if (code === 0) {
                resolve({ stdout: stdout.toString("utf8"), stderr: stderr.toString("utf8") });
                return;
            }
            const detail = sanitizeOutput(stderr.length ? stderr : stdout, filePath);
            reject(
                new ValidatorError(
                    "MGS_VALIDATION_FAILED",
                    `myth-3dgs rejected the upload (${terminationSignal || `exit ${code}`}): ${detail || "no diagnostic"}`,
                ),
            );
        });

        function finish() {
            clearTimeout(timer);
            signal?.removeEventListener("abort", abort);
        }

        function requestTermination(error) {
            if (terminalError || child.exitCode !== null || child.signalCode !== null) return;
            terminalError = error;
            child.kill("SIGKILL");
        }
    });
}

function unavailableError(engineRoot, prefix = "Could not find myth-3dgs") {
    const siblingManifest = path.join(
        path.dirname(engineRoot),
        "myth-gaussian-toolchain",
        "Cargo.toml",
    );
    return new ValidatorError(
        "VALIDATOR_UNAVAILABLE",
        `${prefix}. Build the production CLI with ` +
            `cargo build --release -p myth-3dgs --manifest-path "${siblingManifest}", ` +
            "put myth-3dgs on PATH, or set MYTH_3DGS_BIN to the executable.",
    );
}

async function isExecutableFile(filePath) {
    try {
        await access(filePath, process.platform === "win32" ? fsConstants.F_OK : fsConstants.X_OK);
        return true;
    } catch {
        return false;
    }
}

function hasPathSeparator(value) {
    return value.includes("/") || value.includes("\\");
}

function appendBounded(current, chunk) {
    if (current.byteLength >= OUTPUT_LIMIT_BYTES) return current;
    const remaining = OUTPUT_LIMIT_BYTES - current.byteLength;
    return Buffer.concat([current, chunk.subarray(0, remaining)]);
}

function sanitizeOutput(value, filePath) {
    return Buffer.from(value)
        .toString("utf8")
        .replaceAll(filePath, "<upload>")
        .replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/gu, "")
        .trim()
        .slice(0, 8192);
}

export const validatorInternals = { resolveExecutable, runValidator, sanitizeOutput };
