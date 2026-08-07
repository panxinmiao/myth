#!/usr/bin/env node

import path from "node:path";
import process from "node:process";
import { fileURLToPath, pathToFileURL } from "node:url";

import { createMgsHost } from "./src/app.mjs";
import { isLoopbackAddress } from "./src/network-security.mjs";

const moduleDir = path.dirname(fileURLToPath(import.meta.url));
const engineRoot = path.resolve(moduleDir, "..", "..");

export async function main(arguments_ = process.argv.slice(2)) {
    const options = parseArguments(arguments_);
    if (options.help) {
        process.stdout.write(HELP);
        return;
    }
    if (!isLoopbackAddress(options.host) && !options.allowRemote) {
        throw new Error(
            `Refusing to bind unauthenticated host to ${options.host}. ` +
                "Use --allow-remote only on a trusted development network.",
        );
    }

    const app = await createMgsHost({
        engineRoot,
        dataRoot: options.dataRoot,
        viewerRoot: options.viewerRoot,
        maxUploadBytes: options.maxUploadBytes,
        validatorExecutable: options.validatorExecutable,
        validationTimeoutMs: options.validationTimeoutMs,
        allowRemote: options.allowRemote,
    });
    const address = await app.listen({ host: options.host, port: options.port });
    const displayHost = address.family === "IPv6" ? `[${address.address}]` : address.address;
    process.stdout.write(`Myth MGS Host listening on http://${displayHost}:${address.port}\n`);
    process.stdout.write(`Data: ${options.dataRoot}\nViewer: ${options.viewerRoot}\n`);
    if (options.allowRemote) {
        process.stderr.write(
            "WARNING: remote binding is enabled without authentication; use only on a trusted network.\n",
        );
    }

    const stop = async () => {
        await app.close();
        process.exitCode = 0;
    };
    process.once("SIGINT", stop);
    process.once("SIGTERM", stop);
}

function parseArguments(arguments_) {
    const defaults = {
        host: process.env.MGS_HOST_BIND || "127.0.0.1",
        port: parsePositiveInteger(process.env.MGS_HOST_PORT || "4174", "port"),
        dataRoot: path.resolve(
            process.env.MGS_HOST_DATA_DIR || path.join(moduleDir, ".data"),
        ),
        viewerRoot: path.resolve(
            process.env.MGS_HOST_VIEWER_DIR || path.join(engineRoot, "dist", "gallery"),
        ),
        maxUploadBytes: parsePositiveInteger(
            process.env.MGS_HOST_MAX_UPLOAD_BYTES || String(8 * 1024 * 1024 * 1024),
            "max upload bytes",
        ),
        validationTimeoutMs: parsePositiveInteger(
            process.env.MGS_HOST_VALIDATION_TIMEOUT_MS || String(30 * 60 * 1000),
            "validation timeout",
        ),
        validatorExecutable: process.env.MYTH_3DGS_BIN,
        allowRemote: false,
        help: false,
    };

    for (let index = 0; index < arguments_.length; index += 1) {
        const argument = arguments_[index];
        const next = () => {
            const value = arguments_[index + 1];
            if (!value) throw new Error(`${argument} requires a value`);
            index += 1;
            return value;
        };
        switch (argument) {
            case "--host":
                defaults.host = next();
                break;
            case "--port":
                defaults.port = parsePositiveInteger(next(), "port");
                break;
            case "--data-dir":
                defaults.dataRoot = path.resolve(next());
                break;
            case "--viewer-dir":
                defaults.viewerRoot = path.resolve(next());
                break;
            case "--validator":
                defaults.validatorExecutable = next();
                break;
            case "--max-upload-bytes":
                defaults.maxUploadBytes = parsePositiveInteger(next(), "max upload bytes");
                break;
            case "--validation-timeout-ms":
                defaults.validationTimeoutMs = parsePositiveInteger(next(), "validation timeout");
                break;
            case "--allow-remote":
                defaults.allowRemote = true;
                break;
            case "-h":
            case "--help":
                defaults.help = true;
                break;
            default:
                throw new Error(`Unknown option: ${argument}`);
        }
    }
    if (defaults.port > 65535) throw new Error("port must be at most 65535");
    return defaults;
}

function parsePositiveInteger(value, label) {
    if (!/^[1-9][0-9]*$/u.test(String(value))) throw new Error(`${label} must be a positive integer`);
    const parsed = Number(value);
    if (!Number.isSafeInteger(parsed)) throw new Error(`${label} is too large`);
    return parsed;
}

const HELP = `Myth MGS local hosting prototype

Usage:
  node demo_apps/mgs_host/server.mjs [options]

Options:
  --host <address>               Bind address (default: 127.0.0.1)
  --port <port>                  Port (default: 4174)
  --data-dir <path>              Persistent catalog/object root
  --viewer-dir <path>            Gallery build root (default: dist/gallery)
  --validator <path>             myth-3dgs executable (or MYTH_3DGS_BIN)
  --max-upload-bytes <bytes>     Packed MGS upload limit (default: 8 GiB)
  --validation-timeout-ms <ms>   Full-decode validation timeout (default: 30 min)
  --allow-remote                 Allow non-loopback binding and Host headers
  -h, --help                     Show this help
`;

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
    main().catch((error) => {
        process.stderr.write(`error: ${error.message}\n`);
        process.exitCode = 1;
    });
}

export const serverInternals = { parseArguments, isLoopbackAddress };
