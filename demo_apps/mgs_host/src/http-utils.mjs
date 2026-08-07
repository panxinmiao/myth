import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import path from "node:path";
import { pipeline } from "node:stream/promises";

const JSON_LIMIT_BYTES = 64 * 1024;

export class HttpError extends Error {
    constructor(status, code, message) {
        super(message);
        this.name = "HttpError";
        this.status = status;
        this.code = code;
    }
}

export function sendJson(response, status, payload, headers = {}) {
    const bytes = Buffer.from(`${JSON.stringify(payload)}\n`, "utf8");
    response.writeHead(status, {
        "Content-Type": "application/json; charset=utf-8",
        "Content-Length": bytes.byteLength,
        "Cache-Control": "no-store",
        ...headers,
    });
    response.end(bytes);
}

export async function readJson(request, limit = JSON_LIMIT_BYTES) {
    const declared = parseOptionalLength(request.headers["content-length"]);
    if (declared !== null && declared > limit) {
        throw new HttpError(413, "JSON_TOO_LARGE", `JSON body exceeds ${limit} bytes`);
    }
    let total = 0;
    const chunks = [];
    for await (const chunk of request) {
        total += chunk.byteLength;
        if (total > limit) {
            throw new HttpError(413, "JSON_TOO_LARGE", `JSON body exceeds ${limit} bytes`);
        }
        chunks.push(chunk);
    }
    if (total === 0) return {};
    try {
        return JSON.parse(Buffer.concat(chunks).toString("utf8"));
    } catch {
        throw new HttpError(400, "INVALID_JSON", "Request body is not valid JSON");
    }
}

export function parseRequiredUploadHeaders(request, maxUploadBytes) {
    if (request.headers["transfer-encoding"]) {
        throw new HttpError(
            400,
            "TRANSFER_ENCODING_UNSUPPORTED",
            "Uploads require an exact Content-Length and cannot use Transfer-Encoding",
        );
    }
    const rawLength = request.headers["content-length"];
    if (typeof rawLength !== "string" || !/^(?:0|[1-9][0-9]*)$/u.test(rawLength)) {
        throw new HttpError(411, "CONTENT_LENGTH_REQUIRED", "Upload requires an exact Content-Length");
    }
    const expectedBytes = Number(rawLength);
    if (!Number.isSafeInteger(expectedBytes) || expectedBytes <= 0) {
        throw new HttpError(400, "INVALID_CONTENT_LENGTH", "Content-Length must be a positive integer");
    }
    if (expectedBytes > maxUploadBytes) {
        throw new HttpError(
            413,
            "UPLOAD_TOO_LARGE",
            `Upload exceeds the configured ${maxUploadBytes}-byte limit`,
        );
    }
    const expectedSha256 = String(request.headers["x-content-sha256"] || "").toLowerCase();
    if (!/^[0-9a-f]{64}$/u.test(expectedSha256)) {
        throw new HttpError(
            400,
            "CONTENT_SHA256_REQUIRED",
            "Upload requires X-Content-SHA256 as 64 hexadecimal characters",
        );
    }
    return { expectedBytes, expectedSha256 };
}

export function parseSingleRange(value, size) {
    if (typeof value !== "string" || !value.startsWith("bytes=")) return null;
    const expression = value.slice(6).trim();
    if (!expression || expression.includes(",")) return null;
    const match = /^(\d*)-(\d*)$/u.exec(expression);
    if (!match || (!match[1] && !match[2])) return null;

    let start;
    let end;
    if (!match[1]) {
        const suffixLength = Number(match[2]);
        if (!Number.isSafeInteger(suffixLength) || suffixLength <= 0 || size <= 0) return null;
        start = Math.max(0, size - suffixLength);
        end = size - 1;
    } else {
        start = Number(match[1]);
        if (!Number.isSafeInteger(start) || start >= size) return null;
        if (!match[2]) {
            end = size - 1;
        } else {
            end = Number(match[2]);
            if (!Number.isSafeInteger(end) || start > end) return null;
            end = Math.min(end, size - 1);
        }
    }
    return { start, end, length: end - start + 1 };
}

export async function serveImmutableObject(request, response, descriptor, sha256) {
    const etag = `"sha256-${sha256}"`;
    const common = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "public, max-age=31536000, immutable",
        "Content-Type": "application/octet-stream",
        ETag: etag,
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Expose-Headers": "Accept-Ranges, Content-Length, Content-Range, ETag",
        "X-Content-Type-Options": "nosniff",
    };

    if (ifNoneMatch(request.headers["if-none-match"], etag)) {
        response.writeHead(304, common);
        response.end();
        return;
    }

    if (request.method === "HEAD") {
        response.writeHead(200, { ...common, "Content-Length": descriptor.byteLength });
        response.end();
        return;
    }

    const requestedRange = request.headers.range;
    const ifRange = request.headers["if-range"];
    const useRange = requestedRange && (!ifRange || ifRange === etag);
    const isSupportedSingleRange =
        useRange && requestedRange.startsWith("bytes=") && !requestedRange.slice(6).includes(",");
    if (isSupportedSingleRange) {
        const range = parseSingleRange(requestedRange, descriptor.byteLength);
        if (!range) {
            response.writeHead(416, {
                ...common,
                "Content-Range": `bytes */${descriptor.byteLength}`,
                "Content-Length": 0,
            });
            response.end();
            return;
        }
        response.writeHead(206, {
            ...common,
            "Content-Range": `bytes ${range.start}-${range.end}/${descriptor.byteLength}`,
            "Content-Length": range.length,
        });
        await pipeline(createReadStream(descriptor.path, { start: range.start, end: range.end }), response);
        return;
    }

    response.writeHead(200, { ...common, "Content-Length": descriptor.byteLength });
    await pipeline(createReadStream(descriptor.path), response);
}

export async function serveStaticFile(request, response, filePath, options = {}) {
    const metadata = await stat(filePath);
    if (!metadata.isFile()) throw Object.assign(new Error("Not found"), { code: "ENOENT" });
    const headers = {
        "Content-Type": contentType(filePath),
        "Content-Length": metadata.size,
        "Cache-Control": options.cacheControl ?? "no-cache",
        "X-Content-Type-Options": "nosniff",
        ...(options.headers ?? {}),
    };
    response.writeHead(200, headers);
    if (request.method === "HEAD") {
        response.end();
    } else {
        await pipeline(createReadStream(filePath), response);
    }
}

export function resolveStaticPath(root, rawRelativePath) {
    let decoded;
    try {
        decoded = decodeURIComponent(rawRelativePath);
    } catch {
        throw new HttpError(400, "INVALID_PATH", "Path contains invalid percent encoding");
    }
    if (
        decoded.includes("\\") ||
        decoded.includes("\0") ||
        path.isAbsolute(decoded) ||
        decoded.split("/").some((segment) => segment === ".." || segment === ".")
    ) {
        throw new HttpError(400, "INVALID_PATH", "Path is outside the configured static root");
    }
    const rootPath = path.resolve(root);
    const resolved = path.resolve(rootPath, decoded || "index.html");
    if (resolved !== rootPath && !resolved.startsWith(`${rootPath}${path.sep}`)) {
        throw new HttpError(400, "INVALID_PATH", "Path is outside the configured static root");
    }
    return resolved;
}

function parseOptionalLength(value) {
    if (value === undefined) return null;
    if (typeof value !== "string" || !/^(?:0|[1-9][0-9]*)$/u.test(value)) {
        throw new HttpError(400, "INVALID_CONTENT_LENGTH", "Invalid Content-Length header");
    }
    const parsed = Number(value);
    if (!Number.isSafeInteger(parsed)) {
        throw new HttpError(400, "INVALID_CONTENT_LENGTH", "Content-Length is too large");
    }
    return parsed;
}

function ifNoneMatch(value, etag) {
    if (typeof value !== "string") return false;
    return value.split(",").some((candidate) => {
        const normalized = candidate.trim().replace(/^W\//u, "");
        return normalized === "*" || normalized === etag;
    });
}

function contentType(filePath) {
    switch (path.extname(filePath).toLowerCase()) {
        case ".html":
            return "text/html; charset=utf-8";
        case ".js":
        case ".mjs":
            return "text/javascript; charset=utf-8";
        case ".css":
            return "text/css; charset=utf-8";
        case ".json":
            return "application/json; charset=utf-8";
        case ".wasm":
            return "application/wasm";
        case ".svg":
            return "image/svg+xml";
        case ".png":
            return "image/png";
        case ".jpg":
        case ".jpeg":
            return "image/jpeg";
        case ".woff2":
            return "font/woff2";
        default:
            return "application/octet-stream";
    }
}
