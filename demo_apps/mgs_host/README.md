# Myth MGS Host prototype

This directory contains a working, dependency-free local prototype for hosting
packed Myth Gaussian Stream (`.mgs`) assets. It deliberately reuses the
production `gaussian_splatting_viewer` WebAssembly bundle and the production
`myth-3dgs mgs validate ... --decode` command. It does not copy or fork Runtime
code.

The prototype proves the durable hosted-content boundary before a cloud vendor,
database, identity system, or job service is selected:

1. create a draft Scene;
2. upload one packed MGS with an exact byte length and SHA-256;
3. validate the quarantined bytes through a complete Toolchain CPU decode;
4. adopt the bytes into an immutable content-addressed object store;
5. stage an immutable Revision;
6. atomically publish the Scene pointer to that Revision;
7. stream the object through correct HTTP HEAD and single-byte Range responses;
8. launch the existing Myth Viewer with an absolute object URL in
   `#content=<percent-encoded URL>`.

## Start locally

Requirements:

- Node.js 22 or newer;
- the Rust/WASM prerequisites already required by `cargo xtask build-gallery`;
- a current `myth-3dgs` executable from the sibling
  `D:\myth-gaussian-toolchain` workspace or on `PATH`.

From the Myth Engine root:

```powershell
npm run host:build
npm run host:dev
```

Open `http://127.0.0.1:4174`. The first command builds only
`gaussian_splatting_viewer` into `dist/gallery`; the server exposes that build at
`/viewer/`. Re-run `npm run host:viewer` after Viewer or Runtime changes.

The default persistent root is `demo_apps/mgs_host/.data` and is ignored by Git.
Override it for disposable experiments:

```powershell
npm run host:dev -- --data-dir E:\3dgs\myth-host-data --port 4180
```

The control plane binds `127.0.0.1` by default. Loopback mode independently
rejects non-loopback bind addresses, non-loopback socket peers, and non-loopback
Host headers. `--allow-remote` is an explicit unsafe development escape hatch;
it does not add authentication or TLS.

## Validator resolution

For every upload, the adapter executes exactly:

```text
myth-3dgs mgs validate <quarantined-file> --decode
```

Resolution order is:

1. `--validator <path>` or `MYTH_3DGS_BIN`;
2. sibling Toolchain `target/release/myth-3dgs[.exe]`;
3. sibling Toolchain `target/debug/myth-3dgs[.exe]`;
4. `myth-3dgs` on `PATH`.

If none is executable, the API returns `VALIDATOR_UNAVAILABLE` with the exact
Cargo build command and configuration alternatives. A validation failure never
publishes or adopts the quarantined object. The local service admits one
upload/full-decode job at a time, bounds active quarantine bytes by the
configured per-file maximum, and returns `UPLOAD_BUSY` with HTTP 429 for
concurrent work. Validation runs as a child process with bounded diagnostic
capture and a 30-minute timeout. Timeout or request cancellation terminates the
child and waits for it to close before quarantine cleanup. This is resource
admission, not a production worker sandbox.

Useful options and equivalent environment variables:

| CLI option | Environment | Default |
| --- | --- | --- |
| `--host` | `MGS_HOST_BIND` | `127.0.0.1` |
| `--port` | `MGS_HOST_PORT` | `4174` |
| `--data-dir` | `MGS_HOST_DATA_DIR` | `demo_apps/mgs_host/.data` |
| `--viewer-dir` | `MGS_HOST_VIEWER_DIR` | `dist/gallery` |
| `--validator` | `MYTH_3DGS_BIN` | sibling Toolchain, then `PATH` |
| `--max-upload-bytes` | `MGS_HOST_MAX_UPLOAD_BYTES` | 8 GiB |
| `--validation-timeout-ms` | `MGS_HOST_VALIDATION_TIMEOUT_MS` | 30 minutes |

## HTTP contract

The local UI uses a deliberately small API:

| Request | Purpose |
| --- | --- |
| `POST /api/scenes` | Create a mutable draft Scene identity |
| `GET /api/scenes` | List the local catalog and revisions |
| `POST /api/scenes/{id}/revisions?name=scene.mgs` | Upload and validate raw packed MGS bytes |
| `POST /api/scenes/{id}/publish` | Point the Scene at one staged Revision |
| `GET /api/public/scenes/{slug}` | Resolve only the currently published Revision |
| `GET /objects/sha256/{digest}.mgs` | Deliver immutable content with Range support |
| `GET /s/{slug}` | Open the published scene shell |

Revision uploads require a positive `Content-Length`, no `Transfer-Encoding`,
and `X-Content-SHA256` containing exactly 64 hexadecimal characters. The server
streams the request to quarantine while independently counting and hashing it;
declared size, configured maximum, actual size, and digest must all agree.

Every mutation also requires `X-Myth-MGS-Host: 1`. JSON mutations require
`Content-Type: application/json`, and browser requests carrying an `Origin`
must match the request Host. The custom header forces an untrusted cross-origin
browser request through preflight; the service deliberately exposes no
cross-origin mutation preflight route.

Published object URLs are derived only from their SHA-256, never from an upload
filename. They expose:

- stable strong `ETag: "sha256-..."`;
- `Accept-Ranges: bytes`;
- exact `Content-Length` and `Content-Range`;
- `206` for one satisfiable byte Range and `416` for a malformed or
  unsatisfiable single byte Range; unsupported units and multipart Range
  requests are ignored and receive the complete representation;
- `If-Range` and `If-None-Match` behavior;
- `Cache-Control: public, max-age=31536000, immutable`;
- permissive read CORS with the Range metadata headers exposed;
- no transparent content encoding or transformation.

The JSON catalog is persisted through write-and-rename replacement. A data-root
lease rejects a second writer process, and mutations are serialized within the
owner. On startup, abandoned quarantine uploads are removed and revisions left
in `uploading` or `validating` become rejected with `PROCESS_INTERRUPTED`.
Object adoption uses atomic create-if-absent hard links so a published path is
never overwritten, including on Windows.

## Tests

```powershell
npm run host:test
```

The built-in Node test runner covers incremental browser hashing, Range forms,
static path containment, awaited stream failures, validator diagnostics and
termination, upload limits/hash rejection, single-job admission,
quarantine-to-stage transitions, content deduplication, publication, immutable
delivery, bind/peer/Host and cross-origin mutation rejection, single-writer
leasing, and interrupted-state recovery after server restart.
Tests use a temporary data root and an injected validator; a release check should
also upload the current Toolchain conformance fixture through the production
adapter:

```powershell
node demo_apps/mgs_host/scripts/smoke-production.mjs # run host:build first
# Or pass any packed MGS explicitly:
node demo_apps/mgs_host/scripts/smoke-production.mjs E:\3dgs\scene.mgs
```

## Local prototype boundary

This is intentionally a single-user development service. It has no accounts,
authorization, TLS termination, signed URLs, private sharing, database
transactions across processes, quotas per tenant, rate limiting, audit ledger,
worker sandbox, malware/moderation pipeline, poster capture, retention policy,
garbage collector, Package closure upload, multipart/resumable upload, or
managed PLY/SPZ/SOG conversion. Do not expose it to the public internet or place
untrusted users on the same machine.

Staging creates the immutable digest object before publication so the local
administrator can preview it. Anyone who already knows that digest can request
the object route; Publish controls the discoverable public Scene pointer, not an
authorization boundary. Existing same-digest objects are trusted after a
length check rather than rehashed on every adoption/read. The catalog does not
claim directory-fsync power-loss durability, and the configured Viewer build
root is trusted (symbolic-link containment is not enforced). These are explicit
prototype limits rather than cloud-storage guarantees.

`--allow-remote` exists only for a trusted LAN test. Cloud deployment must not
turn that flag into a production mode.

## Cloud migration map

The prototype keeps replaceable adapters on the service side while preserving
the content and publication invariants:

| Local implementation | Cloud adapter | Invariant that remains shared |
| --- | --- | --- |
| JSON catalog + serialized mutation | transactional SQL database | Scene owns one atomic current-Revision pointer |
| local content-addressed files | object storage + Range CDN | stored-byte SHA-256 identity and immutable object key |
| raw HTTP body to quarantine | signed multipart/resumable upload | exact length/hash binding before validation |
| synchronous child process | queued, isolated Toolchain worker | allowlisted `mgs validate --decode`, revision generation, hard limits |
| same-origin `/viewer/` build | versioned, unprivileged Viewer origin | production Runtime and fragment-contained content URL |
| loopback-only access | identity, project ownership, share grants | private by default; publication is an authorized state transition |
| process log | structured metrics, job report, audit ledger | no signed URLs or raw confidential attachments in general logs |

The next prototype step should extract these interfaces explicitly only when a
second implementation exists. Premature provider abstractions would add shape
without evidence; the current module boundaries already isolate catalog,
object-store, validator, HTTP delivery, and Viewer shell responsibilities.
The cloud service must also separate its authenticated management origin from
the Viewer/object delivery origins and authorize private objects (or issue
short-lived signed URLs); the local same-origin iframe is not a tenancy model.
