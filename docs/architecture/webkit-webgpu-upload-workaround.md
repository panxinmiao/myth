# WebKit WebGPU upload compatibility path

Status: temporary compatibility path, added 2026-09-04.

## Why it exists

Safari 26.5.2 can present a permanently black WebGPU canvas when Myth records
staging-belt upload copies and render/compute work in the same command encoder.
The same build renders correctly in Chromium, and the earlier Myth revision
`f0e5e4ca` used `Queue::write_buffer` / `Queue::write_texture` successfully.

This matches WebKit bug [315186] and its fix [313712@main]: WebKit incorrectly
tracked a resource used repeatedly by one command encoder, leading to validation
failures. It also belongs to the same upload-lifetime family as WebKit bug
[293062], where mapped upload buffers were validated too early. The 315186 fix
landed after the initial Safari 26.5 release and was first known to be present in
Safari Technology Preview 246. A stable Safari backport is not assumed.

[315186]: https://bugs.webkit.org/show_bug.cgi?id=315186
[313712@main]: https://commits.webkit.org/313712@main
[293062]: https://bugs.webkit.org/show_bug.cgi?id=293062

## Behavior

`RdgQueueWriteBatch` selects one backend when its retained `GraphStorage` is
created:

- Native and non-WebKit WebGPU use the unified `StagingBelt` encoder path.
- Detected WebKit environments retain ordered CPU payloads during prepare and
  flush them through `Queue::write_buffer` / `Queue::write_texture` only after
  every graph submission preflight succeeds and immediately before submit.

The compatibility path therefore preserves attempt rollback: an abandoned
graph never makes its writes Queue-visible. It costs an extra temporary CPU
allocation only on WebKit.

Detection is deliberately centralized. Desktop Chromium is excluded even
though its user agent contains `AppleWebKit`; iOS/iPadOS WebKit containers are
included independently of browser branding. For diagnosis, the URL parameter
`myth_upload_backend=queue|staging|auto` overrides automatic selection for the
lifetime of the renderer.

Web builds also log uncaptured WebGPU errors and device-loss callbacks so a
future regression does not degrade into an unexplained black canvas.

## Removal gate

Remove this path only after all of the following are true:

1. WebKit 313712 (or an equivalent fix) is documented or experimentally proven
   in the oldest stable macOS Safari and iOS/iPadOS versions supported by Myth.
2. The Platform's published MGS scene passes first-frame and camera-motion smoke
   tests on those stable versions with `myth_upload_backend=staging`.
3. The same staging override passes on a WKWebView host and on an iOS browser
   shell used by Platform testing.
4. The supported-browser floor has advanced past every affected Safari build.

The removal change should delete `DeferredQueueWrites`, pending CPU payloads,
WebKit detection and its user-agent tests, the URL override, and this document.
The uncaptured-error/device-loss diagnostics should remain.
