# Character Showcase

The original Myth showcase retains its `showcase` binary and URL within the shared [showcase package](../../README.md). It presents the animated Cute Girl portrait with skin subsurface scattering, image-based lighting, color grading and Cinematic / Studio / Daylight presets. The viewer's About panel retains the model and environment credits.

From the repository root:

```powershell
cargo run -p showcase --bin showcase --release
cargo xtask build-app showcase --release
```

Serve `dist` and open `/gallery/showcase/` to view the WebGPU version. Drag to orbit and use the lighting preset buttons to change the look.

[Myth Orrery](../myth_orrery/README.md) is a separate original showcase at `/gallery/myth_orrery/`; it also supplies the current documentation homepage hero. The regular full gallery build discovers all five scene entries from the shared package's Cargo metadata and builds a separate WASM module for each. The shorter `cargo run -p showcase --release` command still selects this portrait by default.
