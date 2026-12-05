# Character Showcase

The `showcase` binary presents the animated Cute Girl portrait with skin subsurface scattering, image-based lighting, color grading and Cinematic, Studio and Daylight presets. Open the About panel for model and environment credits.

From the repository root:

```powershell
cargo run -p showcase --bin showcase --release
cargo xtask build-app showcase --release
```

Serve `dist` and open `/gallery/showcase/` to view the WebGPU version. Drag to orbit and use the lighting preset buttons to change the look.

The [showcase package](../../README.md) includes the portrait in the full gallery build. The shorter `cargo run -p showcase --release` command selects the portrait by default.
