# Introduction

Myth Engine is a real-time 3D rendering engine written in Rust and built on wgpu. Use it to render interactive native scenes and WebGPU applications, or automate offscreen rendering with the Python bindings.

The scene API manages cameras, lights, mesh geometry, materials and animations. Applications can render Gaussian splats alongside meshes, stream cooked terrain, and save editable scenes with references to their assets.

## Choose an integration path

- Start with the default app loop when you need input, a window and a single camera. Follow the [Rust quick start](./quick-start.md).
- Use an [offscreen renderer](../advanced/headless-rendering.md) for video frames, image generation or embedding a view in another application.
- Configure a [render path](../architecture/rendering-pipeline.md) for your rendering requirements. Use [custom materials and passes](../advanced/custom-shader.md) when you need to extend it.
- Use the [Python bindings](./python.md) for scene setup and scripted rendering.

See the [documentation overview](./index.md) for asset workflows and the [feature overview](./features.md) to select Cargo features for your application.
