---
layout: home
description: Myth is a Rust rendering engine for real-time 3D on native platforms and WebGPU, with Python bindings for offscreen rendering.
hero:
  name: Myth Engine
  text: Next-Gen Rendering in Rust
  tagline: Lightweight and cross-platform. Powering real-time 3D and intelligent interactions.
  image:
    src: /images/myth-orrery.webp
    alt: Brass and silver rings surround a blue crystal in the Myth Orrery.
  motion:
    src: /media/myth-orrery.webm
    pause: Pause animation
    play: Play animation
  sceneLink:
    text: Explore the Myth Orrery in 3D
    link: /gallery/?example=myth_orrery
  actions:
    - theme: brand
      text: Quick Start
      link: /guide/quick-start
    - theme: alt
      text: What's new in 0.4
      link: /guide/whats-new-0.4
    - theme: alt
      text: Live Gallery
      link: /gallery/
      target: _self
    - theme: alt
      text: GitHub
      link: https://github.com/panxinmiao/myth
features:
  - icon: 🦀
    title: Pure Rust Core
    details: Rust manages resource lifetimes through ownership, with no garbage collector. The renderer uses wgpu to target Vulkan, Metal and DirectX 12.
    link: /guide/introduction
  - icon: ⚙️
    title: SSA RenderGraph Compiler
    details: The compiler orders each view’s passes by dependency, prunes unused passes and reuses GPU memory for compatible textures with non-overlapping lifetimes.
    link: /architecture/render-graph
  - icon: 💡
    title: PBR materials and lighting
    details: Light metal, glass and clearcoat with clustered lights, reflections and soft shadows.
    link: /advanced/pbr-materials
  - icon: 🏔️
    title: Streamed terrain
    details: The native preview loads terrain pages as the camera moves and supports ground height and collision queries.
    link: /architecture/terrain-system
  - icon: 🌌
    title: 3D Gaussian splatting
    details: Render Gaussian splats alongside meshes. Enable lighting and shadows per instance in the experimental Gaussian renderer.
    link: /advanced/3dgs-integration
  - icon: 🌐
    title: One Codebase, Every Platform
    details: Run the same Rust scene code on Windows, macOS, Linux and in WebGPU browsers. Use the Python bindings to render frames offscreen.
    link: /guide/features#capability-matrix
---
