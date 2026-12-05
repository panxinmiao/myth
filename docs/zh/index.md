---
layout: home
description: Myth 是用 Rust 编写的实时 3D 渲染引擎，支持原生平台、WebGPU 浏览器和 Python 离屏渲染。
hero:
  name: Myth Engine
  text: Rust 原生的下一代渲染引擎
  tagline: 轻量且跨平台，为实时 3D 与智能交互提供纯粹动力。
  image:
    src: /images/myth-orrery.webp
    alt: 神话星仪的黄铜与银色圆环环绕着一枚蓝色晶体。
  motion:
    src: /media/myth-orrery.webm
    pause: 暂停动画
    play: 播放动画
  sceneLink:
    text: 在 3D 场景中探索神话星仪
    link: /gallery/?example=myth_orrery
  actions:
    - theme: brand
      text: 快速开始
      link: /zh/guide/quick-start
    - theme: alt
      text: 0.4 新特性
      link: /zh/guide/whats-new-0.4
    - theme: alt
      text: 在线演示
      link: /gallery/
      target: _self
    - theme: alt
      text: GitHub
      link: https://github.com/panxinmiao/myth
features:
  - icon: 🦀
    title: 纯粹的 Rust 核心
    details: Rust 的所有权机制管理资源生命周期，无需垃圾回收器。底层通过 wgpu 对接 Vulkan、Metal 和 DirectX 12。
    link: /zh/guide/introduction
  - icon: ⚙️
    title: SSA 渲染图编译器
    details: 按资源依赖编排各视图的渲染阶段，剔除无用阶段，并让生命周期不重叠的兼容纹理复用显存。
    link: /zh/architecture/render-graph
  - icon: 💡
    title: PBR 材质与光照
    details: 用聚类光照、反射与软阴影表现金属、玻璃和清漆的质感。
    link: /zh/advanced/pbr-materials
  - icon: 🏔️
    title: 流式地形
    details: 原生预览版会随相机移动加载所需的地形数据，并提供地表高度与碰撞查询。
    link: /zh/architecture/terrain-system
  - icon: 🌌
    title: 3D 高斯渲染
    details: 实验性的高斯渲染器可将高斯点与网格绘制在同一场景中。按需为每个高斯实例开启光照与阴影。
    link: /zh/advanced/3dgs-integration
  - icon: 🌐
    title: 一套代码，全平台运行
    details: 同一套 Rust 场景代码可运行在 Windows、macOS、Linux 和支持 WebGPU 的浏览器中。Python 绑定也支持离屏渲染。
    link: /zh/guide/features#能力矩阵
---
